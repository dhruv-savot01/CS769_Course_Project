"""Check that RL trains on the tokens the policy actually generated (2026-11-12).

rl_examples.py re-renders each conversation through the chat template, so the trained tokens are a reconstruction, not
the sampled tokens (vLLM's token ids aren't stored). Scoring the examples under the policy that generated them tests the
reconstruction: rollouts were sampled at temperature 1.0 from exactly that policy, so a sampled token with probability
below 1e-6 should be very rare. Many of them, clustered in the same places (tool-call markup, whitespace, the thinking
block), would mean the re-rendering differs from what the model produced. Those tokens would then still get the full
advantage, as if the model had chosen them.

  python training/check_rerender.py --update-dir /home/cs769_dhruv/runs/rl-v4/update_20 --policy /home/cs769_dhruv/runs/rl-v4/update_19/policy
"""
import argparse
import collections
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer


@torch.no_grad()
def token_logprobs(model, ids, positions, device):
    x = torch.tensor(ids, device=device).unsqueeze(0)
    hidden = model.model(input_ids=x, use_cache=False).last_hidden_state[0]
    t = torch.tensor(positions, device=device)
    out = []
    for i in range(0, t.numel(), 2048):
        chunk = t[i:i + 2048]
        logits = model.lm_head(hidden[chunk - 1]).float()
        out.append(torch.log_softmax(logits, dim=-1).gather(1, x[0, chunk].unsqueeze(1)).squeeze(1))
    return torch.cat(out).cpu()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--update-dir', required=True, help='an RL update directory with examples/shard-00000.jsonl')
    p.add_argument('--policy', required=True, help='the policy that generated those rollouts (the previous update\'s)')
    p.add_argument('--tokenizer', default='/fsx/dhruv.savot/CS769_Models/Qwen3.5-4B')
    p.add_argument('--examples', type=int, default=12)
    p.add_argument('--max-tokens', type=int, default=24000, help='skip longer examples, for speed')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    device = 'cuda:0'
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    model = AutoModelForImageTextToText.from_pretrained(a.policy, dtype=torch.bfloat16, attn_implementation='sdpa').to(device).eval()
    rows = [json.loads(l) for l in open(Path(a.update_dir) / 'examples' / 'shard-00000.jsonl')]
    rows = [r for r in rows if len(r['input_ids']) <= a.max_tokens][:a.examples]
    report = {'policy': a.policy, 'update_dir': a.update_dir, 'examples': []}
    total = collections.Counter()
    contexts = collections.Counter()
    worst = []
    for r in rows:
        lp = token_logprobs(model, r['input_ids'], r['train_positions'], device)
        n = lp.numel()
        row = {'instance_id': r['instance_id'], 'tokens': n, 'mean_nll': round(-lp.mean().item(), 4),
               'below_1e-4': int((lp < math.log(1e-4)).sum()), 'below_1e-6': int((lp < math.log(1e-6)).sum())}
        report['examples'].append(row)
        total['tokens'] += n
        total['below_1e-4'] += row['below_1e-4']
        total['below_1e-6'] += row['below_1e-6']
        for k in torch.nonzero(lp < math.log(1e-6)).flatten().tolist():
            pos = r['train_positions'][k]
            before = tok.decode(r['input_ids'][max(0, pos - 12):pos])
            token = tok.decode([r['input_ids'][pos]])
            contexts[token] += 1
            if len(worst) < 40:
                worst.append({'p': float(lp[k].exp()), 'before': before, 'token': token})
        print(row, flush=True)
    report['total'] = dict(total)
    report['share_below_1e-4'] = total['below_1e-4'] / max(total['tokens'], 1)
    report['share_below_1e-6'] = total['below_1e-6'] / max(total['tokens'], 1)
    report['most_common_tokens_below_1e-6'] = contexts.most_common(20)
    report['worst'] = worst
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ('total', 'share_below_1e-4', 'share_below_1e-6', 'most_common_tokens_below_1e-6')}, indent=1))


if __name__ == '__main__':
    main()
