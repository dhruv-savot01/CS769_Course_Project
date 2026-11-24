"""Token cost per task, for reporting only (report §12.7).

Two inputs:
- an evaluation run directory (`<run>/tasks/<suite>/<id>/evalscope/`): reads EvalScope's per-task
  `agent_trace.total_usage` and splits by graded outcome in `result.json`;
- an SFT shard (`shard-*.jsonl` from data/build_sft.py): counts the model's own tokens
  (`train_positions`) per trace, and turns as contiguous runs of them.

Output tokens are everything the model generated over a run (thinking, commands, final patch).
Nothing here feeds training, prompts, the harness or checkpoint choice.

    python evals/token_usage.py /home/cs769_dhruv/runs/test-v3-rl-v8-update_5
    python evals/token_usage.py /home/cs769_dhruv/runs/data/sft_v2_resolved/shard-00000.jsonl
"""
import collections
import glob
import json
import statistics as st
import sys


def run_dir(run):
    rows = collections.defaultdict(list)
    missing = collections.Counter()
    for suite in ('verified', 'multilingual'):
        for d in sorted(glob.glob(f'{run}/tasks/{suite}/*/evalscope')):
            try:
                res = json.load(open(f'{d}/result.json'))
            except (OSError, ValueError):
                missing[suite] += 1
                continue
            preds = glob.glob(f'{d}/predictions/*/*.jsonl')
            if not preds:
                missing[suite] += 1
                continue
            r = json.loads(open(preds[0]).readline())
            u = r['agent_trace']['total_usage']
            # Some runs record no usage on their final turn, so take the last turn that has it.
            tu = [e['token_usage'] for e in r['agent_trace'].get('events', []) if e.get('token_usage')]
            rows[suite].append(dict(resolved=bool(res.get('resolved')), out=u['output_tokens'],
                                    think=u.get('reasoning_tokens') or 0, inp=u['input_tokens'],
                                    ctx=tu[-1]['total'] if tu else 0, steps=res.get('steps') or 0))
    print(f'run {run}; tasks without usage: {dict(missing) or 0}')
    print('| Suite | Tasks | n | Output mean | Output median | Thinking mean | Steps mean | Final context mean | Input summed mean |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for suite, rs in rows.items():
        for name, sel in (('solved', [x for x in rs if x['resolved']]), ('all', rs)):
            m = lambda k: st.mean(x[k] for x in sel)
            print(f"| {suite} | {name} | {len(sel)} | {m('out'):,.0f} | {st.median(x['out'] for x in sel):,.0f} | "
                  f"{m('think'):,.0f} | {m('steps'):.1f} | {m('ctx') / 1e3:.1f}k | {m('inp') / 1e6:.2f}M |")


def sft_shard(path):
    out, ctx, turns = [], [], []
    by_lang = collections.defaultdict(list)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            tp, ids = r['train_positions'], r['input_ids']
            tp = json.loads(tp) if isinstance(tp, str) else tp
            ids = json.loads(ids) if isinstance(ids, str) else ids
            out.append(len(tp))
            ctx.append(len(ids))
            turns.append(1 + sum(b != a + 1 for a, b in zip(tp, tp[1:])) if tp else 0)
            by_lang[r['language']].append(len(tp))
    print(f'shard {path}: {len(out)} traces')
    print(f'output mean {st.mean(out):,.0f}, median {st.median(out):,.0f}; turns mean {st.mean(turns):.1f}, '
          f'median {st.median(turns)}; final context mean {st.mean(ctx):,.0f}, median {st.median(ctx):,.0f}')
    for lang, v in sorted(by_lang.items(), key=lambda x: -len(x[1])):
        print(f'  {lang}: n={len(v)}, output mean {st.mean(v):,.0f}, median {st.median(v):,.0f}')


if __name__ == '__main__':
    for p in sys.argv[1:]:
        (sft_shard if p.endswith('.jsonl') else run_dir)(p)
