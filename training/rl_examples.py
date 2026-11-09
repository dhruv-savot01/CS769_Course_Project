"""Turn one update's rollouts into trainer examples, weighted by leave-one-out advantage.

Each task ran several times with the same policy. A rollout's advantage is its reward minus the mean
reward of the task's other rollouts, so the signal is what separated success from failure on the same
task. Tasks where every rollout got the same reward carry no signal and are dropped. Crashes aren't
rewards: they're left out of the group instead of counting as failures.

Conversations are re-rendered through the chat template, which matched vLLM's prompt token counts on
all 518 turns checked, so the tokens trained on are the ones the model saw and generated.
"""
import argparse
import collections
import glob
import json
import os
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data'))
from build_sft import TOOLS, trained_positions  # noqa: E402

# Masked rather than scored: images from before the scrub still hold the repo's future.
READS_FUTURE = re.compile(r'\bgit\s+(reflog|fetch|pull|cherry-pick|rev-list)\b|\bgit\s+log\b[^|;&]*(--all|-p\b|--patch)|\bgit\s+(show|checkout)\s+[0-9a-f]{7,}')


def to_template_messages(messages):
    """EvalScope's stored messages, in the form the chat template takes."""
    out = []
    for m in messages:
        if m['role'] == 'assistant':
            parts = m['content'] if isinstance(m['content'], list) else [{'type': 'text', 'text': m['content'] or ''}]
            calls = [{'type': 'function', 'function': {'name': c['function']['name'], 'arguments': c['function']['arguments']}}
                     for c in (m.get('tool_calls') or [])]
            out.append({'role': 'assistant', 'content': ''.join(p.get('text', '') for p in parts if p['type'] == 'text'),
                        'reasoning_content': ''.join(p.get('reasoning', '') for p in parts if p['type'] == 'reasoning'), 'tool_calls': calls})
        elif m['role'] == 'tool':
            out.append({'role': 'tool', 'content': m['content']})
        else:
            out.append({'role': m['role'], 'content': m['content']})
    return out


def segments(messages):
    """Split at nudges, so each stretch of turns is rendered the way the model saw it when it generated them.

    EvalScope's nudge is a user message, and the chat template drops the thinking of every turn before the last
    user message. Rendering a nudged run whole would show earlier turns without their thinking and leave them untrained.
    """
    ends = [i for i, m in enumerate(messages) if m['role'] == 'user' and i > 1]
    return [messages[:end] for end in ends] + [messages]


def partial_reward(result, p2p_total):
    """0.5 x share of fail-to-pass tests passing x (1 - share of pass-to-pass tests broken), for unresolved runs.

    Capped at 0.5 so that resolving always pays more. Graders that give no per-test results (MEnvData-SWE) give 0.
    """
    grade = result.get('grade') or {}
    f2p = grade.get('fail_to_pass') or {}
    if not f2p or not grade.get('patch_applied'):
        return 0.0
    fixed = sum(v in ('PASSED', 'XFAIL') for v in f2p.values()) / len(f2p)
    broken = len(grade.get('pass_to_pass_failed') or []) / p2p_total if p2p_total else 0.0
    return 0.5 * fixed * max(0.0, 1.0 - broken)


def load_rollout(job_dir, reward='binary', p2p_total=0):
    result_path = job_dir / 'result.json'
    if not result_path.exists():
        return None
    result = json.loads(result_path.read_text())
    if result.get('crashed') or result.get('status') != 'graded':
        return None
    files = glob.glob(f'{job_dir}/predictions/*/*.jsonl')
    if not files:
        return None
    messages = json.loads(open(files[0]).readline())['messages']
    for m in messages:
        for call in m.get('tool_calls') or []:
            # Only images from before the scrub held the repo's future; RL v2 trains on scrubbed images only.
            if os.environ.get('MASK_HISTORY_READS') and READS_FUTURE.search(json.dumps(call.get('function'))):
                return None
    value = 1.0 if result.get('resolved') else (partial_reward(result, p2p_total) if reward == 'partial' else 0.0)
    return {'reward': value, 'messages': messages,
            'steps': result.get('steps'), 'patch': result.get('patch') or ''}


def leave_one_out(rewards):
    n = len(rewards)
    total = sum(rewards)
    return [r - (total - r) / (n - 1) for r in rewards]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rollouts', required=True, help='a run directory from evals/baseline.py')
    p.add_argument('--out', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--suite', default='swe_gym')
    p.add_argument('--max-tokens', type=int, default=32000)
    p.add_argument('--reward', choices=['binary', 'partial'], default='binary')
    a = p.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    with open(out / 'shard-00000.jsonl', 'w') as shard:
        for task in sorted(d for suite in sorted(Path(a.rollouts, 'tasks').iterdir()) for d in suite.iterdir()):
            stats['tasks'] += 1
            instance = json.loads((task / 'instance.json').read_text()) if (task / 'instance.json').exists() else {}
            p2p = instance.get('PASS_TO_PASS') or []
            p2p_total = len(json.loads(p2p) if isinstance(p2p, str) else p2p)
            group = [r for r in (load_rollout(d, a.reward, p2p_total) for d in sorted(task.glob('evalscope.*'))) if r]
            stats['rollouts'] += len(group)
            stats['resolved'] += sum(r['reward'] == 1.0 for r in group)
            rewards = [r['reward'] for r in group]
            if len(group) < 2 or len(set(rewards)) == 1:
                stats['tasks_no_signal'] += 1
                continue
            for rollout, advantage in zip(group, leave_one_out(rewards)):
                messages = to_template_messages(rollout['messages'])
                for segment in segments(messages):
                    ids = tok.apply_chat_template(segment, tools=TOOLS, tokenize=True, return_dict=False)
                    # A long run still teaches through its first part. Dropping it would hide exactly the failures that wander.
                    if len(ids) > a.max_tokens:
                        stats['truncated'] += 1
                        ids = ids[:a.max_tokens]
                    positions = trained_positions(ids, tok)
                    if not positions:
                        stats['no_trained_tokens'] += 1
                        continue
                    shard.write(json.dumps({'instance_id': task.name, 'input_ids': ids, 'train_positions': positions,
                                            'weight': advantage, 'reward': rollout['reward']}) + '\n')
                    stats['examples'] += 1
    (out / 'stats.json').write_text(json.dumps(stats))
    print(dict(stats), flush=True)


if __name__ == '__main__':
    main()
