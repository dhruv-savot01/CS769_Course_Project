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


HUNK = re.compile(r'^@@ ', re.M)


def partial_reward(result, p2p_total, cap=0.5):
    """0.5 x share of fail-to-pass tests passing x (1 - share of pass-to-pass tests broken), for unresolved runs.

    Capped at 0.5 so that resolving always pays more. Graders that give no per-test results (MEnvData-SWE) give 0.
    """
    grade = result.get('grade') or {}
    f2p = grade.get('fail_to_pass') or {}
    if not f2p or not grade.get('patch_applied'):
        return 0.0
    fixed = sum(v in ('PASSED', 'XFAIL') for v in f2p.values()) / len(f2p)
    broken = len(grade.get('pass_to_pass_failed') or []) / p2p_total if p2p_total else 0.0
    return cap * fixed * max(0.0, 1.0 - broken)


def load_rollout(job_dir, reward='binary', p2p_total=0, partial_cap=0.5, invalid_reward=0.0):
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
    value = 1.0 if result.get('resolved') else (partial_reward(result, p2p_total, partial_cap) if reward == 'partial' else 0.0)
    # RL v10 (2026-11-19): a submission with no diff hunk (empty, narration, a whole file) is worse than a wrong fix; it was
    # 8% of update 25's non-Python validation runs. Gated reward as in Arctic-SWE (2610.24914).
    invalid = not result.get('resolved') and not HUNK.search(result.get('patch') or '')
    if invalid:
        value = invalid_reward
    return {'reward': value, 'invalid': invalid, 'messages': messages,
            'steps': result.get('steps'), 'patch': result.get('patch') or ''}


def command_of(message):
    """The bash command of an assistant turn's first tool call, whitespace collapsed; None if it made no call."""
    calls = message.get('tool_calls') or []
    if not calls:
        return None
    args = calls[0].get('function', {}).get('arguments')
    try:
        args = json.loads(args) if isinstance(args, str) else args
    except ValueError:
        pass
    cmd = args.get('command', '') if isinstance(args, dict) else str(args)
    return ' '.join(str(cmd).split())


def loop_gate(messages, n):
    """(index of the 2nd, index of the n-th) assistant turn of the first streak of n identical commands, or None.

    RL v7 (2026-11-13): validation runs lose mainly by looping to the step limit at evaluation sampling, and 4
    identical commands in a row catch most such runs while almost never firing on resolved ones (0 of 37 for base).
    """
    prev, streak, first = None, 0, None
    for i, m in enumerate(messages):
        if m['role'] != 'assistant':
            continue
        cmd = command_of(m)
        if cmd is not None and cmd == prev:
            streak += 1
        else:
            prev, streak, first = cmd, 1, i
        if streak == 2:
            second = i
        if cmd is not None and streak >= n:
            return second, i
    return None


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
    p.add_argument('--invalid-reward', type=float, default=0.0, help='RL v10: reward for an unresolved run whose submission has no diff hunk (-1)')
    p.add_argument('--partial-cap', type=float, default=0.5, help='most an unresolved run can earn with --reward partial (RL v8b, 2026-11-19: 0.1)')
    p.add_argument('--mask-limits', action='store_true',
                   help='RL v4: a run that hit its step limit unresolved, or is longer than --max-tokens, stays in its '
                        'group\'s baseline but is not trained on')
    p.add_argument('--step-limits', help='plan.json with "step_budget" {instance_id: steps}, for --mask-limits')
    p.add_argument('--default-step-limit', type=int, default=250)
    p.add_argument('--loop-gate', type=int, default=0, help='RL v7: a run with this many identical commands in a row gets reward 0, is cut after the last of them, and its tokens from the second on are penalized')
    p.add_argument('--keep-no-signal', action='store_true',
                   help='with on-policy distillation: keep groups whose rollouts all got the same reward, with outcome weight 0, '
                        'since the teacher still has something to say about them')
    a = p.parse_args()
    limits = json.loads(Path(a.step_limits).read_text()).get('step_budget') or {} if a.step_limits else {}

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
            group = [r for r in (load_rollout(d, a.reward, p2p_total, a.partial_cap, a.invalid_reward) for d in sorted(task.glob('evalscope.*'))) if r]
            stats['rollouts'] += len(group)
            stats['resolved'] += sum(r['reward'] == 1.0 for r in group)
            stats['invalid_submission'] = stats.get('invalid_submission', 0) + sum(r['invalid'] for r in group)
            for r in group:
                # Only unresolved runs: a run that looped and then solved the task anyway shouldn't lose its fix (the gate
                # fired on 4 resolved runs in RL v7 update 1). The gate is for runs that loop until the step limit.
                gate = loop_gate(r['messages'], a.loop_gate) if a.loop_gate and r['reward'] < 1.0 else None
                if gate:
                    second, last = gate
                    stats['loop_gated'] += 1
                    stats['loop_gated_resolved'] += r['reward'] == 1.0
                    r['reward'] = 0.0
                    r['messages'] = r['messages'][:last + 1]  # The run as it stood when the gate fired.
                    r['penalty_msg'] = second
            rewards = [r['reward'] for r in group]
            if len(group) < 2 or len(set(rewards)) == 1:
                stats['tasks_no_signal'] += 1
                # Kept only if something still trains on them: the teacher term (unresolved runs) or a loop penalty. A group
                # where every run resolved has outcome weight 0 everywhere, and in RL v7 the teacher term skips resolved
                # runs, so its examples would cost learner time and teach nothing.
                if not (group and ((a.keep_no_signal and any(r['reward'] < 1.0 for r in group)) or any('penalty_msg' in r for r in group))):
                    continue
                advantages = [0.0] * len(group)
            else:
                advantages = leave_one_out(rewards)
            for rollout, advantage in zip(group, advantages):
                messages = to_template_messages(rollout['messages'])
                rendered = [tok.apply_chat_template(segment, tools=TOOLS, tokenize=True, return_dict=False) for segment in segments(messages)]
                if a.mask_limits:
                    # A run cut off by a limit didn't fail on its merits. Training it as a failure teaches the model that
                    # continuing is bad (RL v2 learned to submit early), and training only its first part puts the
                    # outcome on turns that didn't decide it. Its 0 still counts in the others' baseline (DeepSWE's and
                    # SkyRL's compact filtering).
                    if rollout['reward'] < 1.0 and (rollout['steps'] or 0) >= limits.get(task.name, a.default_step_limit):
                        stats['masked_step_limit'] += 1
                        continue
                    # A resolved run that is too long still trains on its first part, below: the start of a run that
                    # succeeded is behaviour worth reinforcing, and leaving out every long success (34 of update 0's
                    # 47 long runs, RL v4) would teach that only short runs pay. Only long failures are left out.
                    if len(rendered[-1]) > a.max_tokens and rollout['reward'] < 1.0:
                        stats['masked_too_long'] += 1
                        continue
                penalty_from = None
                if 'penalty_msg' in rollout:
                    # Where the loop's second call starts in the full rendering: the rendering of everything before it.
                    penalty_from = len(tok.apply_chat_template(messages[:rollout['penalty_msg']], tools=TOOLS, tokenize=True, return_dict=False))
                for n_seg, ids in enumerate(rendered):
                    # A long run still teaches through its first part. Dropping it would hide exactly the failures that wander.
                    if len(ids) > a.max_tokens:
                        stats['truncated'] += 1
                        ids = ids[:a.max_tokens]
                    positions = trained_positions(ids, tok)
                    if not positions:
                        stats['no_trained_tokens'] += 1
                        continue
                    row = {'instance_id': task.name, 'input_ids': ids, 'train_positions': positions,
                           'weight': advantage, 'reward': rollout['reward']}
                    if penalty_from is not None and n_seg == len(rendered) - 1 and penalty_from < len(ids):
                        row['penalty_from'] = penalty_from
                        stats['penalized_tokens'] += sum(1 for q in positions if q >= penalty_from)
                    shard.write(json.dumps(row) + '\n')
                    stats['examples'] += 1
    (out / 'stats.json').write_text(json.dumps(stats))
    print(dict(stats), flush=True)


if __name__ == '__main__':
    main()
