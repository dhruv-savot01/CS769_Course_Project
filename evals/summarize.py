"""Score a run over every task in the suite. A task with no result counts as a failure.

  python evals/summarize.py --run-dir DIR --config configs/baseline.json --suites verified,multilingual
"""
import argparse
import collections
import csv
import json
import random
from pathlib import Path

HARNESSES = ('evalscope', 'openhands')


def outcome(result):
    if result is None or result.get('crashed') or result.get('status') != 'graded':
        return 'crashed'
    if result.get('reason') in ('agent_stuck', 'max_steps'):
        return result['reason']
    if result.get('resolved'):
        return 'resolved'
    if not (result.get('patch') or '').strip():
        return 'empty_patch'
    return 'tests_fail_or_no_apply'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--suites', required=True)
    parser.add_argument('--ids', default='')
    args = parser.parse_args()
    run_dir, config = Path(args.run_dir), json.loads(Path(args.config).read_text())
    random.seed(0)
    rows, lines = [], []
    for suite in args.suites.split(','):
        expected = sorted(p.name for p in (run_dir / 'tasks' / suite).iterdir())
        size = config['suites'][suite].get('size') if not args.ids else len(args.ids.split(','))
        if size and len(expected) != size:
            lines.append(f'WARNING: {suite} has {len(expected)} task folders, expected {size}. Using {size} as the denominator.')
        denominator = size or len(expected)
        for harness in HARNESSES:
            outcomes, resolved, steps, malformed = collections.Counter(), [], [], 0
            for instance in expected:
                path = run_dir / 'tasks' / suite / instance / harness / 'result.json'
                result = json.loads(path.read_text()) if path.exists() else None
                kind = outcome(result)
                outcomes[kind] += 1
                resolved.append(kind == 'resolved')
                rows.append({'suite': suite, 'harness': harness, 'instance_id': instance, 'outcome': kind,
                             **{k: (result or {}).get(k) for k in ('steps', 'seconds', 'tries', 'malformed_turns')}})
                if result and result.get('steps'):
                    steps.append(result['steps'])
                malformed += (result or {}).get('malformed_turns') or 0
            outcomes['missing'] = denominator - len(expected)
            resolved += [False] * outcomes['missing']
            samples = sorted(sum(random.choices(resolved, k=len(resolved))) / len(resolved) for _ in range(2000))
            lines.append(f'| {suite} | {harness} | {sum(resolved)}/{denominator} | {sum(resolved) / denominator:.1%} '
                         f'| {samples[50]:.1%} to {samples[1949]:.1%} | {dict(outcomes)} '
                         f'| {sorted(steps)[len(steps) // 2] if steps else "n/a"} | {malformed} |')
    print('| Suite | Harness | Resolved | Rate | 95% CI | Outcomes | Median steps | Turns with no tool call |\n|---|---|---|---|---|---|---|---|')
    print('\n'.join(lines))
    with open(run_dir / 'per_task.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
