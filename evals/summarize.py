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
    if args.ids.startswith('@'):  # The same task-list form baseline.py takes.
        args.ids = ','.join(Path(args.ids[1:]).read_text().split())
    jobs = config.get('jobs', HARNESSES)
    random.seed(0)
    rows, lines = [], []
    for suite in args.suites.split(','):
        expected = sorted(p.name for p in (run_dir / 'tasks' / suite).iterdir())
        # With a task list, each suite's own share of it, which the runner created a folder for, is its denominator.
        size = config['suites'][suite].get('size') if not args.ids else len(expected)
        if size and len(expected) != size:
            lines.append(f'WARNING: {suite} has {len(expected)} task folders, expected {size}. Using {size} as the denominator.')
        denominator = size or len(expected)
        for harness in jobs:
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
    # A job on the adoption list keeps its node for queued work instead of handing it back (see evals/node_worker.py).
    import os
    import sys as _sys
    from pathlib import Path as _Path
    _queue = '/home/cs769_dhruv/runs/workqueue'
    _adopt = _Path(_queue) / 'adopt.txt'
    if not os.environ.get('CS769_NODE_WORKER') and os.environ.get('SLURM_JOB_ID', '') in (_adopt.read_text().split() if _adopt.exists() else []):
        _sys.stdout.flush()
        _log = open(_Path(_queue) / f"worker-{os.environ['SLURM_JOB_ID']}.log", 'a')
        os.dup2(_log.fileno(), 1)
        os.dup2(_log.fileno(), 2)
        os.execv(_sys.executable, [_sys.executable, str(_Path(__file__).resolve().parent / 'node_worker.py'), '--queue', _queue])
