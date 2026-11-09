"""RL v2 task pool from screening runs: tasks the base model solved in 1 to 3 of 4 tries.

Being in that band also checks the grader on that task: a task whose tests pass with no fix would be solved every
time, and one whose tests never run would never be solved. Tasks in data/../configs/rl_task_blocklist.txt failed an
explicit grader check. Run again as screening adds results; the RL loop reads the pool at every update.
  python build_rl_pool.py --out /home/cs769_dhruv/runs/rl-v2/pool.txt
"""
import argparse
import collections
import glob
import json
import os
from pathlib import Path

from repo_filter import RepoFilter

SCREENS = [  # (suite, run directory, rollouts per task)
    ('swe_gym', '/fsx/dhruv.savot/CS769_Runs/screen-v1', 4),
    ('swe_gym', '/home/cs769_dhruv/runs/screen-v2', 4),
    ('swe_smith', '/home/cs769_dhruv/runs/screen-smith-v1', 4),
    ('swe_image', '/home/cs769_dhruv/runs/screen-rebench-v1', 4),
]
BLOCKLIST = Path('/home/cs769_dhruv/runs/rl_task_blocklist.txt')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    a = p.parse_args()
    blocked_repos = RepoFilter('exclusions.json', 'validation_repos.json')
    blocked_tasks = set(BLOCKLIST.read_text().split()) if BLOCKLIST.exists() else set()
    pool, stats = {}, collections.Counter()
    for suite, run, n in SCREENS:
        for task_dir in glob.glob(f'{run}/tasks/{suite}/*'):
            instance_id = os.path.basename(task_dir)
            rewards = []
            for i in range(n):
                path = f'{task_dir}/evalscope.{i}/result.json'
                if os.path.exists(path):
                    r = json.load(open(path))
                    if r.get('status') == 'graded' and not r.get('crashed'):
                        rewards.append(bool(r.get('resolved')))
            if len(rewards) < n:
                continue
            stats[(suite, sum(rewards))] += 1
            if 0 < sum(rewards) < n and instance_id not in blocked_tasks:
                pool[(suite, instance_id)] = True
    repo = lambda s, i: (i.rsplit('.', 1)[0] if s == 'swe_smith' else i.rsplit('-', 1)[0])  # owner__name
    bad = [t for t in pool if blocked_repos.blocked(repo(*t).replace('__', '/', 1))]
    if bad:
        raise SystemExit(f'BUILD FAILED, blocked repos in the pool: {bad[:5]}')
    tmp = a.out + '.tmp'
    Path(tmp).write_text(''.join(f'{s} {i}\n' for s, i in sorted(pool)))
    os.replace(tmp, a.out)
    print(len(pool), 'tasks in the pool;', dict(collections.Counter(s for s, _ in pool)), 'screened:', dict(sorted(stats.items())))


if __name__ == '__main__':
    main()
