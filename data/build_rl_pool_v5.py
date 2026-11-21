"""RL v5 task pool (2026-11-12): RL v4's harder pool plus the R2E-Gym tasks base solved once in two screening rollouts.

- RL v4's pool from update 12 (rl-v4/pool_hard_1to2of4.txt), screened tasks base solved 1 or 2 times out of 4, without
  its SWE-Gym tasks: DeepSWE found SWE-Gym gave little, R2E-Gym covers real Python repos, and SWE-Gym's 8-13 GB images
  left too little Docker disk for R2E-Gym's on one node. What stays is SWE-smith Java and Go, for Multilingual.
- R2E-Gym (screen-r2e-v1, configs/screen_r2e_v1.json): tasks resolved in exactly 1 of 2 rollouts at temperature 1.0 and
  250 steps (--solved 1), and optionally those solved in both (--solved 1,2). With 8 rollouts per task, a task base
  solves about 80% of the time still gives a mixed group about 83% of the time, and the loop retires a task once all 8
  rollouts solve it. Tasks never solved may be beyond reach or have a broken grader, and cost full-length runs.
Tasks in rl_task_blocklist.txt and blocked repos are left out.
  python data/build_rl_pool_v5.py --out /home/cs769_dhruv/runs/rl-v5/pool.txt
"""
import argparse
import collections
import glob
import json
import os
from pathlib import Path

from repo_filter import RepoFilter

H = '/home/cs769_dhruv/runs'
HARD = f'{H}/rl-v4/pool_hard_1to2of4.txt'
SCREEN = f'{H}/screen-r2e-v1'
R2E = '/fsx/dhruv.savot/CS769_Datasets/train/r2e_rl_v1/train.jsonl'
BLOCKLIST = Path(f'{H}/rl_task_blocklist.txt')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--runs', type=int, default=2)
    p.add_argument('--solved', default='1', help='comma-separated screening solve counts to keep, of --runs')
    a = p.parse_args()
    blocked_tasks = set(BLOCKLIST.read_text().split()) if BLOCKLIST.exists() else set()
    blocked_repos = RepoFilter('exclusions.json', 'validation_repos.json')
    repo = {json.loads(l)['instance_id']: json.loads(l)['repo'] for l in open(R2E)}
    pool = {tuple(l.split()) for l in open(HARD) if l.strip() and not l.startswith('swe_gym ')}
    stats = collections.Counter()
    for task in glob.glob(f'{SCREEN}/tasks/swe_image/*'):
        iid = os.path.basename(task)
        rewards = []
        for k in range(a.runs):
            path = f'{task}/evalscope.{k}/result.json'
            if os.path.exists(path):
                r = json.load(open(path))
                if r.get('status') == 'graded' and not r.get('crashed'):
                    rewards.append(bool(r.get('resolved')))
        if len(rewards) < a.runs:
            stats['incomplete'] += 1
            continue
        stats[f'solved_{sum(rewards)}_of_{a.runs}'] += 1
        if str(sum(rewards)) in a.solved.split(',') and iid not in blocked_tasks:
            if blocked_repos.blocked(repo[iid]):
                raise SystemExit(f'BUILD FAILED, blocked repo {repo[iid]}')
            pool.add(('swe_image', iid))
    pool = {t for t in pool if t[1] not in blocked_tasks}
    tmp = a.out + '.tmp'
    Path(tmp).write_text(''.join(f'{s} {i}\n' for s, i in sorted(pool)))
    os.replace(tmp, a.out)
    print(len(pool), 'tasks;', dict(collections.Counter(s for s, _ in pool)), 'screening:', dict(sorted(stats.items())))


if __name__ == '__main__':
    main()
