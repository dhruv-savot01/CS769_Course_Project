"""RL stage-2 pool (RL v8) from the stage-2 screening of RL v7 update 25 (2026-11-17).

Keeps tasks update 25 solved in 1-4 of its 5 screening runs (each group then has both outcomes, so a leave-one-out
advantage is non-zero), plus tasks already mixed in RL v7 updates 20-38 (pool_from_rl_v7.txt). Python is capped at
--python-share of the pool so neither benchmark is starved; never- and always-solved tasks are left out.
  python evals/pass_at_k.py --run-dir /home/cs769_dhruv/runs/screen-stage2-u25 --candidates /home/cs769_dhruv/runs/stage2/candidates.jsonl --out /home/cs769_dhruv/runs/stage2/screen_counts.jsonl
  python data/build_stage2_pool.py --out /home/cs769_dhruv/runs/rl-v8/pool.txt
"""
import argparse
import collections
import json
import random
from pathlib import Path

S = Path('/home/cs769_dhruv/runs/stage2')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--counts', default=str(S / 'screen_counts.jsonl'))
    p.add_argument('--candidates', default=str(S / 'candidates.jsonl'))
    p.add_argument('--from-rl', default=str(S / 'pool_from_rl_v7.txt'))
    p.add_argument('--min-graded', type=int, default=4, help='screened runs a task needs (crashes left out)')
    p.add_argument('--python-share', type=float, default=0.5)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    meta = {json.loads(l)['instance_id']: json.loads(l) for l in open(a.candidates)}
    pool = {}
    for l in open(a.counts):
        r = json.loads(l)
        if r['graded'] >= a.min_graded and 0 < r['resolved'] < r['graded']:
            pool[r['instance_id']] = meta[r['instance_id']]['suite']
    for l in open(a.from_rl):
        suite, iid = l.split()
        pool.setdefault(iid, suite)
    py = sorted(i for i in pool if meta[i]['language'] == 'python')
    other = sorted(i for i in pool if meta[i]['language'] != 'python')
    cap = int(a.python_share / (1 - a.python_share) * len(other)) if a.python_share < 1 else len(py)
    if len(py) > cap:  # keep multi-file Python first, since that is Verified's failure mode
        random.Random(0).shuffle(py)
        py = sorted(py, key=lambda i: -(meta[i]['gold_files'] >= 2))[:cap]
    keep = sorted(py + other)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(''.join(f'{pool[i]} {i}\n' for i in keep))
    print(len(keep), 'tasks;', dict(collections.Counter(meta[i]['language'] for i in keep)),
          '; python multi-file', sum(meta[i]['gold_files'] >= 2 for i in py))


if __name__ == '__main__':
    main()
