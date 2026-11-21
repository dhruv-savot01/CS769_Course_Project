"""Fixed 50-task subsets of the two validation sets, so each checkpoint can be scored faster (Dhruv, 2026-11-10).

Chosen at random with a fixed seed, spread in proportion over the Python set's repos and the non-Python set's
languages, using only the task lists and their metadata: no model results go into the choice.
  python data/build_validation_subsets.py --runs /home/cs769_dhruv/runs
"""
import argparse
import collections
import json
import random
from pathlib import Path

TASKS = Path(__file__).resolve().parents[1] / 'configs/tasks'
SEED = 769


def stratified(groups, n, seed):
    """n items in proportion to group size (largest remainder), then a random pick inside each group."""
    total = sum(len(v) for v in groups.values())
    quota = {g: n * len(v) / total for g, v in groups.items()}
    take = {g: int(q) for g, q in quota.items()}
    for g in sorted(quota, key=lambda g: (-(quota[g] - take[g]), g))[:n - sum(take.values())]:
        take[g] += 1
    rng = random.Random(seed)
    return sorted(i for g in sorted(groups) for i in rng.sample(sorted(groups[g]), take[g])), take


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', default='/home/cs769_dhruv/runs', help='to read each non-Python task\'s language from a base run')
    p.add_argument('--n', type=int, default=50)
    a = p.parse_args()

    python_ids = (TASKS / 'swe_gym_selection_v1.txt').read_text().split()
    by_repo = collections.defaultdict(list)
    for i in python_ids:
        by_repo[i.rsplit('-', 1)[0]].append(i)
    chosen, take = stratified(by_repo, a.n, SEED)
    (TASKS / 'swe_gym_validation50_v1.txt').write_text('\n'.join(chosen) + '\n')
    print('python', len(chosen), take)

    nonpy_ids = (TASKS / 'nonpython_validation_v1.txt').read_text().split()
    by_lang = collections.defaultdict(list)
    for i in nonpy_ids:
        meta = [m for m in Path(a.runs, 'val-base-nonpy-v1/tasks').glob(f'*/{i}/instance.json')]
        by_lang[json.loads(meta[0].read_text())['language'].lower()].append(i)
    chosen, take = stratified(by_lang, a.n, SEED)
    (TASKS / 'nonpython_validation50_v1.txt').write_text('\n'.join(chosen) + '\n')
    print('non-python', len(chosen), take)


if __name__ == '__main__':
    main()
