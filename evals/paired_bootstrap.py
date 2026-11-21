"""Paired bootstrap over tasks: a checkpoint's validation runs against base's, on the same task list.

Each task contributes its solve rate over all runs (3 rollouts per run directory; a missing rollout counts as a
failure), and the gain's 95% interval comes from resampling tasks with replacement (2026-11-15; first used for RL v7
update 25 against the pooled base).

    python evals/paired_bootstrap.py --tasks configs/tasks/swe_gym_validation50_v1.txt \
        --model /home/cs769_dhruv/runs/val50-rl-v7-update_25 \
        --base /home/cs769_dhruv/runs/val50-base-rerun-20261113 /home/cs769_dhruv/runs/val-base-scrubbed
"""
import argparse
import glob
import json
import random


def task_ids(path):
    return [line.strip().split()[-1] for line in open(path) if line.strip() and not line.startswith('#')]


def solved(run_dirs, task):
    return sum(json.load(open(f)).get('resolved') is True
               for d in run_dirs for f in glob.glob(f'{d}/tasks/*/{task}/evalscope.*/result.json'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tasks', required=True)
    p.add_argument('--model', nargs='+', required=True, help='run directories of the checkpoint')
    p.add_argument('--base', nargs='+', required=True, help='run directories of the base model')
    p.add_argument('--runs-per-dir', type=int, default=3)
    p.add_argument('--resamples', type=int, default=10000)
    a = p.parse_args()
    tasks = task_ids(a.tasks)
    nm, nb = a.runs_per_dir * len(a.model), a.runs_per_dir * len(a.base)
    m = {t: solved(a.model, t) for t in tasks}
    b = {t: solved(a.base, t) for t in tasks}
    diffs = [m[t] / nm - b[t] / nb for t in tasks]
    rng = random.Random(0)
    boot = sorted(sum(rng.choice(diffs) for _ in tasks) / len(tasks) for _ in range(a.resamples))
    lo, hi = boot[int(0.025 * a.resamples)], boot[int(0.975 * a.resamples)]
    print(f'model {sum(m.values())}/{nm * len(tasks)} = {sum(m.values()) / (nm * len(tasks)):.1%}; '
          f'base {sum(b.values())}/{nb * len(tasks)} = {sum(b.values()) / (nb * len(tasks)):.1%}; '
          f'gain {100 * sum(diffs) / len(tasks):+.1f} pts, 95% CI [{100 * lo:+.1f}, {100 * hi:+.1f}], '
          f'P(gain <= 0) = {sum(x <= 0 for x in boot) / len(boot):.3f}')


if __name__ == '__main__':
    main()
