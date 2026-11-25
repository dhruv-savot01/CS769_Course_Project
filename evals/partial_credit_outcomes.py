"""Full vs partial fixes per RL update, against what RL v7 update 25 does on the same tasks.

Each update samples a different 16 tasks, so raw per-update counts mix the reward's effect with the task mix.
This script compares each update's counts with the counts expected from update 25's own screening runs on the
same tasks (pass rates per task, times the update's graded rollouts on that task).

  full     resolved (all fail-to-pass pass, no pass-to-pass broken)
  partial  unresolved, patch applied, at least one fail-to-pass test passing; this is what earns partial credit
           (`training/rl_examples.py partial_reward`, before the pass-to-pass factor)
  zero     every other graded run

Reads training rollouts only (no test-suite data). Usage:
  python evals/partial_credit_outcomes.py --runs-root /home/cs769_dhruv/runs rl-v8 rl-v9 rl-v10
"""
import argparse
import collections
import glob
import json
import re
from pathlib import Path

SCREENS = ['screen-stage2-u25', 'screen-stage2b-u25', 'screen-mf-u25', 'screen-v10-u25']


def outcome(result):
    if result.get('crashed') or result.get('status') != 'graded':
        return None
    if result.get('resolved'):
        return 'full'
    grade = result.get('grade') or {}
    f2p = grade.get('fail_to_pass') or {}
    if f2p and grade.get('patch_applied') and any(v in ('PASSED', 'XFAIL') for v in f2p.values()):
        return 'partial'
    return 'zero'


def rollouts(tasks_dir):
    """(task id, outcome) for every graded rollout under a tasks/ directory."""
    for path in glob.glob(f'{tasks_dir}/*/*/evalscope.*/result.json'):
        o = outcome(json.loads(Path(path).read_text()))
        if o:
            yield Path(path).parts[-3], o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-root', default='/home/cs769_dhruv/runs')
    ap.add_argument('runs', nargs='+')
    a = ap.parse_args()
    root = Path(a.runs_root)

    screen = collections.defaultdict(collections.Counter)
    for s in SCREENS:
        for task, o in rollouts(root / s / 'tasks'):
            screen[task][o] += 1

    print('run\tupdate\tgraded\tfull\tpartial\tzero\tscreened_graded\texp_full\texp_partial\tfull_minus_exp\tpartial_minus_exp')
    for run in a.runs:
        dirs = sorted(glob.glob(str(root / run / 'update_*' / 'rollouts' / 'tasks')),
                      key=lambda p: int(re.search(r'update_(\d+)', p).group(1)))
        for d in dirs:
            u = int(re.search(r'update_(\d+)', d).group(1))
            got = collections.Counter()
            exp = collections.Counter()
            obs_screened = collections.Counter()
            for task, o in rollouts(d):
                got[o] += 1
                s = screen.get(task)
                if s and sum(s.values()):
                    n = sum(s.values())
                    obs_screened[o] += 1
                    obs_screened['graded'] += 1
                    exp['full'] += s['full'] / n
                    exp['partial'] += s['partial'] / n
            g = sum(got.values())
            if not g:
                continue
            print(f"{run}\t{u}\t{g}\t{got['full']}\t{got['partial']}\t{got['zero']}\t{obs_screened['graded']}\t"
                  f"{exp['full']:.1f}\t{exp['partial']:.1f}\t"
                  f"{obs_screened['full'] - exp['full']:+.1f}\t{obs_screened['partial'] - exp['partial']:+.1f}")


if __name__ == '__main__':
    main()
