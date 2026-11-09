"""Keep every RL policy for validation, and end RL at an update boundary so that it's over by a deadline.

rl_loop.py keeps only every tenth policy, and stopping mid-update would waste its rollouts. No new update starts unless it
should finish by the deadline. Run this next to the loop:
  python training/rl_stop_at.py --root <root> --deadline <unix time>
"""
import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path


def keep_policies(root):
    kept = root / 'kept'
    kept.mkdir(exist_ok=True)
    for policy in root.glob('update_*/policy'):
        target = kept / policy.parent.name
        if not target.exists():
            # Hard links take no extra space, and outlive the loop deleting the original.
            shutil.copytree(policy, f'{target}.tmp', copy_function=os.link, dirs_exist_ok=True)
            os.rename(f'{target}.tmp', target)
            print(time.strftime('%F %T'), 'kept', target, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--deadline', type=float, required=True)
    p.add_argument('--update-minutes', type=float, default=100, help='a little over the slowest update so far')
    a = p.parse_args()
    root = Path(a.root)

    def finished():
        return max((int(d.parent.name.split('_')[1]) for d in root.glob('update_*/learner.json')), default=-1)

    seen = finished()
    while True:
        keep_policies(root)
        latest = finished()
        # Decided as each update ends: is there time for one more?
        if latest > seen and time.time() + a.update_minutes * 60 > a.deadline:
            (root / 'STOP').touch()
            print(time.strftime('%F %T'), f'update {latest} finished, stopping', flush=True)
            # The loop may have passed its check just before STOP appeared. If so its next update has barely started.
            time.sleep(45)
            if (root / f'update_{latest + 1}').exists():
                subprocess.run(['scancel', '-u', os.environ['USER'], '--name', 'cs769-rl-serve'])
                print(time.strftime('%F %T'), f'cancelled update {latest + 1} as it started', flush=True)
            keep_policies(root)
            return
        seen = latest
        time.sleep(2)


if __name__ == '__main__':
    main()
