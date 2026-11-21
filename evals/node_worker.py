"""Keep a node we already hold busy with queued work, instead of giving it back to Slurm when one job's work ends.

Nodes are scarce, and a node handed back can go to someone else's waiting job for days. A job listed in
<queue>/adopt.txt runs this when its own work finishes (evals/summarize.py hands over to it). It takes items from
<queue>/pending in name order, runs each to completion, and records it in done/. With nothing pending for
--idle-minutes it exits and the node goes back, so it never holds a node idle for long.

An item is a JSON file: {"argv": [...], "env": {...}, "cwd": "...", "after": "<command run after argv, optional>"}.
  python evals/node_worker.py --queue /home/cs769_dhruv/runs/workqueue
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'evals'))
from baseline import busy_gpus, docker_free_gb  # noqa: E402

DEFAULT_QUEUE = '/home/cs769_dhruv/runs/workqueue'


def adopted(queue):
    path = Path(queue) / 'adopt.txt'
    return os.environ.get('SLURM_JOB_ID', '') in (path.read_text().split() if path.exists() else [])


def job_end():
    """When Slurm will end this job (a node lent for a few hours has a time limit), as epoch seconds; None if unknown."""
    try:
        end = subprocess.run(['squeue', '-h', '-j', os.environ['SLURM_JOB_ID'], '-o', '%e'], capture_output=True, text=True, timeout=60).stdout.strip()
        return time.mktime(time.strptime(end, '%Y-%m-%dT%H:%M:%S'))
    except (KeyError, ValueError, OSError, subprocess.SubprocessError):
        return None


def claim(queue, me, end=None):
    """Move the first pending item this node can run to running/. Renaming is atomic, so two nodes never take the same
    item. An item can ask for a minimum of free Docker disk ("min_docker_gb"). With a job end time, an item isn't started
    unless its "expected_minutes" (default 150) fit before it, so a time limit never cuts a run in half."""
    free = None
    for item in sorted((queue / 'pending').glob('*.json')):
        try:
            spec = json.loads(item.read_text())
        except (OSError, ValueError):
            continue
        if spec.get('nodes') and os.uname().nodename not in spec['nodes']:
            continue  # Pinned to nodes that already hold its images.
        if end and time.time() + 60 * spec.get('expected_minutes', 150) > end:
            continue
        need = spec.get('min_docker_gb', 0)
        if need:
            free = docker_free_gb() if free is None else free
            if free < need:
                continue
        target = queue / 'running' / f'{item.stem}.{me}.json'
        try:
            item.rename(target)
            return target
        except FileNotFoundError:
            continue
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--queue', default=DEFAULT_QUEUE)
    p.add_argument('--idle-minutes', type=int, default=10 ** 7, help='give the node back after this long with nothing to run (default: never; Dhruv 2026-11-12: keep our 2 nodes)')
    a = p.parse_args()
    queue = Path(a.queue)
    for d in ('pending', 'running', 'done', 'logs'):
        (queue / d).mkdir(parents=True, exist_ok=True)
    me = f"{os.uname().nodename}.{os.environ.get('SLURM_JOB_ID', 'none')}"
    idle_since = time.time()
    end = job_end()
    print(f'{time.strftime("%T")} node worker on {me}' + (f', job ends {time.strftime("%F %T", time.localtime(end))}' if end else ''), flush=True)
    while time.time() - idle_since < a.idle_minutes * 60:
        if (queue / 'STOP').exists():
            break
        item = claim(queue, me, end)
        if item is None:
            time.sleep(30)
            continue
        spec = json.loads(item.read_text())
        busy = busy_gpus(list(range(8)))
        for _ in range(18):  # The last run's vLLM can take a little while to release its GPUs.
            if not busy or not spec.get('needs_gpus', True):
                break
            time.sleep(10)
            busy = busy_gpus(list(range(8)))
        if busy and spec.get('needs_gpus', True):
            # Someone else's processes took this node's GPUs. Put the item back for another node and stop here.
            # Put the item back for another node, but keep this node (Dhruv 2026-11-12: never let our nodes go; on
            # 2026-11-14 another user's container took all of ip-10-0-215-33's GPUs for hours). Items that need no
            # GPUs still run here.
            item.rename(queue / 'pending' / (item.name.split('.', 1)[0] + '.json'))
            print(f'{time.strftime("%T")} GPUs in use by someone else {busy}; item put back, keeping the node', flush=True)
            time.sleep(300)
            continue
        log = queue / 'logs' / f'{item.stem}.log'
        print(f'{time.strftime("%T")} running {item.name}', flush=True)
        started = time.time()
        with open(log, 'w') as f:
            code = subprocess.run(spec['argv'], env={**os.environ, **spec.get('env', {}), 'CS769_NODE_WORKER': '1'}, cwd=spec.get('cwd', str(REPO)),
                                  stdout=f, stderr=subprocess.STDOUT).returncode
            if spec.get('after'):
                subprocess.run(spec['after'], shell=True, env={**os.environ, **spec.get('env', {}), 'CS769_NODE_WORKER': '1'}, cwd=spec.get('cwd', str(REPO)),
                               stdout=f, stderr=subprocess.STDOUT)
        spec.update(returncode=code, node=me, seconds=round(time.time() - started))
        if code != 0 and spec.get('retries', 0) > 0:
            # A long job (an RL run that resumes where it stopped) can ask to go back in the queue after a failure,
            # instead of the node sitting idle until someone notices.
            again = {k: v for k, v in spec.items() if k not in ('returncode', 'node', 'seconds')}
            again['retries'] = spec['retries'] - 1
            (queue / 'pending' / (item.name.split('.', 1)[0] + '.json')).write_text(json.dumps(again, indent=1))
            os.replace(log, log.with_name(f'{item.stem}.failed{int(time.time())}.log'))
        (queue / 'done' / item.name).write_text(json.dumps(spec, indent=1))
        item.unlink()
        print(f'{time.strftime("%T")} finished {item.name} with code {code} in {spec["seconds"]} s', flush=True)
        idle_since = time.time()
    print(f'{time.strftime("%T")} no work for {a.idle_minutes} minutes, or told to stop; done', flush=True)


if __name__ == '__main__':
    main()
