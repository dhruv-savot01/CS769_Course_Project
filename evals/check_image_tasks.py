"""Build each C, PHP and Ruby validation task's sandbox image and check its grader.

The task's own fix must resolve it, and running the tests with no fix must not. Either failing means the task can't
give a true score, so it's dropped from validation before any model runs.
  python check_image_tasks.py --dataset <dir with train.jsonl> --out results.jsonl
"""
import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = '/fsx/dhruv.savot/envs/cs769-smith/bin/python'


def grade(row, flag):
    with tempfile.TemporaryDirectory(prefix='cs769-check-') as work:
        Path(work, 'i.json').write_text(json.dumps(row))
        Path(work, 'p').write_text('')
        g = subprocess.run([PYTHON, str(HERE / 'grade_image_task.py'), '--instance-file', f'{work}/i.json', '--patch-file', f'{work}/p', flag],
                           capture_output=True, text=True, timeout=7200)
    lines = [x for x in g.stdout.splitlines() if x.startswith('{')]
    return json.loads(lines[-1]) if lines else {'reason': 'grader failed', 'output': g.stderr[-600:]}


def check_inner(row):
    out = {'instance_id': row['instance_id'], 'language': row.get('language'), 'source': row['source']}
    tag = f"cs769-task/{row['instance_id'].lower()}:v1"
    built = subprocess.run(['bash', str(HERE / 'prepare_image.sh'), tag, row['image_name'], row['workdir'], row['base_commit'],
                            *([row['hide_paths']] if row.get('hide_paths') else [])], capture_output=True, text=True)
    out['image_ok'] = built.returncode == 0
    if not out['image_ok']:
        return {**out, 'error': built.stderr[-600:]}
    gold, nofix = grade(row, '--gold'), grade(row, '--no-fix')
    out.update(gold_resolved=bool(gold.get('resolved')), nofix_resolved=bool(nofix.get('resolved')),
               ok=bool(gold.get('resolved')) and not nofix.get('resolved'))
    if not out['ok']:
        out.update(gold={k: gold.get(k) for k in ('reason', 'exit_code', 'tests_seen', 'fail_to_pass', 'pass_to_pass_failed', 'output_tail', 'output')},
                   nofix={k: nofix.get(k) for k in ('reason', 'exit_code', 'tests_seen', 'fail_to_pass')})
    return out


def check(row):
    """Check one task, then remove the images the check built or pulled. Images already on the node stay."""
    base = row['image_name']
    base_was_here = subprocess.run(['docker', 'image', 'inspect', base], capture_output=True).returncode == 0
    try:
        return check_inner(row)
    finally:
        subprocess.run(['docker', 'rmi', f"cs769-task/{row['instance_id'].lower()}:v1"], capture_output=True)
        if not base_was_here:
            with BASE_LOCK:
                BASES_PULLED.add(base)


BASE_LOCK = __import__('threading').Lock()
BASES_PULLED = set()


p = argparse.ArgumentParser()
p.add_argument('--dataset', required=True)
p.add_argument('--out', required=True)
p.add_argument('--workers', type=int, default=8)
p.add_argument('--ids', default='', help='comma-separated instance ids to check (default: all)')
a = p.parse_args()
rows = [json.loads(l) for l in open(Path(a.dataset) / 'train.jsonl')]
if a.ids:
    rows = [r for r in rows if r['instance_id'] in a.ids.split(',')]
done = {json.loads(l)['instance_id'] for l in open(a.out)} if Path(a.out).exists() else set()
with ThreadPoolExecutor(a.workers) as pool, open(a.out, 'a') as f:
    for r in pool.map(check, [r for r in rows if r['instance_id'] not in done]):
        f.write(json.dumps(r) + '\n')
        f.flush()
        print(r['instance_id'], r.get('image_ok'), r.get('ok'), flush=True)
# Repo or task images this run pulled, once every check is done (SWE-smith tasks of a repo share one).
for base in sorted(BASES_PULLED):
    subprocess.run(['docker', 'rmi', base], capture_output=True)
