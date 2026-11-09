"""Build each SWE-smith task's sandbox image and check its grader: the task's own fix must resolve it.

  python check_smith.py --dataset <dir with train.jsonl> --out results.jsonl
Also checks the sandbox: one commit only, and the tests that show the bug aren't in it.
"""
import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check_inner(row):
    iid = row['instance_id']
    out = {'instance_id': iid, 'language': row.get('language')}
    built = subprocess.run(['bash', str(HERE / 'smith_prepare.sh'), iid, row['repo'], row['image_name']], capture_output=True, text=True)
    out['image_ok'] = built.returncode == 0
    if not out['image_ok']:
        return {**out, 'error': built.stderr[-400:]}
    with tempfile.TemporaryDirectory(prefix='cs769-check-') as work:
        Path(work, 'i.json').write_text(json.dumps(row))
        Path(work, 'p').write_text('')
        g = subprocess.run(['/fsx/dhruv.savot/envs/cs769-smith/bin/python', str(HERE / 'grade_smith.py'), '--instance-file', f'{work}/i.json',
                            '--patch-file', f'{work}/p', '--work-dir', f'{work}/logs', '--gold'], capture_output=True, text=True, timeout=3600)
    lines = [x for x in g.stdout.splitlines() if x.startswith('{')]
    gold = json.loads(lines[-1]) if lines else {'reason': 'grader failed', 'output': g.stderr[-400:]}
    with tempfile.TemporaryDirectory(prefix='cs769-check-') as work:
        Path(work, 'i.json').write_text(json.dumps(row))
        Path(work, 'p').write_text('')
        n = subprocess.run(['/fsx/dhruv.savot/envs/cs769-smith/bin/python', str(HERE / 'grade_smith.py'), '--instance-file', f'{work}/i.json',
                            '--patch-file', f'{work}/p', '--work-dir', f'{work}/logs', '--no-fix'], capture_output=True, text=True, timeout=3600)
    lines = [x for x in n.stdout.splitlines() if x.startswith('{')]
    nofix = json.loads(lines[-1]) if lines else {'reason': 'grader failed', 'output': n.stderr[-400:]}
    out.update(gold_resolved=bool(gold.get('resolved')), nofix_resolved=bool(nofix.get('resolved')),
               ok=bool(gold.get('resolved')) and not nofix.get('resolved') and not nofix.get('reason'))
    if not out['ok']:
        out.update(gold={k: v for k, v in gold.items() if k != 'output_tail'}, nofix={k: nofix.get(k) for k in ('reason', 'tests_seen', 'fail_to_pass')})
    return out


def check(row):
    """Check one task, then remove the images the check built or pulled. Images already on the node stay."""
    base = row['image_name']
    base_was_here = subprocess.run(['docker', 'image', 'inspect', base], capture_output=True).returncode == 0
    try:
        return check_inner(row)
    finally:
        subprocess.run(['docker', 'rmi', f"cs769-smith/{row['instance_id'].lower()}:v1"], capture_output=True)
        if not base_was_here:
            with BASE_LOCK:
                BASES_PULLED.add(base)


BASE_LOCK = __import__('threading').Lock()
BASES_PULLED = set()


p = argparse.ArgumentParser()
p.add_argument('--dataset', required=True)
p.add_argument('--out', required=True)
p.add_argument('--workers', type=int, default=8)
a = p.parse_args()
rows = [json.loads(l) for l in open(Path(a.dataset) / 'train.jsonl')]
done = {json.loads(l)['instance_id'] for l in open(a.out)} if Path(a.out).exists() else set()
with ThreadPoolExecutor(a.workers) as pool, open(a.out, 'a') as f:
    for r in pool.map(check, [r for r in rows if r['instance_id'] not in done]):
        f.write(json.dumps(r) + '\n')
        f.flush()
        print(r['instance_id'], r.get('image_ok'), r.get('ok'), flush=True)
# Repo or task images this run pulled, once every check is done (SWE-smith tasks of a repo share one).
for base in sorted(BASES_PULLED):
    subprocess.run(['docker', 'rmi', base], capture_output=True)
