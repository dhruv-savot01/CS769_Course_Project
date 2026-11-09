"""Check task graders on scrubbed images: the real fix must pass and an empty patch must fail. A task failing this can't give a true reward."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import swe_gym  # noqa: E402
from datasets import load_dataset  # noqa: E402

PULLED = None  # Images this check pulled, so that a rerun knows they're ours.
HERE = Path(__file__).resolve().parent


def as_list(value):
    return json.loads(value) if isinstance(value, str) else list(value)


def check(row):
    # A rare Docker exec error shouldn't lose the other tasks' results.
    error = None
    for _ in range(3):
        try:
            return check_once(row)
        except Exception as e:
            error = repr(e)[:300]
    return {'instance_id': row['instance_id'], 'error': error}


def check_once(row):
    iid = row['instance_id']
    image = swe_gym.docker_image(iid)
    row = {**row, 'FAIL_TO_PASS': as_list(row['FAIL_TO_PASS']), 'PASS_TO_PASS': as_list(row['PASS_TO_PASS'])}
    # Only an image this check pulled gets changed or removed. Someone else's copy stays as it is.
    already_here = subprocess.run(['docker', 'image', 'inspect', image], capture_output=True).returncode == 0
    if already_here and image not in PULLED.read_text().split():
        return {'instance_id': iid, 'skipped': 'image already on this node'}
    out = {'instance_id': iid, 'pulled': subprocess.run(['docker', 'pull', '-q', image], capture_output=True).returncode == 0}
    with PULLED.open('a') as f:
        f.write(image + '\n')
    done = subprocess.run(['bash', str(HERE / 'scrub_image.sh'), image], capture_output=True, text=True)
    out.update(scrub_ok=done.returncode == 0, scrub=done.stdout.strip()[-200:] or done.stderr.strip()[-200:])
    out['gold_passes'] = swe_gym.grade(row, row['patch']).get('resolved')
    out['empty_fails'] = not swe_gym.grade(row, '').get('resolved')
    subprocess.run(['docker', 'rmi', image], capture_output=True)
    return out


p = argparse.ArgumentParser()
p.add_argument('--ids', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
PULLED = Path(a.out + '.pulled')
PULLED.touch()
wanted = set(Path(a.ids).read_text().split())
rows = [r for r in load_dataset('SWE-Gym/SWE-Gym', split='train') if r['instance_id'] in wanted]
with ThreadPoolExecutor(8) as pool, open(a.out, 'a') as f:
    for result in pool.map(check, rows):
        f.write(json.dumps(result) + '\n')
        f.flush()
        print(result, flush=True)
