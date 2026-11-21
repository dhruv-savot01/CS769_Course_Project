"""Candidate tasks for RL stage 2 from update 25 (2026-11-17), aimed at update 25's failure modes.

Update 25's failures (results/post_training_log.md, "Failure modes of RL v7 update 25"): wrong or incomplete fixes on
multi-file changes (Verified, Python), and TypeScript / JavaScript / Rust (Multilingual). This lists every training task
with its language, how many files its reference fix touches, base's screening results and RL v7's results in updates 20-38, then picks a screening list for update 25:
  - Python (R2E-Gym, real repos, our image tasks): reference fix touching >= --min-files files.
  - TS, JS, Rust from SWE-rebench image tasks and SWE-smith, whose gold patch passed our checks.
  - Not blocked (test repos, validation repos, rl_task_blocklist), not in either validation set, and not already saturated
    in RL v7 (every rollout around update 25 resolved).
  python data/build_stage2_candidates.py --out /home/cs769_dhruv/runs/stage2/screen_ids.txt
"""
import argparse
import collections
import csv
import glob
import json
import random
import re
from pathlib import Path

from repo_filter import RepoFilter

H = Path('/home/cs769_dhruv/runs')
DS = Path('/fsx/dhruv.savot/CS769_Datasets/train')
REPO = Path(__file__).resolve().parent.parent
LANG = {'rs': 'rust', 'javascript': 'js', 'typescript': 'ts'}


def files(patch):
    return len(set(re.findall(r'^diff --git a/(\S+)', patch or '', re.M)))


def screen_counts():
    """Base screening: task -> [resolved, runs], from per_task.csv files and result.json files."""
    c = collections.defaultdict(lambda: [0, 0])
    for f in ('screen-smith-v1', 'screen-v2', 'screen-r2e-v1'):
        p = H / f / 'per_task.csv'
        if p.exists():
            for r in csv.DictReader(open(p)):
                if r['outcome'] in ('crashed', 'missing'):
                    continue
                c[r['instance_id']][0] += r['outcome'] == 'resolved'
                c[r['instance_id']][1] += 1
    for f in glob.glob(str(H / 'screen-rebench-v1/tasks/*/*/evalscope.*/result.json')):
        r = json.load(open(f))
        if r.get('status') == 'graded':
            c[r['instance_id']][0] += bool(r.get('resolved'))
            c[r['instance_id']][1] += 1
    return c


def rl_counts(lo, hi):
    """RL v7 rollouts in updates lo..hi (policies near update 25): task -> [resolved, runs]."""
    c = collections.defaultdict(lambda: [0, 0])
    for k in range(lo, hi + 1):
        for f in glob.glob(str(H / f'rl-v7/update_{k}/rollouts/tasks/*/*/evalscope.*/result.json')):
            r = json.load(open(f))
            if r.get('status') == 'graded':
                c[r['instance_id']][0] += bool(r.get('resolved'))
                c[r['instance_id']][1] += 1
    return c


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--min-files', type=int, default=2)
    p.add_argument('--per-language', type=int, default=90, help='TS, JS and Rust tasks each to screen')
    p.add_argument('--python', type=int, default=180, help='multi-file Python tasks to screen')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    blocked = RepoFilter('exclusions.json', 'validation_repos.json')
    blocklist = set((H / 'rl_task_blocklist.txt').read_text().split()) if (H / 'rl_task_blocklist.txt').exists() else set()
    validation = set()
    for f in ('swe_gym_validation50_v1.txt', 'nonpython_validation50_v1.txt', 'nonpython_validation_v1.txt'):
        validation |= {l.split()[-1] for l in open(REPO / 'configs/tasks' / f) if l.strip()}
    checked = set()
    for f in ('image_tasks_selection_v1_checked.txt', 'swe_smith_selection_v1_checked.txt'):
        checked |= {l.split()[-1] for l in open(REPO / 'configs/tasks' / f) if l.strip()}
    screen, rl = screen_counts(), rl_counts(20, 38)

    rows = []
    for suite, path in (('swe_image', DS / 'image_rl_v2/train.jsonl'), ('swe_image', DS / 'r2e_rl_v1/train.jsonl'), ('swe_smith', DS / 'swe_smith_rl_v1/train.jsonl')):
        for line in open(path):
            t = json.loads(line)
            iid = t['instance_id']
            lang = LANG.get(str(t.get('language', '')).lower(), str(t.get('language', '')).lower())
            # Most tasks never had a gold-patch check; screening filters them instead (a task update 25 solves sometimes has
            # a working grader, and never-solved ones are dropped either way).
            why = 'blocked repo' if blocked.blocked(t['repo']) else 'blocklist' if iid in blocklist else 'validation task' if iid in validation else ''
            rs = rl.get(iid, [0, 0])
            if not why and rs[1] >= 4 and rs[0] == rs[1]:
                why = 'saturated in RL v7'
            elif not why and rs[1] >= 8 and rs[0] == 0:
                why = 'never solved in RL v7'
            rows.append({'suite': suite, 'instance_id': iid, 'repo': t['repo'], 'language': lang, 'gold_files': files(t.get('patch')),
                         'base_screen': screen.get(iid, [0, 0]), 'rl_u20_28': rs, 'excluded': why})
    seen, uniq = set(), []
    for r in rows:
        if r['instance_id'] not in seen:
            seen.add(r['instance_id'])
            uniq.append(r)
    rows = uniq

    rng = random.Random(a.seed)
    ok = [r for r in rows if not r['excluded']]
    # Tasks RL v7 already ran 4+ times around update 25 with mixed outcomes go straight to the pool.
    known = [r for r in ok if r['rl_u20_28'][1] >= 4 and 0 < r['rl_u20_28'][0] < r['rl_u20_28'][1]]
    ok = [r for r in ok if r not in known]
    pick = []
    py = [r for r in ok if r['language'] == 'python' and r['gold_files'] >= a.min_files]
    rng.shuffle(py)
    pick += py[:a.python]
    for lang in ('ts', 'js', 'rust'):
        for suite in ('swe_image', 'swe_smith'):
            pool = [r for r in ok if r['language'] == lang and r['suite'] == suite]
            rng.shuffle(pool)
            pick += pool[:a.per_language // 2]
    (Path(a.out).parent / 'pool_from_rl_v7.txt').write_text(''.join(f"{r['suite']} {r['instance_id']}\n" for r in known))
    print('mixed in RL v7 updates 20-38 (pool without screening):', dict(collections.Counter((r['language'], r['gold_files'] >= a.min_files) for r in known)))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(''.join(f"{r['suite']} {r['instance_id']}\n" for r in pick))
    (out.parent / 'candidates.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    print('all tasks', len(rows), 'excluded', dict(collections.Counter(r['excluded'] for r in rows if r['excluded'])))
    print('eligible by language', dict(collections.Counter(r['language'] for r in ok)))
    print('eligible python with >=%d gold files: %d' % (a.min_files, len(py)))
    print('picked', dict(collections.Counter((r['language'], r['suite']) for r in pick)), 'total', len(pick))
    print('picked base-screen solved>0 / unscreened / never:', collections.Counter(
        'solved' if r['base_screen'][0] else 'unscreened' if not r['base_screen'][1] else 'never' for r in pick))


if __name__ == '__main__':
    main()
