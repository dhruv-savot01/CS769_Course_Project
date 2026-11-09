"""RL task pool from SWE-smith's non-Python sets, from repos outside the test and validation lists.

Python training tasks come from SWE-Gym, so this covers the other Multilingual languages SWE-smith has. Each repo
gives at most PER_REPO tasks with issue text, chosen at random with a fixed seed, so no repo dominates screening.
"""
import collections
import json
import random
from pathlib import Path

from datasets import load_dataset

from repo_filter import RepoFilter

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
OUT = Path('/fsx/dhruv.savot/CS769_Datasets/train/swe_smith_rl_v1')
LANGS = ['go', 'java', 'js', 'rs', 'ts', 'cpp']
PER_REPO = 8

blocked = RepoFilter('exclusions.json', 'validation_repos.json')
rng = random.Random(770)
rows, by_lang = [], collections.Counter()
for lang in LANGS:
    pools = collections.defaultdict(list)
    for row in load_dataset(f'SWE-bench/SWE-smith-{lang}', split='train'):
        if row['problem_statement'].strip() and row['FAIL_TO_PASS'] and not blocked.blocked(row['repo']):
            pools[row['repo']].append(row)
    for repo in sorted(pools):
        for row in rng.sample(sorted(pools[repo], key=lambda r: r['instance_id']), min(PER_REPO, len(pools[repo]))):
            rows.append({**row, 'language': lang})
            by_lang[lang] += 1
blocked.check(r['repo'] for r in rows)
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / 'train.jsonl', 'w') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')
(CONFIGS / 'tasks' / 'swe_smith_rl_screen_v1.txt').write_text('\n'.join(sorted(r['instance_id'] for r in rows)) + '\n')
print(len(rows), dict(by_lang), len({r['repo'] for r in rows}), 'repos')
