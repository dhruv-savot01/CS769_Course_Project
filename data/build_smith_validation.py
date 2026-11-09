"""Write the non-Python validation task list from SWE-smith, using only the frozen validation repos.

Tasks need an issue text, since an empty prompt tells the agent nothing. Each repo gives the same number of tasks,
chosen at random with a fixed seed and without looking at any results.
"""
import collections
import json
import random
import re
from pathlib import Path

from datasets import load_dataset

from repo_filter import RepoFilter, normalize

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
LANGS = ['go', 'java', 'js', 'rs', 'ts', 'cpp']
PER_REPO = 12

wanted = {normalize(r) for r in json.loads((CONFIGS / 'validation_repos.json').read_text())['repos']}
test_repos = RepoFilter('exclusions.json')
pools = collections.defaultdict(list)
for lang in LANGS:
    for row in load_dataset(f'SWE-bench/SWE-smith-{lang}', split='train'):
        key = normalize(row['repo'])
        if key in wanted and row['problem_statement'].strip() and row['FAIL_TO_PASS']:
            if test_repos.blocked(row['repo']):
                raise SystemExit(f"{row['repo']} is a test-suite repo")
            pools[(lang, row['repo'])].append(row['instance_id'])
rng = random.Random(769)
chosen = []
for (lang, repo), ids in sorted(pools.items()):
    picked = rng.sample(sorted(ids), min(PER_REPO, len(ids)))
    chosen += picked
    print(lang, repo, len(ids), 'with issue text, picked', len(picked))
missing = wanted - {normalize(r) for _, r in pools}
print('validation repos with no usable SWE-smith task:', sorted('/'.join(m) for m in missing))
(CONFIGS / 'tasks' / 'swe_smith_selection_v1.txt').write_text('\n'.join(sorted(chosen)) + '\n')
print(len(chosen), 'tasks')

# The tasks themselves, for the runner and EvalScope, in the validation split outside the repo.
out = Path('/fsx/dhruv.savot/CS769_Datasets/validation/swe_smith_v1')
out.mkdir(parents=True, exist_ok=True)
keep = set(chosen)
with open(out / 'train.jsonl', 'w') as f:
    for lang in LANGS:
        for row in load_dataset(f'SWE-bench/SWE-smith-{lang}', split='train'):
            if row['instance_id'] in keep:
                f.write(json.dumps({**row, 'language': lang}) + '\n')
print('wrote', out / 'train.jsonl')
