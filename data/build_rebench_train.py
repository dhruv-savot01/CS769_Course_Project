"""RL task pool from SWE-rebench-V2 (CC BY 4.0): real issues in the Multilingual languages, outside the test and
validation repos, limited to tasks whose log parser is in evals/rebench_parsers.py.

Real issues are closer to Multilingual than SWE-smith's injected bugs. At most PER_REPO tasks per repo and PER_LANGUAGE
per language, chosen at random with a fixed seed, so screening covers many repos.
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

from datasets import load_dataset

from repo_filter import RepoFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evals'))
from rebench_parsers import NAME_TO_PARSER  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
OUT = Path('/fsx/dhruv.savot/CS769_Datasets/train/rebench_rl_v1')
PER_REPO, PER_LANGUAGE = 2, {'go': 240, 'js': 160, 'ts': 160, 'rust': 160, 'php': 120, 'c': 120, 'cpp': 120}


def as_list(v):
    return json.loads(v) if isinstance(v, str) else list(v or [])


blocked = RepoFilter('exclusions.json', 'validation_repos.json')
pools = collections.defaultdict(lambda: collections.defaultdict(list))
for row in load_dataset('nebius/SWE-rebench-V2', split='train'):
    lang = row['language']
    if lang not in PER_LANGUAGE or blocked.blocked(row['repo']) or not row['problem_statement'].strip() or not as_list(row['FAIL_TO_PASS']):
        continue
    config = json.loads(row['install_config']) if isinstance(row['install_config'], str) else row['install_config']
    if config.get('log_parser') not in NAME_TO_PARSER:
        continue
    if lang == 'c' and not any(re.search(r'\.(c|h)$', f) for f in re.findall(r'^diff --git a/\S+ b/(\S+)$', row['patch'], re.M)):
        continue
    pools[lang][row['repo']].append({
        'source': 'swe-rebench-v2', 'instance_id': row['instance_id'], 'repo': row['repo'], 'language': lang,
        'problem_statement': row['problem_statement'], 'base_commit': row['base_commit'], 'patch': row['patch'],
        'test_patch': row['test_patch'], 'FAIL_TO_PASS': as_list(row['FAIL_TO_PASS']), 'PASS_TO_PASS': as_list(row['PASS_TO_PASS']),
        'image_name': row['image_name'], 'workdir': '/' + row['repo'].split('/')[1], 'test_cmd': config['test_cmd'],
        'log_parser': config['log_parser']})
rng = random.Random(772)
rows = []
for lang, by_repo in sorted(pools.items()):
    picked = []
    for repo in rng.sample(sorted(by_repo), len(by_repo)):
        picked += rng.sample(sorted(by_repo[repo], key=lambda t: t['instance_id']), min(PER_REPO, len(by_repo[repo])))
        if len(picked) >= PER_LANGUAGE[lang]:
            break
    rows += picked[:PER_LANGUAGE[lang]]
blocked.check(r['repo'] for r in rows)
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / 'train.jsonl', 'w') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')
(CONFIGS / 'tasks' / 'rebench_rl_screen_v1.txt').write_text('\n'.join(sorted(r['instance_id'] for r in rows)) + '\n')
print(len(rows), dict(collections.Counter(r['language'] for r in rows)), len({r['repo'] for r in rows}), 'repos')
