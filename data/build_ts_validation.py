"""TypeScript validation tasks from SWE-rebench-V2, added to the C/PHP/Ruby set (validation/image_tasks_v1).

Same rules as data/build_image_validation.py: repos chosen at random with a fixed seed before any model runs on them,
frozen into configs/validation_repos.json, issue text and a fail-to-pass test required. Only tasks graded by
parse_log_js_4, which 93% of SWE-rebench-V2's TypeScript tasks use, so one copied parser covers them.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

from repo_filter import RepoFilter, normalize

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
OUT = Path('/fsx/dhruv.savot/CS769_Datasets/validation/image_tasks_v1/train.jsonl')
blocked = RepoFilter('exclusions.json', 'validation_repos.json')
pools = defaultdict(list)
for row in load_dataset('nebius/SWE-rebench-V2', split='train'):
    if row['language'] != 'ts' or blocked.blocked(row['repo']) or not row['problem_statement'].strip():
        continue
    config = json.loads(row['install_config']) if isinstance(row['install_config'], str) else row['install_config']
    f2p = json.loads(row['FAIL_TO_PASS']) if isinstance(row['FAIL_TO_PASS'], str) else list(row['FAIL_TO_PASS'] or [])
    if config.get('log_parser') != 'parse_log_js_4' or not f2p:
        continue
    p2p = json.loads(row['PASS_TO_PASS']) if isinstance(row['PASS_TO_PASS'], str) else list(row['PASS_TO_PASS'] or [])
    pools[row['repo']].append({
        'source': 'swe-rebench-v2', 'instance_id': row['instance_id'], 'repo': row['repo'], 'language': 'ts',
        'problem_statement': row['problem_statement'], 'base_commit': row['base_commit'], 'patch': row['patch'],
        'test_patch': row['test_patch'], 'FAIL_TO_PASS': f2p, 'PASS_TO_PASS': p2p, 'image_name': row['image_name'],
        'workdir': '/' + row['repo'].split('/')[1], 'test_cmd': config['test_cmd'], 'log_parser': config['log_parser']})
rng = random.Random(771)
picked = rng.sample(sorted(pools), 12)
chosen = [t for repo in sorted(picked) for t in rng.sample(sorted(pools[repo], key=lambda t: t['instance_id']), min(3, len(pools[repo])))]
path = CONFIGS / 'validation_repos.json'
config = json.loads(path.read_text())
config['repos'] += sorted({'__'.join(normalize(r)) for r in picked} - {'__'.join(normalize(r)) for r in config['repos']})
config['_comment_ts'] = 'TypeScript repos added 2026-11-07 by data/build_ts_validation.py, seed 771, before any model ran on them.'
path.write_text(json.dumps(config, indent=2) + '\n')
existing = {json.loads(l)['instance_id'] for l in open(OUT)}
with open(OUT, 'a') as f:
    for t in chosen:
        if t['instance_id'] not in existing:
            f.write(json.dumps(t) + '\n')
(CONFIGS / 'tasks' / 'image_tasks_ts_v1.txt').write_text('\n'.join(sorted(t['instance_id'] for t in chosen)) + '\n')
print(len(pools), 'repos available;', len(chosen), 'tasks from', len(picked), 'repos')
