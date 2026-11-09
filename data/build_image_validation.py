"""Validation tasks for C, PHP and Ruby, the Multilingual languages SWE-smith doesn't cover.

Sources, both with a prebuilt Docker image per task:
- SWE-rebench-V2 (nebius/SWE-rebench-V2, CC BY 4.0) for PHP and C.
- MEnvData-SWE (ernie-research/MEnvData-SWE, Apache-2.0) for Ruby and C.
Repos are chosen at random with a fixed seed, before any model has run on them, and added to
configs/validation_repos.json so that no training source can use them. Every task needs an issue text and a
fail-to-pass test. C tasks must change .c or .h files, since some tasks labelled C are really Go.
"""
import collections
import glob
import json
import random
import re
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from repo_filter import RepoFilter, normalize

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
OUT = Path('/fsx/dhruv.savot/CS769_Datasets/validation/image_tasks_v1')
REPOS_PER_LANGUAGE, TASKS_PER_REPO = 12, 3


def as_list(value):
    return json.loads(value) if isinstance(value, str) else list(value or [])


def is_c_fix(patch):
    return any(re.search(r'\.(c|h)$', f) for f in re.findall(r'^diff --git a/\S+ b/(\S+)$', patch, re.M))


blocked = RepoFilter('exclusions.json', 'validation_repos.json')
candidates = collections.defaultdict(lambda: collections.defaultdict(list))  # language -> repo -> tasks

for row in load_dataset('nebius/SWE-rebench-V2', split='train'):
    lang = row['language']
    if lang not in ('php', 'c') or blocked.blocked(row['repo']) or not row['problem_statement'].strip():
        continue
    if not as_list(row['FAIL_TO_PASS']) or (lang == 'c' and not is_c_fix(row['patch'])):
        continue
    config = json.loads(row['install_config']) if isinstance(row['install_config'], str) else row['install_config']
    candidates[lang][row['repo']].append({
        'source': 'swe-rebench-v2', 'instance_id': row['instance_id'], 'repo': row['repo'], 'language': lang,
        'problem_statement': row['problem_statement'], 'base_commit': row['base_commit'], 'patch': row['patch'],
        'test_patch': row['test_patch'], 'FAIL_TO_PASS': as_list(row['FAIL_TO_PASS']), 'PASS_TO_PASS': as_list(row['PASS_TO_PASS']),
        'image_name': row['image_name'], 'workdir': '/' + row['repo'].split('/')[1],
        'test_cmd': config['test_cmd'], 'log_parser': config['log_parser'],
    })

menv = hf_hub_download('ernie-research/MEnvData-SWE', 'swe-images.jsonl', repo_type='dataset')
for line in open(menv):
    row = json.loads(line)
    lang = row['language'].lower()
    if lang not in ('ruby', 'c') or blocked.blocked(row['repo']) or not (row.get('problem_statement') or '').strip():
        continue
    if lang == 'c' and not is_c_fix(row['patch']):
        continue
    candidates[lang][row['repo']].append({
        'source': 'menvdata-swe', 'instance_id': row['instance_id'], 'repo': row['repo'], 'language': lang,
        'problem_statement': row['problem_statement'], 'base_commit': row['base_commit'], 'patch': row['patch'],
        'test_patch': row['test_patch'], 'FAIL_TO_PASS': [], 'PASS_TO_PASS': [],
        'image_name': 'mcatwj/' + row['image_name'], 'workdir': '/testbed', 'eval_script': row['eval_script'],
    })

rng = random.Random(769)
chosen, frozen = [], []
for lang in ('ruby', 'php', 'c'):
    repos = sorted(candidates[lang])
    picked = rng.sample(repos, min(REPOS_PER_LANGUAGE, len(repos)))
    for repo in sorted(picked):
        tasks = sorted(candidates[lang][repo], key=lambda t: t['instance_id'])
        chosen += rng.sample(tasks, min(TASKS_PER_REPO, len(tasks)))
        frozen.append(repo)
    print(lang, len(repos), 'repos available, picked', len(picked), '->', sum(t['language'] == lang for t in chosen), 'tasks')

# Freeze the repos before anything runs on them.
path = CONFIGS / 'validation_repos.json'
config = json.loads(path.read_text())
config['repos'] += sorted({'__'.join(normalize(r)) for r in frozen} - {'__'.join(normalize(r)) for r in config['repos']})
config['_comment_image_tasks'] = ('C, PHP and Ruby repos added 2026-11-07 by data/build_image_validation.py, chosen at random with seed '
                                  '769 before any model ran on them.')
path.write_text(json.dumps(config, indent=2) + '\n')

RepoFilter('exclusions.json').check(t['repo'] for t in chosen)
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / 'train.jsonl', 'w') as f:
    for t in chosen:
        f.write(json.dumps(t) + '\n')
(CONFIGS / 'tasks' / 'image_tasks_selection_v1.txt').write_text('\n'.join(sorted(t['instance_id'] for t in chosen)) + '\n')
print(len(chosen), 'tasks,', collections.Counter((t['language'], t['source']) for t in chosen))
