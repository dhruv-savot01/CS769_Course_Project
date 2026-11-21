"""RL training tasks from R2E-Gym (R2E-Gym/R2E-Gym-Subset, Apache-2.0), in the swe_image suite's format (2026-11-12).

DeepSWE (Qwen3-32B) and the published Qwen3.5-4B RL runs (FC-SWE, Arctic-SWE) got their largest SWE-bench gains from
R2E-Gym, while SWE-smith's injected bugs and SWE-Gym gave little. Its 10 repos are outside the SWE-bench test repos and
our validation repos; every repo still goes through the exclusion lists.

Each task has a prebuilt image whose /testbed is at the commit before the fix, with the full repo history, the hidden
tests in /r2e_tests and the test script at /testbed/run_tests.sh. The agent's image (evals/prepare_image.sh) has the
future history scrubbed and both test paths deleted. Grading (evals/grade_image_task.py) uses the original image and
R2E-Gym's own rule: the hidden tests' statuses must match expected_output_json exactly. The agent sees the task's
issue text between [ISSUE] and [/ISSUE], as in R2E-Gym's own harness, through EvalScope's unchanged SWE-bench prompt.

A fixed-seed sample of --per-repo tasks per repo is written, for screening.
  python data/build_r2e_train.py --out /fsx/dhruv.savot/CS769_Datasets/train/r2e_rl_v1
"""
import argparse
import ast
import collections
import difflib
import json
import random
import re
from pathlib import Path

from datasets import load_dataset

from repo_filter import RepoFilter

REVISION = '2e8108ff942f24fcb5686badfaf7f9a8808566d5'
REPOS = {'orange3': 'biolab/orange3', 'pandas': 'pandas-dev/pandas', 'numpy': 'numpy/numpy', 'pillow': 'python-pillow/Pillow',
         'aiohttp': 'aio-libs/aiohttp', 'tornado': 'tornadoweb/tornado', 'pyramid': 'Pylons/pyramid', 'scrapy': 'scrapy/scrapy',
         'datalad': 'datalad/datalad', 'coveragepy': 'nedbat/coveragepy'}
TEST_PATH = re.compile(r'(^|/)(tests?|testing)(/|$)|(^|/)test_[^/]*$|_test\.py$|(^|/)conftest\.py$')
SEED = 769


def issue_text(statement):
    found = re.search(r'\[ISSUE\](.*)\[/ISSUE\]', statement, re.DOTALL)
    return (found.group(1) if found else statement).strip()


def gold_patch(parsed):
    """The fix's non-test files as one unified diff, rebuilt from the commit's before and after contents."""
    out = []
    for d in parsed['file_diffs']:
        if str(d.get('is_binary_file')) == 'True':
            continue
        header = d['header'] if isinstance(d['header'], dict) else ast.literal_eval(d['header'])  # stored as a Python repr; parsed, never run
        path = header['file']['path']
        if TEST_PATH.search(path):
            continue
        old, new = d.get('old_file_content') or '', d.get('new_file_content') or ''
        a = old.splitlines(keepends=True)
        b = new.splitlines(keepends=True)
        for lines in (a, b):
            if lines and not lines[-1].endswith('\n'):
                lines[-1] += '\n\\ No newline at end of file\n'
        body = ''.join(difflib.unified_diff(a, b, f'a/{path}' if old else '/dev/null', f'b/{path}' if new else '/dev/null'))
        if body:
            mode = '' if old and new else ('new file mode 100644\n' if new else 'deleted file mode 100644\n')
            out.append(f'diff --git a/{path} b/{path}\n{mode}{body}')
    return ''.join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--per-repo', type=int, default=40)
    a = p.parse_args()
    blocked = RepoFilter('exclusions.json', 'validation_repos.json')
    for name, repo in REPOS.items():
        if blocked.blocked(repo) or blocked.blocked(name):
            raise SystemExit(f'BUILD FAILED, {repo} is a test or validation repo')
    ds = load_dataset('R2E-Gym/R2E-Gym-Subset', split='train', revision=REVISION)
    by_repo = collections.defaultdict(list)
    for row in ds:
        if row['repo_name'] not in REPOS:
            continue
        expected = json.loads(row['expected_output_json'])
        if not expected or not row['problem_statement'].strip():
            continue
        by_repo[row['repo_name']].append(row)
    rng = random.Random(SEED)
    rows, stats = [], collections.Counter()
    for name in sorted(by_repo):
        for row in rng.sample(by_repo[name], min(a.per_repo, len(by_repo[name]))):
            parsed = json.loads(row['parsed_commit_content'])
            patch = gold_patch(parsed)
            if not patch:
                stats['no_gold_patch'] += 1
                continue
            instance_id = f"r2e__{name}-{row['commit_hash'][:12]}"
            rows.append({'source': 'r2e-gym', 'instance_id': instance_id, 'repo': REPOS[name], 'language': 'python',
                         'problem_statement': issue_text(row['problem_statement']), 'base_commit': 'HEAD', 'patch': patch,
                         'test_patch': '', 'FAIL_TO_PASS': sorted(json.loads(row['expected_output_json'])),
                         'PASS_TO_PASS': [], 'image_name': row['docker_image'], 'workdir': '/testbed',
                         'test_cmd': 'bash run_tests.sh', 'log_parser': 'r2e_pytest', 'hide_paths': '/r2e_tests /testbed/run_tests.sh',
                         'expected_output_json': row['expected_output_json'], 'r2e_revision': REVISION})
            stats[name] += 1
    blocked.check([r['repo'] for r in rows])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'train.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    (out / 'ids.txt').write_text('\n'.join(r['instance_id'] for r in rows) + '\n')
    print(len(rows), 'tasks', dict(stats))


if __name__ == '__main__':
    main()
