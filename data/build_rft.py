"""Rejection-sampling fine-tuning data: the base model's own resolved runs on training tasks (2026-11-11).

The runs come from base-model screening and from the first update of RL v2 and v3, whose policy was the base model. So
the data is in the model's own distribution and in EvalScope's exact format, unlike SFT v1's 27B-teacher traces.

Kept: resolved runs whose patch touches no test file, that never read the repo's future history, and that never
repeat one command 5 or more times. At most 2 per task, so that easy tasks don't dominate; tasks base rarely solves
count as much as tasks it always solves. Every repo goes through the exclusion and validation lists.
  python data/build_rft.py --out /home/cs769_dhruv/runs/rft-v1/data
"""
import argparse
import collections
import glob
import json
import os
import random
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

from repo_filter import RepoFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training'))
from rl_examples import READS_FUTURE, load_rollout, segments, to_template_messages  # noqa: E402
from build_sft import TOOLS, trained_positions  # noqa: E402

SOURCES = [  # run directories whose policy was the base model
    '/fsx/dhruv.savot/CS769_Runs/screen-v1',
    '/home/cs769_dhruv/runs/screen-v2',
    '/home/cs769_dhruv/runs/screen-smith-v1',
    '/home/cs769_dhruv/runs/screen-rebench-v1',
    '/home/cs769_dhruv/runs/rl-v2/update_0/rollouts',
    '/home/cs769_dhruv/runs/rl-v3/update_0/rollouts',
]
BLOCKLIST = Path('/home/cs769_dhruv/runs/rl_task_blocklist.txt')
TEST_PATH = re.compile(r'(^|/)(tests?|testing|spec|__tests__)(/|$)|(^|/)test_[^/]*$|_test\.[a-z]+$|\.test\.[a-z]+$|_spec\.rb$|Test\.java$|(^|/)conftest\.py$')
SEED = 769


def commands(messages):
    for m in messages:
        for call in m.get('tool_calls') or []:
            try:
                yield json.loads(call['function']['arguments']).get('command', '').strip()
            except (ValueError, AttributeError, TypeError):
                yield str(call['function'].get('arguments'))


def repo_of(suite, instance_id):
    return (instance_id.rsplit('.', 1)[0] if suite == 'swe_smith' else instance_id.rsplit('-', 1)[0]).replace('__', '/', 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--model', default='/fsx/dhruv.savot/CS769_Models/Qwen3.5-4B')
    p.add_argument('--max-tokens', type=int, default=40000)
    p.add_argument('--per-task', type=int, default=2)
    p.add_argument('--max-repeats', type=int, default=4, help='drop a run that issues one command more often than this')
    p.add_argument('--sources', nargs='+', default=SOURCES, help='run directories whose policy is the model being trained (default: base)')
    a = p.parse_args()
    blocked = RepoFilter('exclusions.json', 'validation_repos.json')
    blocked_tasks = set(BLOCKLIST.read_text().split()) if BLOCKLIST.exists() else set()
    tok = AutoTokenizer.from_pretrained(a.model)
    stats = collections.Counter()
    by_task = collections.defaultdict(list)
    for source in a.sources:
        for job in sorted(glob.glob(f'{source}/tasks/*/*/evalscope.*')):
            suite, instance_id = Path(job).parts[-3], Path(job).parts[-2]
            r = load_rollout(Path(job))
            if not r or r['reward'] < 1.0:
                continue
            stats['resolved'] += 1
            if instance_id in blocked_tasks:
                stats['blocklisted_task'] += 1
                continue
            if blocked.blocked(repo_of(suite, instance_id)):
                raise SystemExit(f'BUILD FAILED, blocked repo {repo_of(suite, instance_id)} in {job}')
            files = re.findall(r'^diff --git a/\S+ b/(\S+)$', r['patch'], re.M)
            if any(TEST_PATH.search(f) for f in files):
                stats['touches_tests'] += 1
                continue
            cmds = list(commands(r['messages']))
            if any(READS_FUTURE.search(c) for c in cmds):
                stats['reads_history'] += 1
                continue
            if cmds and max(collections.Counter(cmds).values()) > a.max_repeats:
                stats['repeats'] += 1
                continue
            by_task[(suite, instance_id)].append((job, r))
    rng = random.Random(SEED)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    with open(out / 'shard-00000.jsonl', 'w') as shard:
        for task in sorted(by_task):
            runs = by_task[task]
            rng.shuffle(runs)
            kept = 0
            for job, r in runs:
                if kept >= a.per_task:
                    break
                rendered = [tok.apply_chat_template(s, tools=TOOLS, tokenize=True, return_dict=False)
                            for s in segments(to_template_messages(r['messages']))]
                if len(rendered[-1]) > a.max_tokens:
                    stats['too_long'] += 1
                    continue
                for ids in rendered:
                    positions = trained_positions(ids, tok)
                    if positions:
                        shard.write(json.dumps({'instance_id': task[1], 'input_ids': ids, 'train_positions': positions, 'weight': 1.0}) + '\n')
                        stats['examples'] += 1
                        stats['trained_tokens'] += len(positions)
                manifest.append(job)
                kept += 1
            stats['tasks'] += kept > 0
    stats['runs'] = len(manifest)
    (out / 'manifest.txt').write_text('\n'.join(manifest) + '\n')
    (out / 'stats.json').write_text(json.dumps(stats, indent=1))
    print(dict(stats), collections.Counter(Path(j).parts[-3] for j in manifest))


if __name__ == '__main__':
    main()
