"""Build heldout_ml_v1: a language-balanced, held-out check set from Multi-SWE-bench and SWE-bench Pro (Dhruv 2026-11-20).

Purpose: check that the gain over base holds on new data in a different harness (OpenHands). Like the test suites, it is
evaluation-only: nothing here may feed training, prompts or checkpoint choice.

Tasks come only from repos that are neither SWE-bench test repos (configs/exclusions.json) nor in any training set we used.
About 40 tasks per language (seed 769); C++ has only 13 held-out tasks. Inputs are the pinned Hugging Face files:
  ByteDance-Seed/Multi-SWE-bench_mini @ d0fab3cc  multi_swe_bench_mini.jsonl
  ByteDance-Seed/Multi-SWE-bench      @ 56ff018c  <lang>/<org>__<repo>_dataset.jsonl (extra held-out repos)
  ScaleAI/SWE-bench_Pro               @ 2d52cb3d  data/default/test-00000-of-00001.parquet

  python data/build_heldout_multilang.py --downloads <dir with the files above> --out <DATA_ROOT>/test/heldout_ml_v1
"""
import argparse
import collections
import glob
import json
import random
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
TRAIN_SETS = ['image_rl_v2', 'r2e_rl_v1', 'rebench_rl_v1', 'swe_smith_rl_v1']
SWE_GYM_REPOS = ['getmoto/moto', 'python/mypy', 'iterative/dvc', 'pandas-dev/pandas', 'conan-io/conan', 'pydantic/pydantic',
                 'facebookresearch/hydra', 'dask/dask', 'bokeh/bokeh', 'modin-project/modin', 'Project-MONAI/MONAI']
# Per language: (Multi-SWE-bench count, SWE-bench Pro count)
PLAN = {'python': (0, 40), 'go': (20, 20), 'javascript': (20, 20), 'typescript': (40, 0), 'java': (40, 0), 'c': (40, 0),
        'cpp': (40, 0), 'rust': (40, 0)}
MSB_LANG = {'js': 'javascript', 'ts': 'typescript', 'c++': 'cpp'}
PRO_LANG = {'js': 'javascript', 'ts': 'typescript'}


def norm(repo):
    return repo.lower().replace('/', '__').strip()


def blocked_repos(data_root):
    blocked = {norm(r): 'test repo' for r in json.loads((REPO / 'configs/exclusions.json').read_text())['repos']}
    for name in TRAIN_SETS:
        for line in open(Path(data_root) / 'train' / name / 'train.jsonl'):
            repo = json.loads(line).get('repo') or ''
            if name == 'swe_smith_rl_v1':  # swesmith/<owner>__<repo>.<commit>
                repo = repo.split('/')[-1].rsplit('.', 1)[0]
            blocked.setdefault(norm(repo), f'training ({name})')
    for repo in SWE_GYM_REPOS:
        blocked.setdefault(norm(repo), 'training (SWE-Gym)')
    return blocked


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--downloads', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--data-root', default='/fsx/dhruv.savot/CS769_Datasets')
    p.add_argument('--seed', type=int, default=769)
    a = p.parse_args()
    d = Path(a.downloads)
    blocked = blocked_repos(a.data_root)

    msb = {}
    for path in [d / 'msb_mini.jsonl', *sorted(glob.glob(str(d / 'full/*/*.jsonl')))]:
        for line in open(path):
            row = json.loads(line)
            row.setdefault('language', Path(path).parent.name)
            msb.setdefault(row['instance_id'], row)
    pro = pd.read_parquet(d / 'pro_default.parquet').to_dict('records')

    pools = collections.defaultdict(lambda: {'msb': [], 'pro': []})
    for row in msb.values():
        if norm(f"{row['org']}/{row['repo']}") not in blocked:
            pools[MSB_LANG.get(row['language'], row['language'])]['msb'].append(row)
    for row in pro:
        if norm(row['repo']) not in blocked:
            pools[PRO_LANG.get(row['repo_language'], row['repo_language'])]['pro'].append(row)

    rng = random.Random(a.seed)
    chosen_msb, chosen_pro, lines = [], [], []
    for lang, (n_msb, n_pro) in PLAN.items():
        for source, n, out in (('msb', n_msb, chosen_msb), ('pro', n_pro, chosen_pro)):
            pool = sorted(pools[lang][source], key=lambda r: r['instance_id'])
            take = rng.sample(pool, min(n, len(pool)))
            out.extend(take)
            lines += [f"{source} {r['instance_id']} {lang}" for r in sorted(take, key=lambda r: r['instance_id'])]
            print(f'{lang:<11} {source}: {len(take)} of {len(pool)} held-out')

    # The overlap rule is the point of this set, so check it again on the output.
    for row in chosen_msb:
        assert norm(f"{row['org']}/{row['repo']}") not in blocked, row['instance_id']
    for row in chosen_pro:
        assert norm(row['repo']) not in blocked, row['instance_id']

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'multi_swe_bench.jsonl', 'w') as f:
        for row in chosen_msb:
            f.write(json.dumps(row) + '\n')
    pd.DataFrame(chosen_pro).to_json(out / 'swe_bench_pro.jsonl', orient='records', lines=True)
    (out / 'tasks.txt').write_text('\n'.join(lines) + '\n')
    (REPO / 'configs/tasks/heldout_ml_v1.txt').write_text('\n'.join(lines) + '\n')
    (out / 'manifest.json').write_text(json.dumps({
        'sources': {'Multi-SWE-bench_mini': 'd0fab3ccc7dff232fcaac234cf8af9a2efeaccf6',
                    'Multi-SWE-bench': '56ff018c04a38e27ada1e9d0a6d5839a51f88f0d',
                    'SWE-bench_Pro': '2d52cb3df914a3fcf80c7f66738b3a88ae37fc50'},
        'seed': a.seed, 'plan': PLAN, 'tasks': len(lines),
        'blocked_repos': len(blocked)}, indent=1))
    print(f'{len(lines)} tasks -> {out}')


if __name__ == '__main__':
    main()
