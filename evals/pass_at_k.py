"""pass@k by group for a run with n runs per task (2026-11-17, stage-2 screening of RL v7 update 25).

pass@k uses the unbiased estimator 1 - C(n-c, k) / C(n, k) per task (Chen et al. 2021), averaged over tasks. Crashed
runs are left out of a task's n, and a task left with fewer than k graded runs is skipped for that k. Groups come from the
candidate table written by data/build_stage2_candidates.py (language, source suite, files the reference fix touches).
  python evals/pass_at_k.py --run-dir /home/cs769_dhruv/runs/screen-stage2-u25 --candidates /home/cs769_dhruv/runs/stage2/candidates.jsonl
"""
import argparse
import collections
import glob
import json
from math import comb
from pathlib import Path


def pass_at_k(n, c, k):
    if n < k:
        return None
    return 1.0 - (comb(n - c, k) / comb(n, k) if n - c >= k else 0.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True)
    p.add_argument('--candidates', required=True)
    p.add_argument('--min-files', type=int, default=2)
    p.add_argument('--out', help='per-task counts as JSON lines')
    a = p.parse_args()
    meta = {json.loads(l)['instance_id']: json.loads(l) for l in open(a.candidates)}
    runs = collections.defaultdict(lambda: [0, 0, 0])  # graded, resolved, crashed
    for f in glob.glob(f'{a.run_dir}/tasks/*/*/evalscope.*/result.json'):
        r = json.load(open(f))
        t = runs[r['instance_id']]
        if r.get('status') == 'graded' and r.get('crashed') not in (True, 'True'):
            t[0] += 1
            t[1] += r.get('resolved') in (True, 'True')
        else:
            t[2] += 1

    def group(iid):
        m = meta.get(iid, {})
        lang = m.get('language', '?')
        if lang == 'python':
            return f"python, fix touches >={a.min_files} files" if m.get('gold_files', 0) >= a.min_files else 'python, 1-file fix'
        return f"{lang} ({'SWE-rebench' if m.get('suite') == 'swe_image' else 'SWE-smith'})"

    groups = collections.defaultdict(list)
    for iid, (n, c, crashed) in runs.items():
        groups[group(iid)].append((iid, n, c, crashed))
    kmax = max((n for g in groups.values() for _, n, _, _ in g), default=0)
    print(f'{sum(len(g) for g in groups.values())} tasks, up to {kmax} graded runs each\n')
    head = ' | '.join(f'pass@{k}' for k in range(1, kmax + 1))
    print(f'| Group | Tasks | Solved 0/1/2/3/4/5 times | Mixed (usable for RL) | {head} | Crashed runs |')
    print('|' + '---|' * (5 + kmax))
    rows = sorted(groups.items())
    for name, ts in rows + [('all', [t for _, g in rows for t in g])]:
        dist = collections.Counter(c for _, n, c, _ in ts if n == kmax)
        mixed = sum(1 for _, n, c, _ in ts if n and 0 < c < n)
        cells = []
        for k in range(1, kmax + 1):
            vals = [v for _, n, c, _ in ts if (v := pass_at_k(n, c, k)) is not None]
            cells.append(f'{100 * sum(vals) / len(vals):.1f}%' if vals else '-')
        print(f"| {name} | {len(ts)} | {'/'.join(str(dist.get(i, 0)) for i in range(kmax + 1))} | {mixed} | {' | '.join(cells)} | {sum(t[3] for t in ts)} |")
    if a.out:
        Path(a.out).write_text(''.join(json.dumps({'instance_id': iid, 'group': name, 'graded': n, 'resolved': c, 'crashed': cr}) + '\n'
                                       for name, ts in rows for iid, n, c, cr in ts))


if __name__ == '__main__':
    main()
