"""Rescore finished EvalScope test runs with the official SWE-bench harness (swebench==4.1.0).

No model runs: each task's final patch (the one EvalScope graded) is re-graded by
`swebench.harness.run_evaluation` against the pinned Hugging Face dataset revision, in the
official prebuilt `swebench/sweb.eval.x86_64.*` images. Only patches are read, never trajectories.

    python evals/official_rescore.py --out /home/cs769_dhruv/runs/official-rescore-v1 \
        --run base=/fsx/dhruv.savot/CS769_Runs/baseline-v1 \
        --run rl-v7-u25=/home/cs769_dhruv/runs/test-v2-rl-v7-update_25 \
        --run rl-v8-u5=/home/cs769_dhruv/runs/test-v3-rl-v8-update_5

Images are pulled one chunk ahead and removed after the chunk is graded, unless they were
already on the node when the script started (those are left alone). Every pull is logged to
<out>/pulled_images.txt, which is the record that the images removed are ours.
Writes <out>/official.csv (one row per run, suite, task) and <out>/summary.md.
"""
import argparse, csv, json, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from swebench.harness.test_spec.test_spec import make_test_spec

HF = Path(os.environ.get('HF_HOME', '/fsx/dhruv.savot/.cache/huggingface')) / 'hub'
SUITES = {  # suite -> (HF dataset, pinned revision; the snapshot EvalScope read in runs #1, #2, #5)
    'verified': ('princeton-nlp/SWE-bench_Verified', 'c104f840cc67f8b6eec6f759ebc8b2693d585d4a'),
    'multilingual': ('SWE-bench/SWE-bench_Multilingual', '846e647b9f33c0b51b739d005d13d85493c9af09'),
}


def sh(*cmd, timeout=None):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def load_suite(suite, out):
    name, rev = SUITES[suite]
    parquet = HF / f"datasets--{name.replace('/', '--')}" / 'snapshots' / rev / 'data' / 'test-00000-of-00001.parquet'
    rows = pd.read_parquet(parquet).to_dict('records')
    path = out / f'dataset_{suite}.json'
    path.write_text(json.dumps(rows, default=str))
    return {r['instance_id']: r for r in rows}, path


def our_outcomes(run_dir):
    with open(Path(run_dir) / 'per_task.csv') as f:
        return {(r['suite'], r['instance_id']): r['outcome'] for r in csv.DictReader(f) if r['harness'] == 'evalscope'}


def patch_of(run_dir, suite, iid):
    p = Path(run_dir) / 'tasks' / suite / iid / 'evalscope' / 'result.json'
    if not p.exists():
        return ''
    return json.loads(p.read_text()).get('patch') or ''


class Images:
    def __init__(self, out):
        self.preexisting = set(sh('docker', 'images', '--format', '{{.Repository}}:{{.Tag}}').stdout.split())
        self.log = open(out / 'pulled_images.txt', 'a')
        self.lock = threading.Lock()

    def pull(self, image):
        if image in self.preexisting:
            return True
        for attempt in range(30):
            r = sh('docker', 'pull', '-q', image, timeout=3600)
            if r.returncode == 0:
                with self.lock:
                    self.log.write(f'{time.strftime("%FT%TZ", time.gmtime())}\t{image}\n'); self.log.flush()
                return True
            err = r.stderr.lower()
            if 'not found' in err or 'manifest unknown' in err:
                print(f'no image {image}: {r.stderr.strip()[:200]}', flush=True); return False
            time.sleep(min(600, 30 * (attempt + 1)))  # rate limit or network: back off
        return False

    def remove(self, image):
        if image not in self.preexisting:
            sh('docker', 'rmi', image, timeout=600)


def run_chunk(out, suite, dataset_path, ids, runs, preds, workers):
    for name in runs:
        chunk_preds = out / 'chunks' / f'{suite}_{name}_{ids[0]}.jsonl'
        chunk_preds.parent.mkdir(exist_ok=True)
        todo = [i for i in ids if not (out / 'logs' / 'run_evaluation' / f'{name}_{suite}' / name / i / 'report.json').exists()]
        if not todo:
            continue
        with open(chunk_preds, 'w') as f:
            for i in todo:
                f.write(json.dumps({'instance_id': i, 'model_name_or_path': name, 'model_patch': preds[name][i]}) + '\n')
        cmd = [sys.executable, '-m', 'swebench.harness.run_evaluation', '--dataset_name', str(dataset_path), '--split', 'test',
               '--predictions_path', str(chunk_preds), '--run_id', f'{name}_{suite}', '--max_workers', str(workers),
               '--cache_level', 'instance', '--namespace', 'swebench', '--timeout', '1800', '--report_dir', str(out / 'reports'),
               '--instance_ids', *todo]
        with open(out / 'harness.log', 'a') as log:
            subprocess.run(cmd, cwd=out, stdout=log, stderr=subprocess.STDOUT)


def official_result(out, name, suite, iid, patch):
    if not patch.strip():
        return 'empty_patch'  # the harness skips empty patches; a failure in both graders
    rep = out / 'logs' / 'run_evaluation' / f'{name}_{suite}' / name / iid / 'report.json'
    if not rep.exists():
        return 'harness_error'
    r = json.loads(rep.read_text()).get(iid, {})
    return 'resolved' if r.get('resolved') else 'unresolved'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--run', action='append', required=True, help='name=run_dir')
    ap.add_argument('--suites', default='verified,multilingual')
    ap.add_argument('--chunk', type=int, default=32)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--pull-workers', type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = dict(r.split('=', 1) for r in args.run)
    images = Images(args.out)
    rows = []
    for suite in args.suites.split(','):
        instances, dataset_path = load_suite(suite, args.out)
        ids = sorted(instances)
        preds = {n: {i: patch_of(d, suite, i) for i in ids} for n, d in runs.items()}
        image = {i: make_test_spec(instances[i], namespace='swebench').instance_image_key for i in ids}
        chunks = [ids[k:k + args.chunk] for k in range(0, len(ids), args.chunk)]
        pullers, ahead = ThreadPoolExecutor(args.pull_workers), ThreadPoolExecutor(1)
        pull_chunk = lambda c: list(pullers.map(images.pull, [image[i] for i in c]))
        nxt = ahead.submit(pull_chunk, chunks[0])
        for k, c in enumerate(chunks):
            got = nxt.result()
            if k + 1 < len(chunks):  # pull the next chunk while this one is graded
                nxt = ahead.submit(pull_chunk, chunks[k + 1])
            run_chunk(args.out, suite, dataset_path, c, runs, preds, args.workers)
            for i in c:
                images.remove(image[i])
            done = sum(len(x) for x in chunks[:k + 1])
            print(f'{time.strftime("%T")} {suite}: {done}/{len(ids)} graded, {sum(got)} of {len(c)} images in last chunk', flush=True)
        for n, d in runs.items():
            ours = our_outcomes(d)
            for i in ids:
                rows.append({'run': n, 'suite': suite, 'instance_id': i, 'evalscope': ours.get((suite, i), 'missing'),
                             'official': official_result(args.out, n, suite, i, preds[n][i])})
    with open(args.out / 'official.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summarize(args.out, rows, list(runs), args.suites.split(','))


def summarize(out, rows, names, suites):
    df = pd.DataFrame(rows)
    df['es_res'] = df.evalscope == 'resolved'
    df['off_res'] = df.official == 'resolved'
    lines = ['# Official SWE-bench grader vs EvalScope', '',
             f'swebench 4.1.0 `run_evaluation`, prebuilt `swebench/` images; datasets ' +
             ', '.join(f'`{n}@{r[:8]}`' for n, r in SUITES.values()) + '. Denominator is the full suite.', '',
             '| Run | Suite | EvalScope | Official | Agree | EvalScope only | Official only | Harness errors |', '|---|---|---|---|---|---|---|---|']
    for n in names:
        for s in suites:
            d = df[(df.run == n) & (df.suite == s)]
            lines.append(f'| {n} | {s} | {d.es_res.sum()}/{len(d)} | {d.off_res.sum()}/{len(d)} | {(d.es_res == d.off_res).mean():.1%} '
                         f'| {(d.es_res & ~d.off_res).sum()} | {(~d.es_res & d.off_res).sum()} | {(d.official == "harness_error").sum()} |')
    lines += ['', '## Paired gain over base under each grader (95% bootstrap over tasks, 10,000 resamples, seed 0)', '',
              '| Run | Suite | EvalScope gain | Official gain |', '|---|---|---|---|']
    import numpy as np
    rng = np.random.default_rng(0)
    for n in names[1:]:
        for s in suites:
            cells = []
            for col in ('es_res', 'off_res'):
                b = df[(df.run == names[0]) & (df.suite == s)].set_index('instance_id')[col]
                t = df[(df.run == n) & (df.suite == s)].set_index('instance_id')[col].reindex(b.index)
                diff = (t.astype(int) - b.astype(int)).to_numpy()
                boots = diff[rng.integers(0, len(diff), (10000, len(diff)))].mean(1)
                cells.append(f'{100 * diff.mean():+.1f} ({100 * np.percentile(boots, 2.5):+.1f} to {100 * np.percentile(boots, 97.5):+.1f})')
            lines.append(f'| {n} | {s} | {cells[0]} | {cells[1]} |')
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
