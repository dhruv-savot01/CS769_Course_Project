"""Run stock SWE-agent (v1.1.0) as a second harness, for base and trained models side by side, and grade
the patches with the official SWE-bench harness (swebench 4.1.0).

Harness: SWE-agent's stock config/benchmarks/anthropic_filemap_multilingual.yaml for every suite, plus
configs/sweagent/cs769_v1.yaml, which sets only the model connection and the budgets fixed for all harnesses
(T 0.6 / top-p 0.95 / top-k 20, 250 model calls, 32k tokens per turn). Every model runs in the identical
config on the identical images.

Sandboxes: SWE-ReX normally builds an untagged image per task (the task image plus a standalone Python and
swe-rex) just before starting it. We build that same image with SWE-ReX's own Dockerfile text
(DockerDeployment.glibc_dockerfile), but tagged cs769-swea:<task> and labelled cs769.runner=sweagent, so
the images we create can be told apart and removed. The agent sees the same thing as stock.

Work goes in chunks: pull and build one chunk ahead, run every model on the chunk at the same time,
grade, then remove the chunk's images (only images pulled or built here; see <out>/images.txt).

    python evals/sweagent_run.py --suite verified --out /home/cs769_dhruv/runs/sweagent-v1 \
        --model base=http://10.0.228.21:18100/v1 --model rl-v8-u5=http://10.0.228.21:18101/v1
    python evals/sweagent_run.py --suite swe_gym --ids configs/tasks/x.txt --no-grade ...   # smoke, no test tasks
"""
import argparse, json, os, re, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R = Path(__file__).resolve().parents[1]
SWEA = Path(os.environ.get('SWEAGENT_DIR', '/fsx/dhruv.savot/src/SWE-agent'))
SWEA_BIN = Path(os.environ.get('SWEAGENT_ENV', '/fsx/dhruv.savot/envs/sweagent')) / 'bin'
STOCK_CONFIG = SWEA / 'config/benchmarks/anthropic_filemap_multilingual.yaml'
OUR_CONFIG = R / 'configs/sweagent/cs769_v1.yaml'
RESCORE = Path('/home/cs769_dhruv/runs/official-rescore-v1')   # pinned dataset exports (evals/official_rescore.py)
LABEL = 'cs769.runner=sweagent'


def sh(*cmd, timeout=None, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)


def tag_for(iid):
    return 'cs769-swea:' + re.sub(r'[^a-z0-9_.-]', '-', iid.lower())[:120]


def load_instances(suite, ids):
    """[(instance dict with instance_id, problem_statement, base_commit), base image]"""
    if suite in ('verified', 'multilingual'):
        from swebench.harness.test_spec.test_spec import make_test_spec
        rows = json.loads((RESCORE / f'dataset_{suite}.json').read_text())
        out = [(r, make_test_spec(r, namespace='swebench').instance_image_key) for r in rows]
    elif suite == 'swe_gym':
        from datasets import load_dataset
        rows = load_dataset('SWE-Gym/SWE-Gym', split='train')
        image = lambda iid: f"xingyaoww/sweb.eval.x86_64.{iid.replace('__', '_s_').lower()}:latest"   # = evals/swe_gym.docker_image
        out = [(dict(r), image(r['instance_id'])) for r in rows]
    else:
        raise SystemExit(f'unknown suite {suite}')
    if ids:
        want = set(ids)
        out = [x for x in out if x[0]['instance_id'] in want]
    return sorted(out, key=lambda x: x[0]['instance_id'])


class Images:
    def __init__(self, out):
        self.preexisting = set(sh('docker', 'images', '--format', '{{.Repository}}:{{.Tag}}').stdout.split())
        self.log = open(out / 'images.txt', 'a')
        self.lock = threading.Lock()
        from swerex.deployment.config import DockerDeploymentConfig
        from swerex.deployment.docker import DockerDeployment
        # The Dockerfile text SWE-ReX builds from, read without creating a deployment object (its finalizer hangs).
        from types import SimpleNamespace
        cfg = DockerDeploymentConfig(image='x', python_standalone_dir='/root')
        self.dockerfile = DockerDeployment.glibc_dockerfile.fget(SimpleNamespace(_config=cfg))

    def note(self, kind, image):
        with self.lock:
            self.log.write(f'{time.strftime("%FT%TZ", time.gmtime())}\t{kind}\t{image}\n'); self.log.flush()

    def prepare(self, iid, base):
        """Pull the task image and build its SWE-agent image. Returns an error string or ''."""
        if base not in self.preexisting:
            for attempt in range(20):
                r = sh('docker', 'pull', '-q', base, timeout=3600)
                if r.returncode == 0:
                    self.note('pulled', base); break
                if 'not found' in r.stderr.lower() or 'manifest unknown' in r.stderr.lower():
                    return f'no image {base}'
                time.sleep(min(600, 30 * (attempt + 1)))
            else:
                return f'pull failed {base}'
        tag = tag_for(iid)
        print(f'{time.strftime("%T")} building {tag}', flush=True)
        if sh('docker', 'image', 'inspect', tag).returncode == 0:
            return ''
        for attempt in range(3):
            r = sh('docker', 'build', '-q', '--build-arg', f'BASE_IMAGE={base}', '--label', LABEL, '-t', tag, '-',
                   input=self.dockerfile, timeout=3600)
            if r.returncode == 0:
                self.note('built', tag); return ''
            time.sleep(30)
        return f'build failed: {r.stderr.strip()[-300:]}'

    def remove(self, iid, base):
        sh('docker', 'rmi', tag_for(iid), timeout=600)
        if base not in self.preexisting:
            sh('docker', 'rmi', base, timeout=600)


def run_agent(out, suite, name, url, chunk, workers):
    """One sweagent run-batch over the chunk for one model."""
    d = out / name / suite
    d.mkdir(parents=True, exist_ok=True)
    todo = [inst for inst, _ in chunk if not (d / inst['instance_id'] / f"{inst['instance_id']}.pred").exists()]
    if not todo:
        return
    inst_file = d / f"instances_{todo[0]['instance_id']}.jsonl"
    with open(inst_file, 'w') as f:
        for inst in todo:
            f.write(json.dumps({'instance_id': inst['instance_id'], 'problem_statement': inst['problem_statement'],
                                'base_commit': inst['base_commit'], 'repo_name': 'testbed',
                                'image_name': tag_for(inst['instance_id'])}) + '\n')
    cmd = [str(SWEA_BIN / 'sweagent'), 'run-batch', '--config', str(STOCK_CONFIG), '--config', str(OUR_CONFIG),
           '--agent.model.api_base', url, '--instances.type', 'file', '--instances.path', str(inst_file),
           '--instances.deployment.python_standalone_dir', '', '--instances.deployment.pull', 'never',
           '--instances.deployment.docker_args', json.dumps(['--memory', '16g', '--cpus', '4']),
           '--num_workers', str(workers), '--output_dir', str(d), '--progress_bar', 'False']
    with open(d / 'sweagent.log', 'a') as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=SWEA, env={**os.environ, 'PATH': f'{SWEA_BIN}:{os.environ["PATH"]}'})


def pred(out, name, suite, iid):
    p = out / name / suite / iid / f'{iid}.pred'
    return (json.loads(p.read_text()).get('model_patch') or '') if p.exists() else ''


def exit_status(out, name, suite, iid):
    p = out / name / suite / iid / f'{iid}.traj'
    if not p.exists():
        return 'no_trajectory'
    try:
        info = json.loads(p.read_text()).get('info', {})
        return f"{info.get('exit_status')}|steps={len(json.loads(p.read_text()).get('trajectory', []))}"
    except Exception:
        return 'unreadable'


def grade(out, suite, name, chunk, workers):
    todo = [inst['instance_id'] for inst, _ in chunk
            if pred(out, name, suite, inst['instance_id']).strip()
            and not (out / 'logs/run_evaluation' / f'{name}_{suite}' / name / inst['instance_id'] / 'report.json').exists()]
    if not todo:
        return
    p = out / 'grading' / f'{suite}_{name}_{todo[0]}.jsonl'
    p.parent.mkdir(exist_ok=True)
    with open(p, 'w') as f:
        for i in todo:
            f.write(json.dumps({'instance_id': i, 'model_name_or_path': name, 'model_patch': pred(out, name, suite, i)}) + '\n')
    cmd = [str(Path(os.environ.get('EVAL_PY', '/fsx/dhruv.savot/envs/cs769-eval/bin/python'))), '-m', 'swebench.harness.run_evaluation',
           '--dataset_name', str(RESCORE / f'dataset_{suite}.json'), '--split', 'test', '--predictions_path', str(p),
           '--run_id', f'{name}_{suite}', '--max_workers', str(workers), '--cache_level', 'instance', '--namespace', 'swebench',
           '--timeout', '1800', '--report_dir', str(out / 'reports'), '--instance_ids', *todo]
    with open(out / 'grading.log', 'a') as log:
        subprocess.run(cmd, cwd=out, stdout=log, stderr=subprocess.STDOUT)


def result(out, name, suite, iid):
    patch = pred(out, name, suite, iid)
    if not (out / name / suite / iid / f'{iid}.pred').exists():
        return 'no_prediction'
    if not patch.strip():
        return 'empty_patch'
    rep = out / 'logs/run_evaluation' / f'{name}_{suite}' / name / iid / 'report.json'
    if not rep.exists():
        return 'harness_error'
    return 'resolved' if json.loads(rep.read_text()).get(iid, {}).get('resolved') else 'unresolved'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--model', action='append', required=True, help='name=openai base url')
    ap.add_argument('--ids', help='file with one instance id per line (default: the whole suite)')
    ap.add_argument('--chunk', type=int, default=24)
    ap.add_argument('--workers', type=int, default=12, help='agent workers per model')
    ap.add_argument('--prep-workers', type=int, default=8)
    ap.add_argument('--no-grade', action='store_true')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    models = dict(m.split('=', 1) for m in args.model)
    ids = [l.strip() for l in open(args.ids) if l.strip()] if args.ids else None
    insts = load_instances(args.suite, ids)
    images = Images(args.out)
    chunks = [insts[k:k + args.chunk] for k in range(0, len(insts), args.chunk)]
    prep_pool, ahead = ThreadPoolExecutor(args.prep_workers), ThreadPoolExecutor(1)
    prep = lambda c: dict(zip([i['instance_id'] for i, _ in c], prep_pool.map(lambda x: images.prepare(x[0]['instance_id'], x[1]), c)))
    nxt = ahead.submit(prep, chunks[0])
    errors = {}
    for k, c in enumerate(chunks):
        errs = nxt.result()
        if k + 1 < len(chunks):
            nxt = ahead.submit(prep, chunks[k + 1])
        errors.update({i: e for i, e in errs.items() if e})
        ok = [x for x in c if not errs.get(x[0]['instance_id'])]
        with ThreadPoolExecutor(len(models)) as pool:
            list(pool.map(lambda nm: run_agent(args.out, args.suite, nm, models[nm], ok, args.workers), models))
        if not args.no_grade:
            for nm in models:
                grade(args.out, args.suite, nm, ok, 16)
        for inst, base in c:
            images.remove(inst['instance_id'], base)
        print(f'{time.strftime("%T")} {args.suite}: {sum(map(len, chunks[:k + 1]))}/{len(insts)} done, '
              f'{len(c) - len(ok)} image errors in last chunk', flush=True)
    rows = [{'model': nm, 'suite': args.suite, 'instance_id': inst['instance_id'], 'image_error': errors.get(inst['instance_id'], ''),
             'result': 'not_graded' if args.no_grade else result(args.out, nm, args.suite, inst['instance_id']),
             'exit': exit_status(args.out, nm, args.suite, inst['instance_id'])}
            for nm in models for inst, _ in insts]
    with open(args.out / f'results_{args.suite}.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    for nm in models:
        d = [r for r in rows if r['model'] == nm]
        print(nm, args.suite, f"resolved {sum(r['result'] == 'resolved' for r in d)}/{len(d)}",
              f"empty {sum(r['result'] == 'empty_patch' for r in d)}", f"image errors {sum(bool(r['image_error']) for r in d)}", flush=True)


if __name__ == '__main__':
    main()
