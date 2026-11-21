"""Teacher log-probs for on-policy distillation in RL (2026-11-12): score each RL update's examples on another node.

The teacher (Qwen3.6-27B, same tokenizer as Qwen3.5-4B) is served by vLLM, one replica per GPU, and gets each example's
exact token ids as a prompt with prompt_logprobs, so it scores the student's own tokens with no re-templating. Prefix
caching is off, since it can change prompt log-probs. For every RL update whose examples are ready and not yet trained
(no learner.json), the teacher's log-prob of each trained token is written to <update>/examples/teacher_scores.txt
(one JSON line per example: shard, line, teacher_lp aligned with train_positions), then TEACHER_READY. The RL loop
waits a bounded time for it (config "opd") and the trainer adds coef * (teacher - student) per token.

Needs GPUs but no Docker disk, so it runs on a node that can't host sandboxes.
  python training/teacher_score.py --root /home/cs769_dhruv/runs/rl-v5 --teacher /home/cs769_dhruv/models/Qwen3.6-27B
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VLLM = '/fsx/dhruv.savot/envs/vllm/bin/vllm'


def start_servers(teacher, gpus, port0, max_len, logs):
    procs = []
    logs.mkdir(parents=True, exist_ok=True)
    for i, g in enumerate(gpus):
        # vLLM's compiler runs ninja from its own environment's bin.
        env = {**os.environ, 'PATH': f"{Path(VLLM).parent}:{os.environ.get('PATH', '')}", 'CUDA_VISIBLE_DEVICES': str(g),
               'VLLM_CACHE_ROOT': f'/opt/dlami/nvme/cs769-{os.getuid()}/vllm-cache/teacher-gpu{g}' if os.path.isdir('/opt/dlami/nvme') else f'/tmp/cs769-vllm-cache-{os.getuid()}/teacher-gpu{g}'}
        log = open(logs / f'teacher-gpu{g}.log', 'a')
        procs.append(subprocess.Popen([VLLM, 'serve', teacher, '--port', str(port0 + i), '--served-model-name', 'teacher',
                                       '--max-model-len', str(max_len), '--language-model-only', '--no-enable-prefix-caching',
                                       '--gpu-memory-utilization', '0.9', '--max-num-seqs', '4'],
                                      env=env, stdout=log, stderr=log, start_new_session=True))
    for i in range(len(gpus)):
        while True:
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port0 + i}/health', timeout=5)
                break
            except Exception:
                if any(p.poll() is not None for p in procs):
                    stop(procs)
                    raise SystemExit('a teacher replica exited during startup; see logs')
                time.sleep(10)
    return procs


def stop(procs):
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for p in procs:
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)


def score(port, example):
    """The teacher's log-prob of each trained token of one example, or None if the request fails."""
    body = json.dumps({'model': 'teacher', 'prompt': example['input_ids'], 'max_tokens': 1, 'temperature': 0.0,
                       'prompt_logprobs': 0}).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/completions', data=body, headers={'Content-Type': 'application/json'})
    try:
        out = json.loads(urllib.request.urlopen(req, timeout=3600).read())
    except Exception as error:
        print(f'teacher request failed: {error!r}', flush=True)
        return None
    plp = out['choices'][0].get('prompt_logprobs')
    if not plp or len(plp) != len(example['input_ids']):
        return None
    lp = []
    for pos in example['train_positions']:
        entry = plp[pos] or {}
        tok = entry.get(str(example['input_ids'][pos]))
        if tok is None:
            return None
        lp.append(float(tok['logprob']))
    return lp


def pending_updates(root):
    """Updates whose examples are ready, not yet scored and not yet trained, newest first."""
    out = []
    for d in root.glob('update_*'):
        ex = d / 'examples'
        if (ex / 'READY').exists() and not (ex / 'TEACHER_READY').exists() and not (d / 'learner.json').exists() \
                and (ex / 'shard-00000.jsonl').exists():
            out.append(d)
    return sorted(out, key=lambda d: -int(d.name.split('_')[1]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--teacher', required=True)
    p.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    p.add_argument('--port', type=int, default=18300)
    p.add_argument('--max-len', type=int, default=65536)
    p.add_argument('--once', default='', help='score this update directory once and exit (for testing)')
    a = p.parse_args()
    root = Path(a.root)
    gpus = [int(g) for g in a.gpus.split(',')]
    procs = start_servers(a.teacher, gpus, a.port, a.max_len, root / 'teacher_logs')
    signal.signal(signal.SIGTERM, lambda *_: (stop(procs), sys.exit(0)))
    print(f'{time.strftime("%T")} teacher serving on {len(gpus)} GPUs', flush=True)
    try:
        while not (root / 'STOP').exists():
            todo = [Path(a.once)] if a.once else pending_updates(root)
            if not todo:
                time.sleep(15)
                continue
            update = todo[0]
            shard = update / 'examples' / 'shard-00000.jsonl'
            rows = [json.loads(l) for l in open(shard)]
            t0 = time.time()
            with ThreadPoolExecutor(4 * len(gpus)) as pool:
                results = list(pool.map(lambda nr: score(a.port + nr[0] % len(gpus), nr[1]), enumerate(rows)))
            tmp = update / 'examples' / 'teacher_scores.txt.tmp'
            with open(tmp, 'w') as f:
                for n, lp in enumerate(results):
                    if lp is not None:
                        f.write(json.dumps({'shard': shard.name, 'line': n, 'teacher_lp': lp}) + '\n')
            os.replace(tmp, update / 'examples' / 'teacher_scores.txt')
            (update / 'examples' / 'TEACHER_READY').write_text(json.dumps(
                {'scored': sum(r is not None for r in results), 'examples': len(rows), 'seconds': round(time.time() - t0)}))
            print(f'{time.strftime("%T")} {update.name}: scored {sum(r is not None for r in results)}/{len(rows)} in {time.time() - t0:.0f} s', flush=True)
            if a.once:
                break
    finally:
        stop(procs)


if __name__ == '__main__':
    main()
