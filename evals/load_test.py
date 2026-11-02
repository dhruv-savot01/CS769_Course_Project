"""Measure vLLM throughput under agent-like load, to choose serving settings for a run.

Replays growing conversations from SWE-Gym smoke runs (never test suites) as concurrent "agents":
each sends its conversation up to a turn, waits a simulated tool delay, then moves to the next turn.
Sampling and the context limit are the run's own, so settings tested here only change speed.

  python evals/load_test.py --config configs/baseline.json --trajectories RUN_DIR --out results/load_test.json --logs DIR
"""
import argparse
import asyncio
import glob
import json
import os
import random
import re
import subprocess
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# (replicas per GPU, extra vLLM flags). Everything else stays as configured. One GPU is enough,
# because replicas don't share work, so the result multiplies across GPUs.
SETTINGS = {
    'default': (1, []),
    'batched-16k': (1, ['--max-num-batched-tokens', '16384']),
    'batched-32k': (1, ['--max-num-batched-tokens', '32768']),
    'batched-64k': (1, ['--max-num-batched-tokens', '65536']),
    'two-replicas': (2, []),
}
CONCURRENCY = [8, 16, 32, 64]
SECONDS_PER_POINT = 240


def load_conversations(run_dir):
    conversations = []
    for path in glob.glob(f'{run_dir}/tasks/swe_gym/*/evalscope/predictions/*/*.jsonl'):
        for line in open(path):
            messages = json.loads(line)['messages']
            turns = [i for i, m in enumerate(messages) if m.get('role') == 'assistant']
            tools = json.loads(line).get('tools')
            conversations.append({'messages': messages, 'turns': turns, 'tools': tools})
    if not conversations:
        raise SystemExit(f'no conversations found under {run_dir}')
    return conversations


def clean(message):
    return {k: v for k, v in message.items() if k in ('role', 'content', 'tool_calls', 'tool_call_id', 'name') and v is not None}


async def post(url, body):
    loop = asyncio.get_running_loop()
    def call():
        request = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=1800) as response:
            return json.load(response)
    return await loop.run_in_executor(None, call)


async def agent(seed, conversations, ports, config, stop_at, stats):
    rng = random.Random(seed)
    port = ports[seed % len(ports)]
    conversation = rng.choice(conversations)
    salt = f'load test agent {seed}\n'  # Each agent has its own prefix, as distinct tasks do.
    while time.time() < stop_at:
        for turn in conversation['turns']:
            if time.time() >= stop_at:
                return
            messages = [clean(m) for m in conversation['messages'][:turn]]
            if messages and isinstance(messages[0].get('content'), str):
                messages[0] = {**messages[0], 'content': salt + messages[0]['content']}
            body = {'model': config['model']['name'], 'messages': messages, 'max_tokens': 512, 'ignore_eos': True,
                    **config['sampling']}
            started = time.time()
            try:
                reply = await post(f'http://127.0.0.1:{port}/v1/chat/completions', body)
            except Exception as error:
                stats['errors'].append(repr(error)[:200])
                await asyncio.sleep(5)
                continue
            usage = reply['usage']
            if time.time() < stop_at:
                stats['completion_tokens'] += usage['completion_tokens']
                stats['prompt_tokens'] += usage['prompt_tokens']
                stats['requests'] += 1
                stats['latency'].append(time.time() - started)
            await asyncio.sleep(rng.uniform(1, 8))  # Time spent running the tool.


def metric(port, name):
    text = urllib.request.urlopen(f'http://127.0.0.1:{port}/metrics', timeout=10).read().decode()
    return sum(float(v) for v in re.findall(rf'^vllm:{name}\{{.*\}} (\S+)$', text, re.M))


async def measure(conversations, ports, config, concurrency):
    stats = {'completion_tokens': 0, 'prompt_tokens': 0, 'requests': 0, 'latency': [], 'errors': []}
    stop_at = time.time() + SECONDS_PER_POINT
    tasks = [asyncio.create_task(agent(i, conversations, ports, config, stop_at, stats)) for i in range(concurrency)]
    peak_kv, peak_waiting, gpu = 0.0, 0.0, []
    while time.time() < stop_at:
        await asyncio.sleep(10)
        peak_kv = max(peak_kv, max(metric(p, 'kv_cache_usage_perc') for p in ports))
        peak_waiting = max(peak_waiting, sum(metric(p, 'num_requests_waiting') for p in ports))
        smi = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True).stdout.strip()
        gpu.append(float(smi or 0))
    await asyncio.gather(*tasks)
    latency = sorted(stats['latency']) or [0]
    return {'concurrency': concurrency, 'requests_per_min': round(stats['requests'] * 60 / SECONDS_PER_POINT, 1),
            'completion_tokens_per_s': round(stats['completion_tokens'] / SECONDS_PER_POINT, 1),
            'prompt_tokens_per_s': round(stats['prompt_tokens'] / SECONDS_PER_POINT, 1),
            'latency_p50_s': round(latency[len(latency) // 2], 1), 'latency_p95_s': round(latency[int(len(latency) * 0.95)], 1),
            'peak_kv': round(peak_kv, 3), 'peak_waiting': peak_waiting, 'mean_gpu_util': round(sum(gpu) / max(1, len(gpu)), 1),
            'errors': len(stats['errors']), 'first_error': stats['errors'][0] if stats['errors'] else None}


def start(config, replicas, extra, logs, name):
    serving = config['serving']
    env = {**os.environ, 'VLLM_USE_FLASHINFER_SAMPLER': '0', 'CUDA_VISIBLE_DEVICES': '0',
           'PATH': f"{Path(serving['vllm']).parent}:{os.environ['PATH']}"}
    processes, ports = [], []
    for replica in range(replicas):
        port = serving['backend_port_base'] + replica
        log = open(logs / f'{name}-{replica}.log', 'w')
        processes.append(subprocess.Popen(
            [serving['vllm'], 'serve', config['model']['path'], '--served-model-name', config['model']['name'],
             '--host', '127.0.0.1', '--port', str(port), '--gpu-memory-utilization', str(round(0.9 / replicas, 3)),
             *serving['args'], *extra], env=env, stdout=log, stderr=log))
        ports.append(port)
        while True:  # vLLM checks free GPU memory at startup, so replicas start one at a time.
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5)
                break
            except Exception:
                if processes[-1].poll() is not None:
                    raise RuntimeError(f'{name}: replica failed to start')
                time.sleep(10)
    return processes, ports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--trajectories', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--logs', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    conversations = load_conversations(args.trajectories)
    logs = Path(args.logs)
    logs.mkdir(parents=True, exist_ok=True)
    results = []
    for name, (replicas, extra) in SETTINGS.items():
        try:
            processes, ports = start(config, replicas, extra, logs, name)
        except RuntimeError as error:
            results.append({'setting': name, 'error': str(error)})
            continue
        for concurrency in CONCURRENCY:
            point = asyncio.run(measure(conversations, ports, config, concurrency))
            results.append({'setting': name, 'replicas_per_gpu': replicas, 'flags': extra, **point})
            print(json.dumps(results[-1]), flush=True)
            Path(args.out).write_text(json.dumps(results, indent=1))
        for process in processes:
            process.terminate()
        for process in processes:
            process.wait()
        time.sleep(15)  # Let the GPU memory free up.


if __name__ == '__main__':
    main()
