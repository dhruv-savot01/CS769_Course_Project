"""Serve the model and run every (suite, task, harness) job on one node, as fast as the node allows.

Each job is its own process from a shared queue, so a finished slot refills immediately and a slow
task never holds up others. Task images are pulled ahead of the queue, shared by both harnesses, and
removed once both have graded the task. Rerunning with the same --run-dir resumes.

Several nodes can share a --run-dir, joining at any time: each claims a task just before pulling its image
and runs both harnesses on it. Each node's own files go in <run-dir>/nodes/<host>.

  python evals/baseline.py --config configs/baseline.json --run-dir DIR --suites verified,multilingual
  python evals/baseline.py --config configs/baseline.json --run-dir DIR --suites swe_gym --ids a,b,c
"""
import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HARNESSES = ('evalscope', 'openhands')
EVAL_PYTHON = '/fsx/dhruv.savot/envs/cs769-eval/bin/python'
CONTAINER_LABEL = 'cs769.runner=1'  # Set by evals/run_evalscope_task.py.


def sh(*cmd, timeout=None):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def docker_free_gb():
    root = sh('docker', 'info', '-f', '{{.DockerRootDir}}', timeout=60).stdout.strip()
    return shutil.disk_usage(root).free / 1e9


def busy_gpus(gpus, limit_mib=2000):
    """GPUs already holding memory. Slurm can call a node idle while other people's processes fill its GPUs."""
    used = sh('nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits', timeout=60).stdout.splitlines()
    return {int(i): int(m) for i, m in (line.split(', ') for line in used) if int(i) in gpus and int(m) > limit_mib}


def vllm_cache_base():
    """Where vLLM keeps its compile and autotune caches: the node's local NVMe volume when it has one. On /tmp they filled
    a node's 97 GB root disk (2026-11-13: RL v7 couldn't start vLLM for update 6, 'No space left on device')."""
    nvme = '/opt/dlami/nvme'
    if os.path.isdir(nvme) and os.access(nvme, os.W_OK):
        return f'{nvme}/cs769-{os.getuid()}/vllm-cache'
    return f'/tmp/cs769-vllm-cache-{os.getuid()}'


def base_image(suite, instance_id):
    if suite == 'swe_smith':
        return f'cs769-smith/{instance_id.lower()}:v1'  # Built by evals/smith_prepare.sh.
    if suite == 'swe_image':
        return f'cs769-task/{instance_id.lower()}:v1'  # Built by evals/prepare_image.sh.
    if suite == 'swe_gym':
        return f"xingyaoww/sweb.eval.x86_64.{instance_id.replace('__', '_s_').lower()}:latest"
    return f"swebench/sweb.eval.x86_64.{instance_id.replace('__', '_1776_').lower()}:latest"


def hub_pulls_remaining():
    url = 'https://auth.docker.io/token?service=registry.docker.io&scope=repository:ratelimitpreview/test:pull'
    try:
        config = json.loads((Path.home() / '.docker/config.json').read_text()) if (Path.home() / '.docker/config.json').exists() else {}
        auth = config.get('auths', {}).get('https://index.docker.io/v1/', {}).get('auth')
        # The quota belongs to the Docker Hub account when logged in, and to the IP otherwise.
        headers = {'Authorization': f'Basic {auth}'} if auth else {}
        token = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20))['token']
        request = urllib.request.Request('https://registry-1.docker.io/v2/ratelimitpreview/test/manifests/latest',
                                         method='HEAD', headers={'Authorization': f'Bearer {token}'})
        header = urllib.request.urlopen(request, timeout=20).headers.get('ratelimit-remaining', '100')
        return int(header.split(';')[0])
    except Exception:
        return 100


def task_digest(rows):
    """Fingerprint of which tasks a harness sees, so both can be checked against the same data."""
    # SWE-smith tasks have no base commit; their image name pins the repo state instead.
    pairs = sorted(f"{r['instance_id']}:{r.get('base_commit') or r.get('image_name')}" for r in rows)
    return {'tasks': len(pairs), 'digest': hashlib.sha256('\n'.join(pairs).encode()).hexdigest()}


# Runs inside OpenHands' environment, because its older `datasets` can't read a cache made by a newer one.
OPENHANDS_FETCH = '''
import hashlib, json, sys
from datasets import load_dataset
rows = load_dataset(sys.argv[1], split=sys.argv[2])
pairs = sorted(f"{i}:{c}" for i, c in zip(rows['instance_id'], rows['base_commit']))
print('DATASET', json.dumps({'tasks': len(pairs), 'digest': hashlib.sha256('\\n'.join(pairs).encode()).hexdigest(),
                             'file': rows.cache_files[0]['filename']}))
'''


def ensure_sdist(config, run_dir):
    """Build OpenHands' source package once from its pinned commit, away from its shared folder. See evals/shims/uv."""
    folder = run_dir / 'sdist'
    existing = list(folder.glob('*.tar.gz'))
    if existing:
        return existing[0]
    source = Path(config['openhands']['repo']) / 'vendor/software-agent-sdk'
    with tempfile.TemporaryDirectory() as temporary:
        tree, out = Path(temporary, 'source'), Path(temporary, 'out')
        tree.mkdir()
        archive = subprocess.run(['git', '-C', str(source), 'archive', config['openhands']['sdk_commit']], capture_output=True, check=True)
        subprocess.run(['tar', '-x', '-C', str(tree)], input=archive.stdout, check=True)
        subprocess.run(['uv', 'build', '--sdist', '--out-dir', str(out)], cwd=tree, capture_output=True, check=True)
        built = next(out.glob('*.tar.gz'))
        folder.mkdir(exist_ok=True)
        shutil.copy(built, folder / '.partial')
        (folder / '.partial').replace(folder / built.name)
    return folder / built.name


def fetch_json(command, env, what):
    """Run a dataset fetch, retrying Hugging Face rate limits, and return its DATASET line."""
    for attempt in range(4):
        done = subprocess.run(command, capture_output=True, text=True, env=env, cwd='/')
        lines = [line for line in done.stdout.splitlines() if line.startswith('DATASET ')]
        if done.returncode == 0 and lines:
            return json.loads(lines[-1].split(' ', 1)[1])
        time.sleep(60 * (attempt + 1))
    raise RuntimeError(f'could not fetch {what}:\n{done.stderr[-2000:]}')


def prefetch(config, run_dir, suites):
    """Fill each harness's dataset cache while online, since jobs run offline, and check they see the same tasks."""
    from datasets import load_dataset
    sources = {}
    for suite in suites:
        spec = config['suites'][suite]
        rows = load_dataset(spec['dataset'], split=spec['split'])
        seen = {'runner': {**task_digest(rows), 'file': rows.cache_files[0]['filename']}}
        if 'openhands' in HARNESSES:
            openhands = config['openhands']
            seen['openhands'] = fetch_json(
                [f"{openhands['repo']}/.venv/bin/python", '-c', OPENHANDS_FETCH, spec['dataset'], spec['split']],
                {**os.environ, 'HF_DATASETS_CACHE': openhands['datasets_cache'], 'OPENHANDS_SUPPRESS_BANNER': '1'}, f'{suite} for OpenHands')
        seen['evalscope'] = fetch_json(
            [EVAL_PYTHON, str(REPO / 'evals/run_evalscope_task.py'), '--prefetch', '--config', str(run_dir / 'config.json'),
             '--suite', suite, '--instance', '', '--out', '', '--api-url', ''], dict(os.environ), f'{suite} for EvalScope')
        digests = {v['digest'] for v in seen.values()}
        if len(digests) != 1:
            raise RuntimeError(f'{suite}: harnesses see different tasks: {seen}')
        sources[suite] = seen
    (run_dir / 'dataset_sources.json').write_text(json.dumps(sources, indent=1))


def as_list(value):
    return value if isinstance(value, list) else ast.literal_eval(value) if value else []


class Server:
    """vLLM replicas behind one proxy."""

    def __init__(self, config, run_dir):
        self.config, self.serving = config, config['serving']
        self.logs = run_dir / 'logs'
        self.processes = []
        self.ports = []

    def start(self):
        env = {**os.environ, 'VLLM_USE_FLASHINFER_SAMPLER': '0',
               'PATH': f"{Path(self.serving['vllm']).parent}:{os.environ['PATH']}"}
        share = 0.9 / self.serving['replicas_per_gpu']
        port = self.serving['backend_port_base']
        for gpu in self.serving['gpus']:
            for replica in range(self.serving['replicas_per_gpu']):
                log = open(self.logs / f'vllm-gpu{gpu}-{replica}.log', 'a')
                self.processes.append(subprocess.Popen(
                    [self.serving['vllm'], 'serve', self.config['model']['path'],
                     '--served-model-name', self.config['model']['name'], '--host', '127.0.0.1', '--port', str(port),
                     '--gpu-memory-utilization', str(share), *self.serving['args']],
                    # One compile cache per replica: replicas compiling into one shared cache at once have failed
                    # with inductor errors (RL v2 update 12). start_new_session lets stop() reach vLLM's engine processes.
                    env={**env, 'CUDA_VISIBLE_DEVICES': str(gpu), 'VLLM_CACHE_ROOT': f'{vllm_cache_base()}/gpu{gpu}-{replica}',
                         # On a fresh node vLLM JIT-compiles FlashInfer's linear-attention kernel, which runs ninja from its own env.
                         'PATH': f"{Path(self.serving['vllm']).parent}:{env.get('PATH', os.environ.get('PATH', ''))}"},
                    stdout=log, stderr=log, start_new_session=True))
                self.ports.append(port)
                port += 1
                if replica + 1 < self.serving['replicas_per_gpu']:
                    self._wait_for(self.ports[-1:])  # vLLM checks free GPU memory at startup, so stagger per GPU
        log = open(self.logs / 'proxy.log', 'a')
        self.processes.append(subprocess.Popen(
            [self.serving['python'], str(REPO / 'evals/lb_proxy.py'), str(self.serving['proxy_port']), *map(str, self.ports)],
            stdout=log, stderr=log, start_new_session=True))
        self._wait_for(self.ports)

    def _wait_for(self, ports):
        for port in ports:
            while True:
                try:
                    urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5)
                    break
                except Exception:
                    if any(p.poll() is not None for p in self.processes):
                        raise RuntimeError('a vLLM replica exited during startup; see logs/')
                    time.sleep(10)

    def stats(self):
        waiting = running = 0
        kv = []
        for port in self.ports:
            try:
                text = urllib.request.urlopen(f'http://127.0.0.1:{port}/metrics', timeout=10).read().decode()
            except Exception:
                continue
            value = lambda name: sum(float(v) for v in re.findall(rf'^vllm:{name}\{{.*\}} (\S+)$', text, re.M))
            waiting += value('num_requests_waiting')
            running += value('num_requests_running')
            kv.append(value('kv_cache_usage_perc'))
        return {'waiting': waiting, 'running': running, 'kv': max(kv) if kv else 0.0}

    def healthy(self):
        return all(p.poll() is None for p in self.processes)

    def stop(self):
        # Terminating vLLM's API process alone can leave its engine process holding the GPU, so signal the whole group.
        for process in self.processes:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                process.terminate()
        deadline = time.time() + 120
        for process in self.processes:
            try:
                process.wait(timeout=max(1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


class RemoteServer:
    """A node's view of another node's model server, for a node that only runs sandboxes."""

    def __init__(self, url):
        self.url = url
        self.checked_at, self.ok, self.failures = 0, True, 0

    def stats(self):
        # Slots here are limited by this node's disk, and the serving node watches its own queue.
        return {'waiting': 0, 'running': 1, 'kv': 0.0}

    def healthy(self):
        if time.time() - self.checked_at > 15:
            self.checked_at = time.time()
            try:
                urllib.request.urlopen(f'{self.url}/models', timeout=10)
                self.failures = 0
            except Exception:
                self.failures += 1
            self.ok = self.failures < 2
        return self.ok

    def stop(self):
        pass


class Runner:

    def __init__(self, config, run_dir, node_dir, suites, ids, proxy_url, retry_crashed=False):
        self.config, self.sched, self.run_dir = config, config['scheduler'], node_dir
        self.shared_dir = run_dir
        self.real_uv = shutil.which('uv')
        self.retry_crashed = retry_crashed
        self.owner = f"{os.uname().nodename} {os.environ.get('SLURM_JOB_ID', 'none')}"
        self.proxy_url = proxy_url
        self.lock = threading.Lock()
        self.tasks = {}
        self.slots = self.sched['slots_start']
        self.running = 0
        self.stopping = None
        self.pulling, self.ready = set(), set()
        self.children = set()
        self.outcomes = []  # Crash flag of each job, in the order jobs finish.
        # RL starts a new run directory each update but keeps its images, so it records them in one fixed place.
        record_dir = self.sched.get('scrub_record_dir')
        self.pulled_file = Path(record_dir) / f'pulled_{os.uname().nodename}.txt' if record_dir else node_dir / 'pulled_images.txt'
        self.pulled = set(self.pulled_file.read_text().split()) if self.pulled_file.exists() else set()
        self.scrubbed_file = Path(record_dir or node_dir) / f'scrubbed_{os.uname().nodename}.txt'
        self.scrubbed = set(self.scrubbed_file.read_text().split()) if self.scrubbed_file.exists() else set()
        self.scrub_originals = {}
        self.bases_pulled = set()
        self.grade_gate = threading.Semaphore(self.sched['grade_workers'])
        self.started_at = time.time()
        foreign_file = node_dir / 'build_cache_foreign.txt'
        if not foreign_file.exists():
            foreign_file.write_text('\n'.join(row['ID'] for row in self.build_cache()))
        self.foreign_cache = set(foreign_file.read_text().split())
        self.images_here = set(sh('docker', 'images', '--format', '{{.Repository}}:{{.Tag}}', timeout=120).stdout.split())
        self.load_tasks(suites, ids)

    def load_tasks(self, suites, ids):
        from datasets import load_dataset
        live_jobs = set(sh('squeue', '-h', '-o', '%i', timeout=120).stdout.split())
        for suite in suites:
            spec = self.config['suites'][suite]
            rows = load_dataset(spec['dataset'], split=spec['split'])
            rows = [r for r in rows if not ids or r['instance_id'] in ids]
            if 'size' in spec and not ids and len(rows) != spec['size']:
                raise ValueError(f"{suite}: expected {spec['size']} tasks, found {len(rows)}")
            for row in rows:
                key = (suite, row['instance_id'])
                folder = self.shared_dir / 'tasks' / suite / row['instance_id']
                folder.mkdir(parents=True, exist_ok=True)
                row = {**row, 'FAIL_TO_PASS': as_list(row['FAIL_TO_PASS']), 'PASS_TO_PASS': as_list(row['PASS_TO_PASS'])}
                # Another node may be reading this file, so replace it in one step.
                temporary = folder / f'.instance.{os.getpid()}'
                temporary.write_text(json.dumps(row, default=str))
                temporary.replace(folder / 'instance.json')
                if self.retry_crashed:
                    self.set_aside_crashes(folder)
                jobs = {h: 'done' if (folder / h / 'result.json').exists() else 'todo' for h in HARNESSES}
                claim = folder / 'claim'
                owner = claim.read_text().split() if claim.exists() else None
                if owner and owner[0] != os.uname().nodename:
                    if any(s == 'todo' for s in jobs.values()) and owner[1] not in live_jobs:
                        claim.unlink(missing_ok=True)  # Its node's job has ended, so the task is free again.
                    else:
                        continue
                self.tasks[key] = {
                    'folder': folder, 'image': base_image(suite, row['instance_id']),
                    'smith': (row['repo'], row['image_name']) if suite == 'swe_smith' else None,
                    'prepare': [str(REPO / 'evals/prepare_image.sh'), base_image(suite, row['instance_id']), row['image_name'],
                                row['workdir'], row['base_commit'], *([row['hide_paths']] if row.get('hide_paths') else [])] if suite == 'swe_image' else None,
                    'jobs': jobs,
                    'tries': {h: 0 for h in HARNESSES},
                    'cleaned': False, 'pull_rounds': 0,
                    'foreign_containers': set(), 'foreign_agent_images': set(),
                }

    def set_aside_crashes(self, folder):
        """Give crashed jobs another run, and keep their records. Only crashes: a real result is never rerun."""
        for harness in HARNESSES:
            path = folder / harness / 'result.json'
            try:
                result = json.loads(path.read_text())
                if result.get('crashed') or result.get('status') != 'graded':
                    keep = self.shared_dir / 'crashed' / folder.parent.name / folder.name / harness
                    keep.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(folder / harness), str(keep.with_name(f'{harness}.{int(time.time())}')))
            except (FileNotFoundError, json.JSONDecodeError):
                pass

    def claim(self, key):
        """Take a task for this node. False means another node already has it."""
        path = self.tasks[key]['folder'] / 'claim'
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return path.read_text().split()[:1] == [os.uname().nodename]
        with os.fdopen(descriptor, 'w') as f:
            f.write(self.owner + '\n')
        return True

    def job_env(self, harness):
        env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1'}
        if harness == 'openhands':
            env['EXTENSIONS_REF'] = self.config['openhands']['extensions_ref']
            env['HF_DATASETS_CACHE'] = self.config['openhands']['datasets_cache']
            # OpenHands' local build path creates this tag but expects one with a Dockerfile hash added,
            # so it fails on every SWE-bench task. This documented setting only changes the tag's name.
            env['IMAGE_TAG_PREFIX'] = self.config['openhands']['sdk_commit'][:7]
            env['BUILDX_BUILDER'] = 'default'  # Build here, never on a Docker Build Cloud builder.
            env['CS769_SDIST'] = str(ensure_sdist(self.config, self.shared_dir))
            env['CS769_REAL_UV'] = self.real_uv
            env['PATH'] = f"{REPO / 'evals/shims'}:{env['PATH']}"
        return env

    def run_job(self, key, harness):
        suite, instance_id = key
        task = self.tasks[key]
        out = task['folder'] / harness
        if out.exists():
            shutil.rmtree(out)  # A retry starts clean, and resume only skips jobs with a result.
        out.mkdir(parents=True)
        started = time.time()
        log = open(out / 'job.log', 'w')
        try:
            if harness.startswith('evalscope'):
                command = [EVAL_PYTHON, str(REPO / 'evals/run_evalscope_task.py'), '--config', str(self.run_dir / 'config.json'),
                           '--suite', suite, '--instance', instance_id, '--out', str(out), '--api-url', self.proxy_url]
                self.run_process(command, log, harness)
            else:
                self.run_openhands(key, out, log)
                if not self.stopping:
                    with self.grade_gate:
                        self.release_slot()
                        try:
                            self.run_process([EVAL_PYTHON, str(REPO / 'evals/grade_patch.py'), '--suite', suite,
                                              '--instance-file', str(task['folder'] / 'instance.json'), '--out', str(out)], log, 'grade')
                        finally:
                            self.take_slot()
        except Exception as error:
            log.write(f'\njob failed: {error!r}\n')
        log.close()
        self.finish_job(key, harness, out, time.time() - started)

    def run_process(self, command, log, harness, cwd=None, extra_env=None):
        with self.lock:
            if self.stopping:
                return
            process = subprocess.Popen(command, stdout=log, stderr=log, env={**self.job_env(harness), **(extra_env or {})},
                                       cwd=cwd, start_new_session=True)
            self.children.add(process)
        try:
            process.wait(timeout=self.sched['job_timeout_s'])
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
        finally:
            with self.lock:
                self.children.discard(process)

    def container_proxy_url(self):
        """OpenHands calls the model from inside its container, which can reach the Docker gateway but not the node's IP."""
        if self.config.get('remote_model_url'):
            return self.config['remote_model_url']
        gateway = sh('docker', 'network', 'inspect', 'bridge', '-f', '{{(index .IPAM.Config 0).Gateway}}', timeout=60).stdout.strip()
        return f"http://{gateway}:{self.config['serving']['proxy_port']}/v1"

    def run_openhands(self, key, out, log):
        suite, instance_id = key
        spec, oh = self.config['suites'][suite], self.config['openhands']
        (out / 'select.txt').write_text(instance_id + '\n')
        (out / 'llm.json').write_text(json.dumps({
            'model': f"openai/{self.config['model']['name']}", 'base_url': self.container_proxy_url(), 'api_key': 'EMPTY',
            'timeout': self.config['request_timeout_s'], **{k: v for k, v in self.config['sampling'].items() if k != 'presence_penalty'},
        }))
        env_note = {}
        if suite == 'swe_gym':
            env_note['OPENHANDS_SWEBENCH_IMAGE_TEMPLATE'] = 'docker.io/xingyaoww/sweb.eval.x86_64.{repo}_s_{name}:latest'
        command = [f"{oh['repo']}/.venv/bin/{spec['openhands']}", str(out / 'llm.json'), '--dataset', spec['dataset'], '--split', spec['split'],
                   '--select', str(out / 'select.txt'), '--workspace', 'docker', '--max-iterations', str(self.config['max_steps']),
                   '--num-workers', '1', '--n-critic-runs', str(oh['n_critic_runs']), '--max-retries', str(oh['max_retries']),
                   '--output-dir', str(out / 'run')]
        self.run_process(command, log, 'openhands', cwd=oh['repo'], extra_env=env_note)

    def record(self, key, harness, result, crashed, seconds):
        """Store a job's final result. A crash stays in the denominator as a failure. Call with the lock held."""
        task = self.tasks[key]
        result.update(harness=harness, suite=key[0], instance_id=key[1], tries=task['tries'][harness],
                      seconds=round(seconds), crashed=crashed)
        path = task['folder'] / harness / 'result.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result))
        task['jobs'][harness] = 'done'
        self.outcomes.append(crashed)
        self.check_early_stop()

    def finish_job(self, key, harness, out, seconds):
        task = self.tasks[key]
        result_path = out / 'result.json'
        result = json.loads(result_path.read_text()) if result_path.exists() else None
        crashed = result is None or result['status'] != 'graded'
        with self.lock:
            self.running -= 1
            if crashed and self.stopping:
                # We killed this job ourselves, so it isn't a task failure. A resume reruns it.
                result_path.unlink(missing_ok=True)
                task['jobs'][harness] = 'todo'
                return
            task['tries'][harness] += 1
            if crashed and task['tries'][harness] < self.sched['max_infra_tries']:
                task['jobs'][harness] = 'todo'
            else:
                if crashed:
                    result = {'status': 'crashed', 'resolved': False, 'patch': '', 'steps': None, 'malformed_turns': None}
                self.record(key, harness, result, crashed, seconds)

    def release_slot(self):
        with self.lock:
            self.running -= 1

    def take_slot(self):
        with self.lock:
            self.running += 1

    def check_early_stop(self):
        """Stop once if too many of the first jobs to finish crashed. Call with the lock held."""
        after = self.sched['early_stop_after']
        if len(self.outcomes) == after and sum(self.outcomes) / after > self.sched['early_stop_infra_fraction']:
            self.stopping = f'{sum(self.outcomes)}/{after} of the first jobs crashed'

    def containers_of(self, image):
        # Only containers carrying our label. Other people can run the same images on this daemon.
        return set(sh('docker', 'ps', '-aq', '--filter', f'ancestor={image}', '--filter', f'label={CONTAINER_LABEL}', timeout=120).stdout.split())

    def task_containers(self, task):
        # BuildKit images don't record their parent, so the agent images' containers need looking up separately.
        return set().union(*(self.containers_of(image) for image in [task['image'], *self.agent_images_of(task)]))

    def agent_images_of(self, task):
        name = task['image'].split('/')[-1].split(':')[0]
        listed = [line.split(' ', 1) for line in sh('docker', 'images', '--format', '{{.ID}} {{.Repository}}:{{.Tag}}', timeout=120).stdout.splitlines()]
        agent = [(image_id, tag) for image_id, tag in listed if tag.startswith('ghcr.io/openhands/eval-agent-server:')]
        # The dashes matter: moto-604 must not match moto-6041. One image has several tags, not all containing
        # the full name, so find it by this tag and then take every tag it has.
        ids = {image_id for image_id, tag in agent if f'-{name}-' in tag}
        return {tag for image_id, tag in agent if image_id in ids}

    def pull_image(self, key):
        task = self.tasks[key]
        image = task['image']
        present = sh('docker', 'image', 'inspect', image, timeout=120).returncode == 0
        ours = image in self.pulled
        base = (task.get('smith') or (None, None))[1] or (task['prepare'][2] if task.get('prepare') else None)
        base_was_here = bool(base) and sh('docker', 'image', 'inspect', base, timeout=120).returncode == 0
        if not present and task.get('prepare'):
            # Built here from the task's published image, which grading uses as it is. Kept until the run ends.
            while hub_pulls_remaining() <= 10:
                time.sleep(60)
            for attempt in range(3):
                built = sh('bash', *task['prepare'], timeout=3600)
                if built.returncode == 0:
                    present = ours = True
                    break
                with open(self.run_dir / 'prepare.log', 'a') as f:
                    f.write(f"{key[1]}\t{built.stderr.strip()[-500:]}\n")
                time.sleep(30)
        elif not present and task.get('smith'):
            # Built here from SWE-smith's repo image, which is shared by a repo's tasks and kept until the run ends.
            mirror, repo_image = task['smith']
            while hub_pulls_remaining() <= 10:
                time.sleep(60)
            for attempt in range(3):
                built = sh('bash', str(REPO / 'evals/smith_prepare.sh'), key[1], mirror, repo_image, timeout=3600)
                if built.returncode == 0:
                    present = ours = True
                    break
                with open(self.run_dir / 'smith_prepare.log', 'a') as f:
                    f.write(f"{key[1]}\t{built.stderr.strip()[-500:]}\n")
                time.sleep(30)
        elif not present:
            while hub_pulls_remaining() <= 10:
                time.sleep(60)
            for attempt in range(5):
                if sh('docker', 'pull', '-q', image).returncode == 0:
                    present = ours = True
                    break
                time.sleep(60)
        if present and ours:
            self.remove_containers(task)  # Left by an interrupted run of ours.
            if self.sched.get('scrub_git_future') and not task.get('smith') and not task.get('prepare') and image not in self.scrubbed and not self.scrub_image(image, key):
                present = False
                with self.lock:
                    self.pulling.discard(image)
                    task['pull_rounds'] = self.sched['max_pull_rounds'] - 1
        if present and not ours:
            # Someone else's image: leave it, and whatever already runs from it, in place when we clean up.
            task['foreign_containers'] = self.task_containers(task)
            task['foreign_agent_images'] = self.agent_images_of(task)
        digest = sh('docker', 'inspect', '-f', '{{index .RepoDigests 0}}', image, timeout=120).stdout.strip() if present else ''
        with self.lock:
            self.pulling.discard(image)
            if ours and image not in self.pulled:
                self.pulled.add(image)
                with open(self.pulled_file, 'a') as f:
                    f.write(image + '\n')
            if present:
                self.ready.add(image)
                if base and not base_was_here:
                    self.bases_pulled.add(base)  # Ours to remove once no task needs it.
            else:
                task['pull_rounds'] += 1
                if task['pull_rounds'] >= self.sched['max_pull_rounds']:
                    for harness in HARNESSES:
                        if task['jobs'][harness] == 'todo':
                            self.record(key, harness, {'status': 'crashed', 'reason': 'image_pull_failed', 'resolved': False,
                                                       'patch': '', 'steps': None, 'malformed_turns': None}, True, 0)
            with open(self.run_dir / 'images.tsv', 'a') as f:
                f.write(f"{image}\t{digest or 'PULL_FAILED'}\t{'pulled' if ours else 'preexisting'}\n")

    def scrub_image(self, image, key):
        """Replace our copy of a task's image with one whose repo has no future. Only images we pulled, never anyone else's."""
        original = sh('docker', 'inspect', '-f', '{{.Id}}', image, timeout=120).stdout.strip()
        done = sh('bash', str(REPO / 'evals/scrub_image.sh'), image, timeout=3600)
        ok = done.returncode == 0
        if ok and original:
            self.scrub_originals[image] = original  # Left untagged by the scrub, and we pulled it, so cleanup takes it too.
            with open(self.scrubbed_file.parent / f'scrub_originals_{os.uname().nodename}.txt', 'a') as f:
                f.write(f'{image} {original}\n')
        with self.lock:
            if ok:
                self.scrubbed.add(image)
                with open(self.scrubbed_file, 'a') as f:
                    f.write(image + '\n')
            with open(self.run_dir / 'scrub.log', 'a') as f:
                f.write(f"{image}\t{'ok' if ok else 'FAILED'}\t{done.stdout.strip()[-40:]}\t{done.stderr.strip()[-200:]}\n")
        return ok

    def remove_containers(self, task):
        containers = self.task_containers(task) - task['foreign_containers']
        if containers:
            sh('docker', 'rm', '-f', *containers, timeout=300)

    def clean_task(self, key):
        """Once both harnesses are done, remove what this run created for the task, and nothing else."""
        task = self.tasks[key]
        self.remove_containers(task)
        for image in self.agent_images_of(task) - task['foreign_agent_images']:
            sh('docker', 'rmi', image, timeout=600)
        # RL returns to the same tasks every update, and Docker Hub limits pulls.
        if task['image'] in self.pulled and not self.sched.get('keep_images'):
            sh('docker', 'rmi', task['image'], timeout=600)
            if task['image'] in self.scrub_originals:
                sh('docker', 'rmi', self.scrub_originals[task['image']], timeout=600)
            # A SWE-smith repo image or a task's published image, once no unfinished task here still needs it.
            base = (task.get('smith') or (None, None))[1] or (task['prepare'][2] if task.get('prepare') else None)
            if base in self.bases_pulled:
                with self.lock:
                    needed = any(not t['cleaned'] and ((t.get('smith') or (None, None))[1] == base or (t.get('prepare') or [None] * 3)[2] == base)
                                 for t in self.tasks.values() if t is not task)
                if not needed:
                    sh('docker', 'rmi', base, timeout=600)
                    with self.lock:
                        self.bases_pulled.discard(base)
        with self.lock:
            self.ready.discard(task['image'])

    def shut_down_jobs(self):
        """Kill running jobs and their containers. Images stay, so a resume on this node doesn't pull them again."""
        with self.lock:
            # Not judged by job state: SIGTERM reaches jobs too, so they may already have been marked idle.
            active = [t for t in self.tasks.values() if t['image'] in self.ready and not t['cleaned']]
            children = list(self.children)
        for process in children:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(self.remove_containers, active))

    def build_cache(self):
        rows = sh('docker', 'buildx', 'du', '--builder', 'default', '--format', 'json', timeout=300).stdout.splitlines()
        return [json.loads(row) for row in rows]

    def prune_build_cache(self):
        """Removing an image doesn't free its build cache, which grows by gigabytes per task. Prune only what this run added.
        Off if scheduler.max_build_cache_gb is null."""
        limit = self.sched['max_build_cache_gb']
        if limit is None:
            return
        units = {'B': 1e-9, 'kB': 1e-6, 'KB': 1e-6, 'MB': 1e-3, 'GB': 1, 'TB': 1e3}
        size = lambda text: float(re.match(r'[\d.]+', text)[0]) * units[re.search(r'[a-zA-Z]+', text)[0]]
        ours = [row for row in self.build_cache() if row['ID'] not in self.foreign_cache]
        if sum(size(row['Size']) for row in ours) > limit:
            # The id filter takes one value per command. Entries still in use are refused, which is what we want.
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(lambda row: sh('docker', 'buildx', 'prune', '--builder', 'default', '-f', '--filter', f"id={row['ID']}", timeout=600), ours))

    def keep_pruning(self):
        """Separate from the monitor, which has to keep running while Docker is slow."""
        while True:
            try:
                self.prune_build_cache()
            except Exception as error:
                print(f'build cache prune failed: {error!r}', flush=True)
            time.sleep(120)

    def adjust_slots(self, stats, gpu_load):
        s, replicas = self.sched, max(1, len(self.config['serving']['gpus']) * self.config['serving']['replicas_per_gpu'])
        cpu = os.getloadavg()[0] / (os.cpu_count() or 1)
        mem = sh('free', '-b').stdout.split('\n')[1].split()
        mem_used = int(mem[2]) / int(mem[1])
        pressure = (stats['waiting'] > s['queue_high_per_replica'] * replicas or stats['kv'] > s['kv_high']
                    or cpu > s['cpu_high'] or mem_used > s['mem_high'])
        room = stats['waiting'] <= s['queue_low_per_replica'] * replicas and self.running >= self.slots - s['slots_step']
        with self.lock:
            if pressure:
                self.slots = max(s['slots_min'], self.slots - s['slots_step'])
            elif room:
                self.slots = min(s['slots_max'], self.slots + s['slots_step'])
        return cpu, mem_used

    def monitor(self, server):
        metrics = open(self.run_dir / 'metrics.tsv', 'a')
        idle_minutes = 0
        while True:
            time.sleep(60)
            stats = server.stats()
            smi = sh('nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits', timeout=60).stdout.split()
            gpu = sum(map(float, smi)) / max(1, len(smi))
            cpu, mem = self.adjust_slots(stats, gpu)
            # Hung jobs raise no crash, so nothing else would notice until the job timeout hours later.
            with self.lock:
                busy = self.running > 0
            idle_minutes = idle_minutes + 1 if busy and stats['running'] + stats['waiting'] == 0 else 0
            if idle_minutes >= self.sched['stall_stop_minutes']:
                self.stopping = f'jobs are running but the model got no requests for {idle_minutes} minutes'
            with self.lock:
                done = {h: sum(t['jobs'][h] == 'done' for t in self.tasks.values()) for h in HARNESSES}
                total, running, slots, ready = len(self.tasks), self.running, self.slots, len(self.ready)
            everywhere = len(list(self.shared_dir.glob('tasks/*/*/*/result.json')))
            free = docker_free_gb()
            if free < self.sched['stop_free_docker_gb']:
                self.stopping = f'only {free:.0f} GB free for Docker'
            elapsed = (time.time() - self.started_at) / 3600
            finished = sum(done.values())
            rate = finished / elapsed if elapsed else 0
            metrics.write(f"{time.time():.0f}\t{gpu:.1f}\t{stats['running']:.0f}\t{stats['waiting']:.0f}\t{stats['kv']:.3f}"
                          f"\t{running}\t{slots}\t{ready}\t{free:.0f}\t{cpu:.2f}\t{mem:.2f}\t{finished}\n")
            metrics.flush()
            (self.run_dir / 'progress.txt').write_text(
                f"all nodes: {everywhere} jobs done\n"
                f"this node: {', '.join(f'{h} {n}/{total}' for h, n in done.items())}, {rate:.1f} jobs/h\n"
                f"GPU {gpu:.0f}%, vLLM running {stats['running']:.0f}, waiting {stats['waiting']:.0f}, KV {stats['kv']:.0%}\n"
                f"slots {running}/{slots}, images ready {ready}, Docker free {free:.0f} GB, CPU {cpu:.0%}, memory {mem:.0%}\n")

    def run(self, server):
        limit = self.sched['pull_workers']
        pulls, jobs = ThreadPoolExecutor(limit), ThreadPoolExecutor(self.sched['slots_max'] + self.sched['grade_workers'])
        cleaner = ThreadPoolExecutor(4)
        threading.Thread(target=self.monitor, args=(server,), daemon=True).start()
        timeouts = ['bash', str(REPO / 'evals/command_timeout.sh')]
        watchdog = subprocess.Popen(timeouts, env={**os.environ, 'LIMIT': str(self.sched['command_timeout_s']),
                                                   'LOG': str(self.run_dir / 'logs/command-timeouts.log'),
                                                   'IMAGES': str(self.pulled_file)})
        last_openhands_start = 0
        threading.Thread(target=self.keep_pruning, daemon=True).start()
        try:
            while not self.stopping:
                if not server.healthy():
                    self.stopping = 'a vLLM replica or the proxy died'
                    break
                with self.lock:
                    pending = [k for k, t in self.tasks.items() if any(s != 'done' for s in t['jobs'].values())]
                    for key, task in self.tasks.items():
                        if key not in pending and not task['cleaned']:
                            task['cleaned'] = True
                            cleaner.submit(self.clean_task, key)
                    if not pending and all(t['cleaned'] for t in self.tasks.values()) and not self.pulling and self.running == 0:
                        break
                    waiting_on_image = [k for k in pending if self.tasks[k]['image'] not in self.ready]
                    unstarted_ready = sum(1 for k in pending if self.tasks[k]['image'] in self.ready
                                          and any(s == 'todo' for s in self.tasks[k]['jobs'].values()))
                    want_pulls = max(0, self.slots - self.running + self.sched['ready_images_ahead'] - unstarted_ready - len(self.pulling))
                    # Tasks on disk still grow when OpenHands builds on them, so leave room for that.
                    to_build = sum(1 for k in pending if self.tasks[k]['image'] in self.ready and self.tasks[k]['jobs'].get('openhands', 'done') != 'done')
                    free = docker_free_gb() - self.sched['task_disk_growth_gb'] * (to_build + len(self.pulling)) if want_pulls else 0
                    lost = []
                    for key in waiting_on_image:
                        image = self.tasks[key]['image']
                        if all(s == 'done' for s in self.tasks[key]['jobs'].values()):
                            continue
                        # An image already here costs no disk. Blocking on it would deadlock a node full of unfinished tasks' images.
                        here = image in self.images_here
                        if want_pulls <= 0 or len(self.pulling) >= limit or (free < self.sched['min_free_docker_gb'] and not here):
                            if here or want_pulls <= 0 or len(self.pulling) >= limit:
                                break
                            continue
                        if image not in self.pulling:
                            if not self.claim(key):
                                lost.append(key)
                                continue
                            self.pulling.add(image)
                            pulls.submit(self.pull_image, key)
                            want_pulls -= 1
                            free -= self.sched['task_disk_growth_gb']
                    for key in lost:
                        del self.tasks[key]
                    for key in pending:
                        if key in lost:
                            continue
                        task = self.tasks[key]
                        if task['image'] not in self.ready:
                            continue
                        for harness in HARNESSES:
                            if task['jobs'][harness] == 'todo' and self.running < self.slots:
                                # Each OpenHands job builds an image and starts a container, and starting many at
                                # once overloads the node until containers fail their health checks.
                                if harness == 'openhands':
                                    if time.time() - last_openhands_start < self.sched['openhands_start_interval_s']:
                                        continue
                                    last_openhands_start = time.time()
                                task['jobs'][harness] = 'running'
                                self.running += 1
                                jobs.submit(self.run_job, key, harness)
                time.sleep(5)
        finally:
            watchdog.terminate()
            if self.stopping:
                self.shut_down_jobs()
            jobs.shutdown(wait=True, cancel_futures=True)
            pulls.shutdown(wait=False, cancel_futures=True)
            cleaner.shutdown(wait=True)
        return self.stopping


def nodes_using_server(run_dir, url):
    """Running sandbox-only nodes that call this node's model server, so it has to stay up for them."""
    running = set(sh('squeue', '-h', '-u', os.environ['USER'], '-n', 'cs769-baseline', '-t', 'R', '-o', '%N').stdout.split())
    return [node.parent.name for node in run_dir.glob('nodes/*/config.json')
            if node.parent.name in running and json.loads(node.read_text()).get('remote_model_url') == url]


def write_manifest(config, run_dir):
    git = lambda *a, cwd=REPO: sh('git', '-C', str(cwd), *a).stdout.strip()
    oh = config['openhands']['repo']
    manifest = {
        'git_sha': git('rev-parse', 'HEAD'), 'dirty': bool(git('status', '--porcelain')),
        'host': os.uname().nodename, 'slurm_job': os.environ.get('SLURM_JOB_ID'), 'started': time.strftime('%FT%TZ', time.gmtime()),
        'openhands_commit': git('rev-parse', 'HEAD', cwd=oh), 'openhands_sdk': git('rev-parse', 'HEAD', cwd=f'{oh}/vendor/software-agent-sdk'),
        'eval_packages': sh(EVAL_PYTHON, '-m', 'pip', 'freeze').stdout.split() or sh('uv', 'pip', 'freeze', '--python', EVAL_PYTHON).stdout.split(),
        'vllm': sh(config['serving']['python'], '-c', 'import vllm;print(vllm.__version__)').stdout.strip().split('\n')[-1],
    }
    (run_dir / 'manifest.json').write_text(json.dumps(manifest, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--suites', required=True)
    parser.add_argument('--ids', default='')
    parser.add_argument('--retry-crashed', action='store_true', help='Rerun jobs recorded as crashed, keeping their records in <run-dir>/crashed')
    parser.add_argument('--model-path', default='', help='Serve this checkpoint instead of the config model')
    parser.add_argument('--model-url', default='', help="Use another node's model server, and run only sandboxes here")
    args = parser.parse_args()
    if args.ids.startswith('@'):  # A long task list comes from a file, one ID per line.
        args.ids = ','.join(Path(args.ids[1:]).read_text().split())
    config = json.loads(Path(args.config).read_text())
    config['remote_model_url'] = args.model_url or None
    if args.model_path:
        config['model']['path'] = args.model_path
    # Which jobs each task gets. evalscope.0, evalscope.1 and so on are repeated rollouts of one task.
    global HARNESSES
    HARNESSES = tuple(config.get('jobs', HARNESSES))
    run_dir = Path(args.run_dir)
    node_dir = run_dir / 'nodes' / os.uname().nodename
    (node_dir / 'logs').mkdir(parents=True, exist_ok=True)
    (node_dir / 'config.json').write_text(json.dumps(config, indent=1))
    write_manifest(config, node_dir)

    free = docker_free_gb()
    needed = config['scheduler']['preflight_free_docker_gb']
    print(f'{os.uname().nodename}: Docker free {free:.0f} GB, Docker Hub pulls left {hub_pulls_remaining()}', flush=True)
    if free < needed:
        raise SystemExit(f'only {free:.0f} GB free for Docker, need {needed} GB; use another node')
    busy = busy_gpus(config['serving']['gpus']) if not args.model_url else None
    if busy:
        raise SystemExit(f'GPUs already in use on {os.uname().nodename} (MiB by index): {busy}; use another node')

    host_ip = sh('hostname', '-I').stdout.split()[0]
    proxy_url = args.model_url or f"http://{host_ip}:{config['serving']['proxy_port']}/v1"
    if args.model_url and 'openhands' in HARNESSES:
        # OpenHands' container calls the model itself, so check from inside one before claiming any tasks. EvalScope calls from the host.
        probe = f"import urllib.request; urllib.request.urlopen('{args.model_url}/models', timeout=20); print('ok')"
        for attempt in range(40):  # The serving node may still be starting.
            reached = sh('docker', 'run', '--rm', 'python:3.12-slim', 'python', '-c', probe, timeout=300)
            if reached.stdout.strip() == 'ok':
                break
            time.sleep(60)
        else:
            raise SystemExit(f'containers here cannot reach {args.model_url}: {reached.stderr[-300:]}')
    server = RemoteServer(args.model_url) if args.model_url else Server(config, node_dir)
    try:
        suites = args.suites.split(',')
        if not config['scheduler'].get('skip_prefetch'):
            prefetch(config, node_dir, suites)
        runner = Runner(config, run_dir, node_dir, suites, set(filter(None, args.ids.split(','))), proxy_url, args.retry_crashed)
        # scancel and the Slurm time limit send SIGTERM. Stop cleanly so no false failures get recorded.
        signal.signal(signal.SIGTERM, lambda *_: setattr(runner, 'stopping', 'received SIGTERM'))
        if not args.model_url:
            server.start()
        print(f"{time.strftime('%T')} serving at {proxy_url}", flush=True)
        stopped = runner.run(server)
        while not args.model_url and not stopped and nodes_using_server(run_dir, proxy_url):
            time.sleep(60)
        print(f"{time.strftime('%T')} {'STOPPED: ' + stopped if stopped else 'finished'}", flush=True)
        raise SystemExit(1 if stopped else 0)
    finally:
        server.stop()


if __name__ == '__main__':
    main()
