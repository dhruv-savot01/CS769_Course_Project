"""RL v2: rollouts on several nodes, each serving the policy on its own GPUs, and a learner on another node.

One node runs this as the coordinator, the other rollout nodes run it with --worker, and the learner node runs
training/trainer.py with --learner-dir pointing at the same root. Each update:
  1. The coordinator picks tasks from the pool and writes a plan: which tasks each node runs, and which policy.
  2. Every rollout node serves that policy, runs its tasks through EvalScope's own loop, and stops serving.
  3. The coordinator turns the rollouts into examples and hands them to the learner, then starts the next update at
     once. The learner trains while the next rollouts run, so rollouts use a policy at most one update old.
Tasks stay on one node (a SWE-smith repo's tasks together), so each image is pulled once. Tasks that are always
solved, or never solved three times running, retire from the pool, and their images are removed.
Pool lines are "<suite> <instance_id>".
"""
import argparse
import collections
import glob
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'evals'))
from baseline import EVAL_PYTHON, Server, base_image, busy_gpus, docker_free_gb, sh  # noqa: E402

TEST_PATH = re.compile(r'(^|/)(tests?|testing|spec)/|(^|/)test_[^/]*$|_test\.[a-z]+$|\.test\.[a-z]+$|(^|/)conftest\.py$')


def group_of(suite, instance_id):
    """Tasks that share images go to the same node: one per SWE-Gym task, one per SWE-smith repo."""
    return instance_id.rsplit('.', 1)[0] if suite == 'swe_smith' else instance_id


def node_of(suite, instance_id, nodes):
    return nodes[zlib.crc32(group_of(suite, instance_id).encode()) % len(nodes)]


def read_pool(path):
    pool = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            suite, instance_id = line.split()
            pool.append((suite, instance_id))
    return pool


def node_serving(config, me):
    """The config with this node's serving GPUs: serving.gpus_by_node can give a node only some of its GPUs (RL v7 rolls
    out on GPUs 0-5 of the node whose GPUs 6-7 serve the teacher)."""
    gpus = config['serving'].get('gpus_by_node', {}).get(me)
    # RL_SERVING_GPUS (2026-11-20): set by scripts/when_gpus_free.sh's caller for whatever node the queue gives us.
    if os.environ.get('RL_SERVING_GPUS'):
        gpus = [int(g) for g in os.environ['RL_SERVING_GPUS'].split(',')]
    config ={**config, 'serving': {**config['serving'], 'gpus': gpus}} if gpus else config
    # scheduler_by_node (2026-11-14): per-node scheduler settings, e.g. keep_images off on a node whose shared Docker disk
    # other users mostly fill (ip-10-0-136-253 had 53 GB free and sat out update 25).
    extra = config.get('scheduler_by_node', {}).get(me)
    return {**config, 'scheduler': {**config['scheduler'], **extra}} if extra else config


def serve_and_roll(update_dir, config, tasks, me):
    """Serve the plan's policy on this node's GPUs, run this node's tasks, and stop serving."""
    config = node_serving(config, me)
    for _ in range(30):  # Other people's processes can hold GPUs outside Slurm. Wait a while, then give up.
        busy = busy_gpus(config['serving']['gpus'])
        if not busy:
            break
        time.sleep(20)
    else:
        raise SystemExit(f'GPUs still in use on {me} (MiB by index): {busy}; use another node')
    config_path = update_dir / f'config_{me}.json'
    config_path.write_text(json.dumps(config, indent=1))
    (update_dir / f'serve_{me}' / 'logs').mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for attempt in range(3):  # vLLM's startup compile has failed once just after the learner used these GPUs.
        server = Server(config, update_dir / f'serve_{me}')
        try:
            server.start()
            break
        except RuntimeError as error:
            server.stop()
            for process in server.processes:
                try:
                    process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    process.kill()
            if attempt == 2:
                raise
            print(f'{time.strftime("%T")} vLLM did not start ({error}); trying again', flush=True)
            for _ in range(30):  # Retry only once the failed attempt has let go of the GPUs.
                time.sleep(10)
                if not busy_gpus(config['serving']['gpus']):
                    break
    t1 = time.time()
    ip = sh('hostname', '-I').stdout.split()[0]
    url = f"http://{ip}:{config['serving']['proxy_port']}/v1"
    suites = sorted({s for s, _ in tasks})
    ids = update_dir / f'ids_{me}.txt'
    ids.write_text('\n'.join(i for _, i in tasks) + '\n')
    with open(update_dir / f'rollouts_{me}.log', 'w') as log:
        subprocess.run([EVAL_PYTHON, str(REPO / 'evals/baseline.py'), '--config', str(config_path), '--run-dir', str(update_dir / 'rollouts'),
                        '--suites', ','.join(suites), '--ids', f'@{ids}', '--model-url', url], stdout=log, stderr=log)
    server.stop()
    for process in server.processes:  # The next policy can't load until these GPUs are free.
        try:
            process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    return {'serve_s': round(t1 - t0), 'rollout_s': round(time.time() - t1)}


def remove_retired_images(root, me, retired):
    """Free disk from tasks that left the pool. Only images this run pulled or built, never anyone else's."""
    record = root / f'pulled_{me}.txt'
    if not record.exists() or not retired:
        return
    ours = set(record.read_text().split())
    removed = root / f'removed_{me}.txt'
    gone = set(removed.read_text().split()) if removed.exists() else set()
    originals_file = root / f'scrub_originals_{me}.txt'
    originals = dict(line.split() for line in originals_file.read_text().splitlines() if line.strip()) if originals_file.exists() else {}
    for suite, instance_id in retired:
        image = base_image(suite, instance_id)
        if image in ours and image not in gone:
            if sh('docker', 'rmi', image, timeout=600).returncode == 0:
                if image in originals:  # The pulled image the scrub built on, now untagged.
                    sh('docker', 'rmi', originals[image], timeout=600)
                with open(removed, 'a') as f:
                    f.write(image + '\n')


def register(root, me, config_path):
    """Join the run as a rollout node, but only with GPUs free of other people's processes."""
    busy = busy_gpus(node_serving(json.loads(Path(config_path).read_text()), me)['serving']['gpus'])
    if busy:
        raise SystemExit(f'GPUs already in use on {me} (MiB by index): {busy}; use another node')
    free = docker_free_gb()
    # Task images stay on the node for the whole run, so a new node needs room for them. A node rejoining after a
    # restart already holds the run's images, which its free space no longer counts (RL v5 couldn't restart on
    # 2026-11-13 with 105 GB free).
    # RL_REGISTER_MIN_GB (2026-11-14): a node whose shared Docker disk is fuller (ip-10-0-136-253: 100 GB free) can still
    # join when tasks are split over 3 nodes; each update's preflight (60 GB) still keeps it from rolling out when short.
    # RL_REJOIN_MIN_GB (2026-11-18): ip-10-0-237-45 rejoins RL v8 with ~28 GB free (other users' images fill the rest),
    # with images not kept and few resident tasks (scheduler_by_node).
    need = int(os.environ.get('RL_REJOIN_MIN_GB', 40)) if (root / 'nodes' / me).exists() else int(os.environ.get('RL_REGISTER_MIN_GB', 150))
    if free < need:
        raise SystemExit(f'only {free:.0f} GB free for Docker on {me}, need {need} GB; use another node')
    (root / 'nodes').mkdir(exist_ok=True)
    (root / 'nodes' / me).touch()


HOLD_PY = '/fsx/dhruv.savot/envs/vllm/bin/python'
HOLD_CODE = ("import time, torch; free, _ = torch.cuda.mem_get_info(); x = torch.empty(int(free * 0.9) // 2, dtype=torch.float16, device='cuda'); "
             "time.sleep(10 ** 9)")


def hold_gpus(gpus):
    """Keep a worker's GPUs occupied while it waits for the next update's plan (2026-11-18).

    Root-owned vLLM processes took all 8 GPUs of two of our RL worker nodes (ip-10-0-233-1, ip-10-0-137-212) within
    our Slurm allocations, each time while the worker sat idle between updates, and the coordinator then stalled
    waiting for rollouts that node could no longer run. One placeholder process per GPU fills its memory until the
    worker needs the GPU again.
    """
    return [subprocess.Popen([HOLD_PY, '-c', HOLD_CODE], env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)},
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for g in gpus]


def release_gpus(holders, gpus):
    for h in holders or []:
        h.terminate()
    for h in holders or []:
        try:
            h.wait(timeout=60)
        except subprocess.TimeoutExpired:
            h.kill()
    for _ in range(30):
        if not busy_gpus(gpus):
            return
        time.sleep(2)


def worker(root, base_config_path, poll=10):
    me = os.uname().nodename
    register(root, me, base_config_path)
    k = int(os.environ.get('RL_FIRST_UPDATE', 0))
    gpus = node_serving(json.loads(Path(base_config_path).read_text()), me)['serving']['gpus']
    holders = None
    while not (root / 'STOP').exists():
        plan_file = root / f'update_{k}' / 'plan.json'
        if not plan_file.exists():
            if holders is None:
                holders = hold_gpus(gpus)
            time.sleep(poll)
            continue
        release_gpus(holders, gpus)
        holders = None
        plan = json.loads(plan_file.read_text())
        mine = [tuple(t) for t in plan['tasks_by_node'].get(me, [])]
        timing = {}
        if mine:
            config = json.loads(Path(base_config_path).read_text())
            config = {**config, 'model': {**config['model'], 'path': plan['policy']}, 'agent_max_steps_by_task': plan.get('step_budget', {})}
            timing = serve_and_roll(root / f'update_{k}', config, mine, me)
        remove_retired_images(root, me, [tuple(t) for t in plan.get('retired', [])])
        (root / f'update_{k}' / f'done_{me}.json').write_text(json.dumps(timing))
        k += 1
    release_gpus(holders, gpus)


def health(rollouts_dir, limits=None, default_limit=100):
    """What to watch for collapse and cheating, and the partial-test signal the reward doesn't use yet.

    limits: each task's step limit this update (adaptive limits), so hit_step_limit counts runs that really hit it."""
    out = collections.Counter()
    steps = []
    for path in glob.glob(f'{rollouts_dir}/tasks/*/*/evalscope.*/result.json'):
        r = json.loads(Path(path).read_text())
        out['rollouts'] += 1
        if r.get('crashed') or r.get('status') != 'graded':
            out['crashed'] += 1
            continue
        out['resolved'] += bool(r.get('resolved'))
        out['no_patch'] += not (r.get('patch') or '').strip()
        steps.append(r.get('steps') or 0)
        out['hit_step_limit'] += (r.get('steps') or 0) >= (limits or {}).get(Path(path).parts[-3], default_limit)
        files = re.findall(r'^diff --git a/\S+ b/(\S+)$', r.get('patch') or '', re.M)
        out['patch_touches_tests'] += any(TEST_PATH.search(f) for f in files)
        grade = r.get('grade') or {}
        f2p = grade.get('fail_to_pass') or {}
        passed = sum(v in ('PASSED', 'XFAIL') for v in f2p.values())
        if not r.get('resolved') and f2p and 0 < passed:
            out['partly_fixed'] += 1
        if not r.get('resolved') and f2p and passed == len(f2p) and grade.get('pass_to_pass_failed'):
            out['fixed_but_broke_others'] += 1
    out['mean_steps'] = round(sum(steps) / len(steps), 1) if steps else 0
    return dict(out)


def group_rewards(rollouts_dir):
    """Rewards per task this update, for retirement."""
    rewards = collections.defaultdict(list)
    for path in glob.glob(f'{rollouts_dir}/tasks/*/*/evalscope.*/result.json'):
        r = json.loads(Path(path).read_text())
        if r.get('status') == 'graded' and not r.get('crashed'):
            suite, instance_id = Path(path).parts[-4], Path(path).parts[-3]
            rewards[(suite, instance_id)].append(float(bool(r.get('resolved'))))
    return rewards


def run_learner_here(root, update_dir, base_model, max_tokens, k, mirror_every, lr=1e-6, opd=None, extra=()):
    """One learner step on this node's GPUs, which vLLM has just released. State lives in RAM between steps, with a
    copy on /home every few updates in case the job ends."""
    state = Path('/dev/shm') / f'cs769-learner-{root.name}'
    mirror = root / 'learner_state'
    seen = lambda d: int((d / 'update').read_text()) if (d / 'update').exists() else None
    if state.exists() and seen(state) != k - 1:
        shutil.rmtree(state)  # Our own state from a different point in the run; continuing from it would mix runs.
    if not state.exists() and (mirror / 'optim.pt').exists():
        if seen(mirror) != k - 1:
            raise SystemExit(f'saved learner state is after update {seen(mirror)}, not {k - 1}; resume with RL_FIRST_UPDATE=auto')
        shutil.copytree(mirror, state)
    env = {**os.environ, 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
    # RL_LEARNER_GPUS (2026-11-19): train on these GPUs only, e.g. 1-7 on ip-10-0-232-187 whose GPU 0 is held outside Slurm.
    learner_gpus = [int(g) for g in os.environ.get('RL_LEARNER_GPUS', '0,1,2,3,4,5,6,7').split(',')]
    env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, learner_gpus))
    # The trainer writes its state only once a step has finished, so a step that crashed (a CUDA error on one GPU,
    # RL v5 update 9) can be retried in place, which costs minutes instead of redoing the update's rollouts.
    for attempt in range(2):
        done = run_trainer_once(root, update_dir, base_model, max_tokens, state, lr, opd, env, attempt, extra)
        if done.returncode == 0 and (update_dir / 'learner.json').exists():
            break
        for _ in range(30):  # Let the failed step's processes release the GPUs.
            if not busy_gpus(learner_gpus):
                break
            time.sleep(10)
    if done.returncode != 0 or not (update_dir / 'learner.json').exists():
        raise SystemExit(f'learner step failed for update {k}; see {update_dir / "learner.log"}')
    (state / 'update').write_text(str(k))
    if k % mirror_every == 0:
        tmp = mirror.with_name(mirror.name + '.tmp')
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(state, tmp)
        shutil.rmtree(mirror, ignore_errors=True)
        tmp.rename(mirror)


def ppo_flags(ppo):
    """RL v9 (2026-11-18): config "ppo": {"minibatches", "clip_low", "clip_high", "kl_coef", "kl_ref"} -> trainer flags."""
    if not ppo:
        return []
    return ['--ppo-minibatches', str(ppo.get('minibatches', 4)), '--ppo-clip-low', str(ppo.get('clip_low', 0.2)),
            '--ppo-clip-high', str(ppo.get('clip_high', 0.28)), '--kl-coef', str(ppo.get('kl_coef', 0.0)),
            *(['--kl-ref', ppo['kl_ref']] if ppo.get('kl_ref') else [])]


def run_trainer_once(root, update_dir, base_model, max_tokens, state, lr, opd, env, attempt, extra=()):
    with open(update_dir / ('learner.log' if attempt == 0 else f'learner.retry{attempt}.log'), 'w') as log:
        done = subprocess.run(['/fsx/dhruv.savot/envs/vllm/bin/python', '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node', str(len(env.get('CUDA_VISIBLE_DEVICES', '0,1,2,3,4,5,6,7').split(','))),
                               str(REPO / 'training/trainer.py'), '--model', base_model, '--data', str(update_dir), '--out', str(root / 'learner'),
                               '--one-step', str(update_dir), '--state-dir', str(state), '--lr', str(lr), '--max-tokens', str(max_tokens),
                               '--beta2', '0.98', '--eps', '1e-15',
                               *(['--opd-coef', str(opd['coef']), '--opd-clip', str(opd.get('clip', 3.0))] if opd else []),
                               *(['--opd-failed-only'] if opd and opd.get('failed_only') else []), *extra],
                              stdout=log, stderr=subprocess.STDOUT, env=env)
    return done


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--config', default=str(REPO / 'configs/rl_v2.json'))
    p.add_argument('--pool', help='task pool, lines of "<suite> <instance_id>"')
    p.add_argument('--nodes', help='comma-separated rollout nodes, this one included; or wait for --rollout-nodes to register')
    p.add_argument('--rollout-nodes', type=int, default=2)
    p.add_argument('--start-policy', help='model directory for the first update')
    p.add_argument('--tasks-per-update', type=int, default=16)
    p.add_argument('--updates', type=int, default=1000)
    p.add_argument('--keep-every', type=int, default=5)
    p.add_argument('--max-tokens', type=int, default=48000)
    p.add_argument('--max-gym-per-node', type=int, default=30, help='SWE-Gym images are about 8 GB each')
    p.add_argument('--max-smith-repos-per-node', type=int, default=40)
    p.add_argument('--max-image-tasks-per-node', type=int, default=60)
    p.add_argument('--learner-timeout-s', type=int, default=7200)
    p.add_argument('--max-empty-share', type=float, default=0.85)
    p.add_argument('--colocate-learner', action='store_true', help='train on this node\'s GPUs between rollout rounds, with no learner node')
    p.add_argument('--worker', action='store_true')
    a = p.parse_args()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    # A marker file can switch modes for jobs already in the queue, which can't be resubmitted without losing their place.
    a.colocate_learner = a.colocate_learner or (root / 'COLOCATE_LEARNER').exists()
    if a.worker:
        worker(root, a.config)
        return

    me = os.uname().nodename
    register(root, me, a.config)
    if a.nodes:
        nodes = a.nodes.split(',')
    else:  # Rollout nodes are wherever Slurm put them, so they register here.
        while len(list((root / 'nodes').iterdir())) < a.rollout_nodes:
            time.sleep(10)
        nodes = sorted(p.name for p in (root / 'nodes').iterdir())[:a.rollout_nodes]
        if me not in nodes:
            raise SystemExit(f'this node {me} is not among the registered rollout nodes {nodes}')
    (root / 'rollout_nodes.json').write_text(json.dumps(nodes))
    first = os.environ.get('RL_FIRST_UPDATE', '0')
    if first == 'auto':  # Resume after the last update the learner finished. A partial later update is set aside.
        learned = [int(d.parent.name.split('_')[1]) for d in root.glob('update_*/learner.json')]
        k = max(learned) + 1 if learned else 0
        if a.colocate_learner:
            # The full-precision state to continue from may be older than the last finished update (the copy on /home is
            # refreshed every few updates). Redo the updates it hasn't seen, so no learner step is silently dropped.
            for marker in (Path('/dev/shm') / f'cs769-learner-{root.name}' / 'update', root / 'learner_state' / 'update'):
                if marker.exists():
                    k = min(k, int(marker.read_text()) + 1)
                    break
        for later in sorted(root.glob('update_*'), key=lambda d: int(d.name.split('_')[1])):
            if int(later.name.split('_')[1]) >= k:
                later.rename(root / f'stopped_{later.name}_{int(time.time())}')
    else:
        k = int(first)
    state_file = root / 'pool_state.json'
    state = json.loads(state_file.read_text()) if state_file.exists() else {'retired': [], 'all_fail_streak': {}}
    state.setdefault('step_budget', {})
    history = open(root / 'history.jsonl', 'a')
    previous = None  # The update whose examples the learner is working on.
    while k < a.updates and not (root / 'STOP').exists():
        # Rollouts use the newest policy, and never one more than one update old.
        if previous is not None and previous >= 1:
            waited = time.time()
            while not (root / f'update_{previous - 1}' / 'learner.json').exists():
                if time.time() - waited > a.learner_timeout_s:
                    raise SystemExit(f'no learner result for update {previous - 1}; is the learner job alive?')
                time.sleep(10)
        done = [int(d.parent.name.split('_')[1]) for d in root.glob('update_*/learner.json')]
        policy = str(root / f'update_{max(done)}' / 'policy') if done else a.start_policy
        update_dir = root / f'update_{k}'
        update_dir.mkdir(parents=True, exist_ok=True)

        # The pool is read again each update, so tasks screening finds later join it. Each node holds only so many
        # tasks' images, chosen in a fixed hash order so that tasks already on disk stay in.
        retired = {tuple(t) for t in state['retired']}
        active = [t for t in read_pool(a.pool) if t not in retired]
        resident, counts = [], collections.Counter()
        for suite, instance_id in sorted(active, key=lambda t: zlib.crc32(group_of(*t).encode())):
            node = node_of(suite, instance_id, nodes)
            if suite == 'swe_smith':
                key = (node, 'smith', group_of(suite, instance_id))
                if key not in counts and sum(1 for c in counts if c[:2] == (node, 'smith')) >= a.max_smith_repos_per_node:
                    continue
                counts[key] += 1
            else:  # SWE-Gym images are about 8 GB; SWE-rebench-V2 and MEnvData images about 1.5 GB.
                kind, cap = ('gym', a.max_gym_per_node) if suite == 'swe_gym' else ('image', a.max_image_tasks_per_node)
                if counts[(node, kind)] >= cap:
                    continue
                counts[(node, kind)] += 1
            resident.append((suite, instance_id))
        tasks = random.Random(769 + k).sample(resident, min(a.tasks_per_update, len(resident)))
        by_node = collections.defaultdict(list)
        for task in tasks:
            by_node[node_of(*task, nodes)].append(task)
        newly_retired = state.get('pending_cleanup', [])
        config = json.loads(Path(a.config).read_text())
        # Adaptive step limit per task: a task starts at "start" steps, and each time none of its rollouts is solved it
        # gets "raise_by" more, up to "max". A task no rollout solves gives no learning signal, often only for lack of steps.
        adaptive = config.get('adaptive_steps')
        budget = {i: state['step_budget'].get(f'{s} {i}', adaptive['start']) for s, i in tasks} if adaptive else {}
        (update_dir / 'plan.json').write_text(json.dumps({'tasks_by_node': by_node, 'policy': policy, 'pool_active': len(active),
                                                          'pool_resident': len(resident), 'retired': newly_retired, 'step_budget': budget}))
        state['pending_cleanup'] = []
        t0 = time.time()
        config = {**config, 'model': {**config['model'], 'path': policy}, 'agent_max_steps_by_task': budget}
        timing = serve_and_roll(update_dir, config, by_node.get(me, []), me) if by_node.get(me) else {}
        remove_retired_images(root, me, [tuple(t) for t in newly_retired])
        (update_dir / f'done_{me}.json').write_text(json.dumps(timing))
        while not all((update_dir / f'done_{n}.json').exists() for n in nodes):
            time.sleep(10)
        rolled = time.time()

        report = health(update_dir / 'rollouts', budget, config.get('agent_max_steps') or 100)
        # A broken environment looks like a bad policy, and training on it would teach the wrong thing.
        graded = report.get('rollouts', 0) - report.get('crashed', 0)
        if not graded or report.get('no_patch', 0) / graded > a.max_empty_share or report.get('crashed', 0) / max(report.get('rollouts', 1), 1) > 0.5:
            raise SystemExit(f'update {k} looks broken, stopping before training: {report}')
        examples = update_dir / 'examples'
        tokenizer = json.loads(Path(a.config).read_text())['model']['path']  # The base model's, which training doesn't change.
        subprocess.run([EVAL_PYTHON, str(REPO / 'training/rl_examples.py'), '--rollouts', str(update_dir / 'rollouts'), '--out', str(examples),
                        '--model', tokenizer, '--max-tokens', str(a.max_tokens), '--reward', json.loads(Path(a.config).read_text()).get('reward', 'binary'),
                        '--partial-cap', str(json.loads(Path(a.config).read_text()).get('partial_cap', 0.5)),
                        '--invalid-reward', str(json.loads(Path(a.config).read_text()).get('invalid_reward', 0.0)),
                        *(['--mask-limits', '--step-limits', str(update_dir / 'plan.json'), '--default-step-limit', str(config.get('agent_max_steps') or 250)]
                          if config.get('mask_limits') else []),
                        *(['--keep-no-signal'] if config.get('opd') or config.get('keep_no_signal') else []),
                        *(['--loop-gate', str(config['loop_gate']['consecutive'])] if config.get('loop_gate') else [])], check=True,
                       stdout=open(update_dir / 'examples.log', 'w'), stderr=subprocess.STDOUT)
        (examples / 'READY').touch()
        if a.colocate_learner:
            # Weights start from the policy these rollouts used, unless saved full-precision state exists.
            # mirror_every 1 copies the full-precision state to /home after every update (about 2 minutes), so a lost node
            # costs one update. The flag file tells the stop-gap mirror loop (scripts_tmp/mirror_rl_state.sh) to stop.
            # On-policy distillation: the teacher (training/teacher_score.py, on another node) scores these examples. Wait
            # a bounded time for it, then train without the teacher term rather than stall the run.
            opd = config.get('opd')
            if opd:
                waited = time.time()
                while not (examples / 'TEACHER_READY').exists() and time.time() - waited < opd.get('wait_s', 1800):
                    time.sleep(10)
                if not (examples / 'TEACHER_READY').exists():
                    print(f'update {k}: no teacher scores after {opd.get("wait_s", 1800)} s; training on the outcome only', flush=True)
                # Teacher on this same node (2026-11-14: another user's container took all of ip-10-0-215-33's GPUs, so
                # RL moved to one node): the learner needs all 8 GPUs, so wait for scripts_tmp/teacher_yield.sh to end
                # the teacher on yield_gpus before training.
                if opd.get('yield_gpus'):
                    waited, busy = time.time(), []
                    while time.time() - waited < opd.get('yield_wait_s', 900):
                        used = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'],
                                              capture_output=True, text=True).stdout
                        busy = [l for l in used.splitlines() if int(l.split(',')[0]) in opd['yield_gpus'] and int(l.split(',')[1]) > 2000]
                        if not busy:
                            break
                        time.sleep(10)
                    print(f'update {k}: teacher GPUs {opd["yield_gpus"]} {"free" if not busy else "STILL BUSY"} after {round(time.time() - waited)} s', flush=True)
            mirror_every = config.get('mirror_every', a.keep_every)
            if mirror_every == 1:
                (root / 'MIRROR_BUILTIN').touch()
            run_learner_here(root, update_dir, config['model']['path'], a.max_tokens, k, mirror_every, config.get('lr', 1e-6), opd,
                             (['--loop-penalty', str(config['loop_gate'].get('penalty', 1.0))] if config.get('loop_gate') else [])
                             + ppo_flags(config.get('ppo'))
                             + (['--sample-temperature', str(config['logit_temperature'])] if config.get('logit_temperature') else []))

        # Retire tasks the policy always solves, or has failed every time in three updates running.
        for task, rewards in group_rewards(update_dir / 'rollouts').items():
            key = ' '.join(task)
            if rewards and min(rewards) == 1:
                state['retired'].append(list(task))
                state['pending_cleanup'].append(list(task))
            elif rewards and max(rewards) == 0 and adaptive and state['step_budget'].get(key, adaptive['start']) < adaptive['max']:
                # Not solved at this limit: try more steps next time before counting it as unsolvable.
                state['step_budget'][key] = min(adaptive['max'], state['step_budget'].get(key, adaptive['start']) + adaptive['raise_by'])
            elif rewards and max(rewards) == 0:
                state['all_fail_streak'][key] = state['all_fail_streak'].get(key, 0) + 1
                if state['all_fail_streak'][key] >= 3:
                    state['retired'].append(list(task))
                    state['pending_cleanup'].append(list(task))
            else:
                state['all_fail_streak'][key] = 0
        state_file.write_text(json.dumps(state))

        row = {'update': k, 'policy': policy, **report, 'examples': json.loads((examples / 'stats.json').read_text()),
               'timing': {n: json.loads((update_dir / f'done_{n}.json').read_text()) for n in nodes}, 'update_s': round(rolled - t0),
               'pool_active': len(active), 'pool_resident': len(resident), 'retired_total': len(state['retired']),
               'step_budgets': dict(collections.Counter(budget.values()))}
        history.write(json.dumps(row) + '\n')
        history.flush()
        print(row, flush=True)
        # Keep a policy every few updates for validation, by hard link so the loop's own clean-up doesn't remove it.
        # Every finished policy is checked, not only the last one: a restart used to skip some (only update_0 was kept
        # before update 12).
        for done_policy in root.glob('update_*/policy'):
            j = int(done_policy.parent.name.split('_')[1])
            kept = root / 'kept' / f'update_{j}'
            if j % a.keep_every == 0 and (done_policy.parent / 'learner.json').exists() and not kept.exists():
                kept.parent.mkdir(exist_ok=True)
                shutil.copytree(done_policy, f'{kept}.tmp', copy_function=os.link, dirs_exist_ok=True)
                os.rename(f'{kept}.tmp', kept)
        if previous is not None and previous >= 1:
            older = root / f'update_{previous - 2}' / 'policy'
            if previous >= 2 and older.exists():
                shutil.rmtree(older)
            (root / f'update_{previous - 1}' / 'examples' / 'shard-00000.jsonl').unlink(missing_ok=True)
        previous = k
        k += 1


if __name__ == '__main__':
    main()
