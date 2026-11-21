"""Run one task through stock EvalScope and write result.json. Called by baseline.py."""
import argparse
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def prefetch(suite, adapter):
    """Fill EvalScope's dataset cache while online, run no agent, and print which tasks it sees."""
    from evalscope import TaskConfig
    from evalscope.api.registry import get_benchmark

    seen = []
    # Record every task and keep none. Keeping one would make EvalScope check its image.
    adapter.sample_filter = lambda self, sample: seen.append(sample.metadata) or False
    name = suite['evalscope']
    try:
        get_benchmark(name, TaskConfig(model='none', eval_type='openai_api', datasets=[name], dataset_hub='huggingface')).load_dataset()
    except Exception as error:
        print(f'loading stopped after filtering, as expected when no task is kept: {error!r}', file=sys.stderr)
    if not seen:
        raise SystemExit('EvalScope loaded no tasks')
    pairs = sorted(f"{m['instance_id']}:{m.get('base_commit') or m.get('image_name')}" for m in seen)
    print('DATASET', json.dumps({'tasks': len(pairs), 'digest': hashlib.sha256('\n'.join(pairs).encode()).hexdigest()}))


def tolerate_vanishing_images():
    """List Docker images without crashing when one is deleted between listing and inspecting (2026-11-17).

    EvalScope's SWE-bench image check calls docker-py's images.list(), which lists IDs and then inspects each. With
    Docker 29's containerd image store (ip-10-0-229-50), an image our sliding window removes for a finished task can
    vanish in between, and the job crashed with ImageNotFound before the agent started (24 of 40 jobs in test run #2).
    Same listing, minus the vanished image. Nothing the agent sees or the grader does changes.
    """
    from docker.errors import ImageNotFound
    from docker.models.images import ImageCollection

    def listed(self, name=None, all=False, filters=None):
        out = []
        for r in self.client.api.images(name=name, all=all, filters=filters):
            try:
                out.append(self.get(r['Id']))
            except ImageNotFound:
                pass
        return out
    ImageCollection.list = listed


def label_our_containers():
    """Mark every container this job creates, so cleanup can tell ours from other people's. The agent never sees labels."""
    from docker.models.containers import ContainerCollection
    create = ContainerCollection.create

    def labelled(self, *args, **kwargs):
        kwargs['labels'] = {**(kwargs.get('labels') or {}), 'cs769.runner': '1'}
        return create(self, *args, **kwargs)
    ContainerCollection.create = labelled


def main():
    parser = argparse.ArgumentParser()
    for name in ('--config', '--suite', '--instance', '--out', '--api-url'):
        parser.add_argument(name, required=True)
    parser.add_argument('--prefetch', action='store_true')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    suite = config['suites'][args.suite]

    if args.prefetch:
        from evalscope.benchmarks.swe_bench.swe_bench_agentic_adapter import _SWEBenchAgenticAdapterBase
        adapter = _SWEBenchAgenticAdapterBase
        if args.suite == 'swe_gym':
            import swe_gym  # registers the benchmark
            adapter = swe_gym.SWEGymAgenticAdapter
        if args.suite == 'swe_smith':
            import swe_smith  # registers the benchmark
            adapter = swe_smith.SWESmithAgenticAdapter
        if args.suite == 'swe_image':
            import swe_image  # registers the benchmark
            adapter = swe_image.SWEImageAgenticAdapter
        prefetch(suite, adapter)
        return

    label_our_containers()
    tolerate_vanishing_images()
    from evalscope import TaskConfig, run_task
    from evalscope.benchmarks.swe_bench.swe_bench_agentic_adapter import _SWEBenchAgenticAdapterBase
    from evalscope.config import SandboxTaskConfig

    if args.suite == 'swe_gym':
        import swe_gym  # noqa: F401  registers the benchmark
        os.environ['SWE_GYM_IDS'] = args.instance
    if args.suite == 'swe_smith':
        import swe_smith  # noqa: F401  registers the benchmark
        os.environ['SWE_SMITH_IDS'] = args.instance
    if args.suite == 'swe_image':
        import swe_image  # noqa: F401  registers the benchmark
        os.environ['SWE_IMAGE_IDS'] = args.instance
    # Selects this one task. Loading only it also keeps EvalScope from checking every image.
    _SWEBenchAgenticAdapterBase.sample_filter = lambda self, sample: sample.metadata['instance_id'] == args.instance

    run_task(TaskConfig(
        model=config['model']['name'],
        model_id=config['model']['name'],
        api_url=args.api_url,
        api_key='EMPTY',
        eval_type='openai_api',
        datasets=[suite['evalscope']],
        dataset_hub='huggingface',
        generation_config={**config['sampling'], 'timeout': config['request_timeout_s']},
        eval_batch_size=1,
        work_dir=args.out,
        no_timestamp=True,
        ignore_errors=True,
        sandbox=SandboxTaskConfig(default_config=config['sandbox']),
        # Training and screening may use a shorter step limit. Evaluation leaves EvalScope's 250.
        # RL v3 gives each task its own limit ("agent_max_steps_by_task"), raised when a task gives no reward signal.
        agent_config={'mode': 'native', 'max_steps': steps} if (steps := (config.get('agent_max_steps_by_task') or {}).get(args.instance)
                                                                  or config.get('agent_max_steps')) else None,
    ))

    result = {'status': 'crashed', 'resolved': False, 'patch': '', 'steps': None, 'malformed_turns': None}
    for path in glob.glob(f'{args.out}/reviews/*/*.jsonl'):
        for line in open(path):
            score = json.loads(line)['sample_score']['score']
            result.update(status='graded', resolved=bool(score['value'].get('acc')),
                          patch=score.get('extracted_prediction') or '', grade=score.get('metadata'))
    for path in glob.glob(f'{args.out}/predictions/*/*.jsonl'):
        for line in open(path):
            assistant = [m for m in json.loads(line)['messages'] if m.get('role') == 'assistant']
            result.update(steps=len(assistant), malformed_turns=sum(not m.get('tool_calls') for m in assistant))
    Path(args.out, 'result.json').write_text(json.dumps(result))


if __name__ == '__main__':
    main()
