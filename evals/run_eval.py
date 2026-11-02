"""Run one harness on SWE-Gym tasks, or check the grader with the reference patches.

  python evals/run_eval.py check-grader --ids a,b
  python evals/run_eval.py run --harness native|opencode --ids a,b --out DIR --api-url URL --model NAME
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Sampling from the model card, thinking mode for precise coding tasks.
GENERATION = {'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'presence_penalty': 0.0, 'timeout': 1800}
OPENCODE_TIMEOUT_SECONDS = 7200


def check_grader(ids):
    from datasets import load_dataset
    import swe_gym

    rows = {r['instance_id']: r for r in load_dataset('SWE-Gym/SWE-Gym', split='train') if r['instance_id'] in ids}
    missing = set(ids) - set(rows)
    if missing:
        sys.exit(f'not in SWE-Gym: {sorted(missing)}')
    failed = False
    for instance_id, row in rows.items():
        row = {**row, 'FAIL_TO_PASS': eval_list(row['FAIL_TO_PASS']), 'PASS_TO_PASS': eval_list(row['PASS_TO_PASS'])}
        gold = swe_gym.grade(row, row['patch'])
        empty = swe_gym.grade(row, '')
        ok = gold['resolved'] and not empty['resolved']
        failed |= not ok
        print(json.dumps({'id': instance_id, 'ok': ok, 'gold_resolved': gold['resolved'], 'tests_seen': gold.get('tests_seen'),
                          'gold_reason': gold.get('reason'),
                          'gold_f2p_bad': [t for t, s in gold['fail_to_pass'].items() if s not in swe_gym.PASSING][:5],
                          'gold_p2p_bad': gold['pass_to_pass_failed'][:5], 'tail': '' if ok else gold.get('output_tail', '')[-600:]}))
    sys.exit(1 if failed else 0)


def eval_list(value):
    import ast
    return value if isinstance(value, list) else ast.literal_eval(value)


def run(args):
    from evalscope import TaskConfig, run_task
    from evalscope.agent.external import ExternalAgentConfig
    import swe_gym  # noqa: F401  registers the benchmark

    os.environ['SWE_GYM_IDS'] = args.ids
    agent_config = None
    if args.harness == 'opencode':
        agent_config = ExternalAgentConfig(framework='opencode', timeout=OPENCODE_TIMEOUT_SECONDS)
    run_task(TaskConfig(
        model=args.model,
        model_id=args.model,
        api_url=args.api_url,
        api_key='EMPTY',
        eval_type='openai_api',
        datasets=['swe_gym_agentic'],
        dataset_hub='huggingface',
        generation_config=GENERATION,
        eval_batch_size=len(args.ids.split(',')),
        work_dir=args.out,
        no_timestamp=True,
        ignore_errors=True,
        agent_config=agent_config,
    ))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    check = sub.add_parser('check-grader')
    check.add_argument('--ids', required=True)
    execute = sub.add_parser('run')
    execute.add_argument('--harness', choices=['native', 'opencode'], required=True)
    execute.add_argument('--ids', required=True)
    execute.add_argument('--out', required=True)
    execute.add_argument('--api-url', required=True)
    execute.add_argument('--model', required=True)
    args = parser.parse_args()
    check_grader(args.ids.split(',')) if args.command == 'check-grader' else run(args)
