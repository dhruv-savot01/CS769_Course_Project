"""Grade an OpenHands prediction with the same grader EvalScope uses, and write result.json."""
import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    parser = argparse.ArgumentParser()
    for name in ('--suite', '--instance-file', '--out'):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    instance = json.loads(Path(args.instance_file).read_text())

    rows = [json.loads(line) for path in glob.glob(f'{args.out}/**/output.jsonl', recursive=True) for line in open(path)]
    result = {'status': 'crashed', 'resolved': False, 'patch': '', 'steps': None, 'malformed_turns': None}
    if rows:
        row = rows[-1]
        test_result = row.get('test_result') or {}
        patch = test_result.get('git_patch') or ''
        history = row.get('history') or []
        result.update(status='graded', patch=patch, harness_error=row.get('error'),
                      steps=sum(e.get('kind') == 'ActionEvent' for e in history) or None)
        if patch.strip():
            if args.suite == 'swe_gym':
                import swe_gym
                grade = swe_gym.grade(instance, patch)
            else:
                from evalscope.benchmarks.swe_bench.utils import eval_instance
                arch = 'x86_64'
                grade = eval_instance(instance=instance, pred=patch, timeout=1800, log_dir=args.out,
                                      dockerhub_username='swebench', force_arch=arch)
            result.update(resolved=bool(grade.get('resolved')), grade=grade)
    else:
        # OpenHands reports no prediction when the model keeps repeating itself or uses up its steps.
        # Those are failures of the model and not of the infrastructure, so they aren't rerun as crashes.
        errors = [json.loads(line) for path in glob.glob(f'{args.out}/**/output_errors.jsonl', recursive=True) for line in open(path)]
        error = str(errors[-1].get('error')) if errors else ''
        if 'got stuck' in error:
            result.update(status='graded', reason='agent_stuck')
        elif 'MaxIterationsReach' in error:
            result.update(status='graded', reason='max_steps')
    Path(args.out, 'result.json').write_text(json.dumps(result))


if __name__ == '__main__':
    main()
