"""Grade a patch on a SWE-rebench-V2 or MEnvData-SWE task in a fresh copy of its original image, and print JSON.

Runs in /fsx/dhruv.savot/envs/cs769-smith. Each source is graded the way its authors grade it:
- SWE-rebench-V2: apply the patch, restore and apply the hidden test patch, run the task's test command, and parse
  the log with the task's parser (copied into evals/rebench_parsers.py). Resolved means every fail-to-pass test
  passes and no pass-to-pass test fails. Restoring test files first is our addition, so edits to tests don't count.
- MEnvData-SWE: apply the patch, then run the task's own eval script, which restores tests, applies the hidden test
  patch and runs them. Resolved means the script reports exit code 0. It gives no per-test results.
  python grade_image_task.py --instance-file task.json --patch-file model.patch [--gold]
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rebench_parsers import NAME_TO_PARSER, normalize_test_name  # noqa: E402
TIMING = [re.compile(r'\s+in\s+\d+(?:\.\d+)?\s+(?:msec|sec)\b', re.I), re.compile(r'\s*\(\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\)\s*$', re.I),
          re.compile(r'\s*\[\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\]\s*$', re.I), re.compile(r'\t\d+(?:\.\d+)?s$')]


def normalize(name):
    return normalize_test_name(name)


def changed_files(patch):
    return re.findall(r'^diff --git a/\S+ b/(\S+)$', patch, re.M)


def run(image, workdir, patches, script, timeout=3600):
    command = ['docker', 'run', '--rm', '--label', 'cs769.runner=1', '-v', f'{patches}:/patches:ro', '-w', workdir,
               '--entrypoint', '/bin/bash', image, '-c', script]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        return done.returncode, (done.stdout or '') + (done.stderr or '')
    except subprocess.TimeoutExpired:
        return 124, 'TIMEOUT'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--instance-file', required=True)
    p.add_argument('--patch-file', required=True)
    p.add_argument('--gold', action='store_true', help='grade the task\'s own fix, to check the grader')
    p.add_argument('--no-fix', action='store_true', help='run the tests with no patch, to check that they fail')
    a = p.parse_args()
    task = json.loads(Path(a.instance_file).read_text())
    patch = task['patch'] if a.gold else Path(a.patch_file).read_text()
    out = {'resolved': False, 'patch_applied': None, 'fail_to_pass': {}, 'pass_to_pass_failed': []}
    if a.no_fix:
        patch = ''
    elif not patch.strip():
        print(json.dumps({**out, 'reason': 'empty patch'}))
        return
    apply = 'git apply -v --3way --recount --ignore-space-change --whitespace=nowarn'
    with tempfile.TemporaryDirectory(prefix='cs769-grade-') as patches:
        Path(patches, 'model.diff').write_text(patch if patch.endswith('\n') or not patch else patch + '\n')
        Path(patches, 'test.diff').write_text(task['test_patch'])
        Path(patches, 'eval.sh').write_text(task.get('eval_script') or '')
        setup = (f"git config --global --add safe.directory '*'\ngit reset -q --hard HEAD\n"
                 + ('' if a.no_fix else f"{apply} /patches/model.diff || {{ echo CS769_PATCH_FAILED; exit 97; }}\n"))
        if task['source'] == 'menvdata-swe':
            code, log = run(task['image_name'], task['workdir'], patches, setup + 'bash /patches/eval.sh')
            if 'CS769_PATCH_FAILED' in log:
                print(json.dumps({**out, 'patch_applied': False, 'reason': 'patch did not apply', 'output': log[-1500:]}))
                return
            match = re.findall(r'OMNIGRIL_EXIT_CODE=(\d+)', log)
            out.update(patch_applied=True, resolved=bool(match) and match[-1] == '0', exit_code=int(match[-1]) if match else None,
                       output_tail=log[-1500:])
            print(json.dumps(out))
            return
        parser = NAME_TO_PARSER[task['log_parser']]
        tests = ' '.join(changed_files(task['test_patch']))
        commands = task['test_cmd'] if isinstance(task['test_cmd'], list) else [task['test_cmd']]
        script = setup + (f'git checkout -q HEAD -- {tests} 2>/dev/null; true\n' if tests else '') + f'{apply} /patches/test.diff\n' + '\n'.join(commands)
        code, log = run(task['image_name'], task['workdir'], patches, script)
    if 'CS769_PATCH_FAILED' in log:
        print(json.dumps({**out, 'patch_applied': False, 'reason': 'patch did not apply', 'output': log[-1500:]}))
        return
    status = {normalize(k): v for k, v in parser(log).items()}
    passed = {k for k, v in status.items() if v == 'PASSED'}
    f2p = {normalize(t): ('PASSED' if normalize(t) in passed else 'FAILED') for t in task['FAIL_TO_PASS']}
    p2p_failed = sorted(normalize(t) for t in task['PASS_TO_PASS'] if normalize(t) not in passed)
    out.update(patch_applied=True, fail_to_pass=f2p, pass_to_pass_failed=p2p_failed, tests_seen=len(status),
               resolved=bool(f2p) and all(v == 'PASSED' for v in f2p.values()) and not p2p_failed, output_tail=log[-1500:])
    print(json.dumps(out))


if __name__ == '__main__':
    main()
