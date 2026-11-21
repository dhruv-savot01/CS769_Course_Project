"""Grade a patch on a SWE-rebench-V2 or MEnvData-SWE task in a fresh copy of its original image, and print JSON.

Runs in /fsx/dhruv.savot/envs/cs769-smith. Each source is graded the way its authors grade it:
- SWE-rebench-V2: apply the patch, restore and apply the hidden test patch, run the task's test command, and parse
  the log with the task's parser (copied into evals/rebench_parsers.py). Resolved means every fail-to-pass test
  passes and no pass-to-pass test fails. Restoring test files first is our addition, so edits to tests don't count.
- R2E-Gym: apply the patch, put the hidden tests (/r2e_tests, removed from the agent's image) back at
  /root/r2e_tests with a link from /testbed/r2e_tests (R2E-Gym's layout), and run the image's own run_tests.sh with R2E-Gym's 300 s limit. Resolved means the parsed test
  statuses match expected_output_json exactly: the same tests, each with the same status (R2E-Gym's
  _calculate_reward_r2e and parse_log_pytest, Apache-2.0). The hidden tests sit outside the repo, so a patch that edits
  the repo's own tests can't change them.
- MEnvData-SWE: apply the patch, then run the task's own eval script, which restores tests, applies the hidden test
  patch and runs them. Resolved means the script reports exit code 0. It gives no per-test results.
- SWE-Bench ProMax (held-out evaluation only, 2026-11-18): the official src/evaluation/test_run.py rules; see grade_promax.
  python grade_image_task.py --instance-file task.json --patch-file model.patch [--gold]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rebench_parsers import NAME_TO_PARSER, normalize_test_name  # noqa: E402
TIMING = [re.compile(r'\s+in\s+\d+(?:\.\d+)?\s+(?:msec|sec)\b', re.I), re.compile(r'\s*\(\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\)\s*$', re.I),
          re.compile(r'\s*\[\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\]\s*$', re.I), re.compile(r'\t\d+(?:\.\d+)?s$')]


def r2e_parse_pytest(log):
    """R2E-Gym's parse_log_pytest (src/r2egym/repo_analysis/execution_log_parser.py, Apache-2.0), unchanged."""
    status = {}
    if 'short test summary info' not in log:
        return status
    for line in log.split('short test summary info')[1].strip().split('\n'):
        if 'PASSED' in line:
            status['.'.join(line.split('::')[1:])] = 'PASSED'
        elif 'FAILED' in line:
            status['.'.join(line.split('::')[1:]).split(' - ')[0]] = 'FAILED'
        elif 'ERROR' in line:
            status['.'.join(line.split('::')[1:]).split(' - ')[0]] = 'ERROR'
    return status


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


PROMAX_ENV = {'PIP_NO_INDEX': '1', 'UV_OFFLINE': '1', 'CARGO_NET_OFFLINE': 'true', 'GOPROXY': 'off', 'GOSUMDB': 'off',
              'npm_config_offline': 'true', 'pnpm_config_offline': 'true', 'YARN_ENABLE_NETWORK': '0',
              'COREPACK_ENABLE_DOWNLOAD_PROMPT': '0', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1'}
PROMAX_FLAKY = (re.compile(r'initialize timeout: Elapsed'), re.compile(r'timeout: Elapsed\(\(\)\)'))


def grade_promax(task, patches):
    """SWE-Bench ProMax, as its src/evaluation/test_run.py (revision 014a411) grades: a fresh container of the task image
    with no network and the offline package settings, `git apply -v` (else `patch -p1`) of the model patch in /testbed,
    then the task's eval script (2400 s). Resolved when its last OMNIGRIL_EXIT_CODE is 0 and it exits 0; a failure to
    apply the test patch fails. Known flaky signatures get up to 2 reruns, as there."""
    for attempt in range(3):
        name = f'cs769-promax-{attempt}'
        command = ['docker', 'run', '--rm', '--label', 'cs769.runner=1', '--network', 'none', '--hostname', name,
                   '--add-host', f'{name}:127.0.0.1', '-u', 'root', '-v', f'{patches}:/patches:ro', '-w', '/testbed',
                   *[x for k, v in PROMAX_ENV.items() for x in ('-e', f'{k}={v}')], '--entrypoint', '/bin/bash', task['image_name'], '-c',
                   "cd /testbed\nif [ -s /patches/model.diff ]; then { git apply -v /patches/model.diff || patch -p1 < /patches/model.diff; } "
                   ">/dev/null 2>&1 || { echo CS769_PATCH_FAILED; exit 97; }; fi\nbash /patches/eval.sh"]
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=2400 + 120)
            code, log = done.returncode, (done.stdout or '') + (done.stderr or '')
        except subprocess.TimeoutExpired:
            return {'patch_applied': True, 'reason': 'eval timeout (2400 s)'}
        if 'CS769_PATCH_FAILED' in log:
            return {'patch_applied': False, 'reason': 'patch did not apply', 'output_tail': log[-1500:]}
        if 'OMNIGRIL_TEST_PATCH_APPLY_FAILED=1' in log:
            return {'patch_applied': True, 'reason': 'test patch did not apply', 'output_tail': log[-1500:]}
        marks = re.findall(r'OMNIGRIL_EXIT_CODE=(\d+)\s*$', log, re.M)
        resolved = (marks[-1] == '0' and code == 0) if marks else code == 0
        if resolved or attempt == 2 or not any(p.search(log) for p in PROMAX_FLAKY):
            return {'patch_applied': True, 'resolved': resolved, 'exit_code': int(marks[-1]) if marks else code,
                    'container_exit': code, 'reruns': attempt, 'output_tail': log[-1500:]}


PRO_HARNESS = Path('/fsx/dhruv.savot/CS769_Harnesses/SWE-bench_Pro-os')  # scaleapi/SWE-bench_Pro-os @ 66f9276
OPENHANDS_PY = '/fsx/dhruv.savot/CS769_Harnesses/openhands-benchmarks/.venv/bin/python'  # has multi_swe_bench installed


def strip_binary_hunks(patch):
    """SWE-bench Pro's swe_bench_pro_eval.strip_binary_hunks: drop binary sections of a git patch."""
    kept = []
    for section in re.split(r'(?=^diff --git )', patch or '', flags=re.MULTILINE):
        if section.strip() and not re.search(r'^Binary files .* differ$', section, re.MULTILINE) \
                and not re.search(r'^GIT binary patch$', section, re.MULTILINE):
            kept.append(section)
    return ''.join(kept)


def grade_swebench_pro(task, patch):
    """SWE-bench Pro (heldout_ml_v1), as its swe_bench_pro_eval.py grades with local Docker: the task image, the ENV lines
    of its Dockerfiles exported, reset to the base commit, `git apply -v` of the patch (binary hunks stripped), the
    task's before_repo_set_cmd, its run_script.sh on the selected test files, and its parser.py. Resolved when every
    FAIL_TO_PASS and PASS_TO_PASS test is PASSED."""
    iid = task['instance_id']
    env = []
    for kind in ('base_dockerfile', 'instance_dockerfile'):
        for line in (PRO_HARNESS / 'dockerfiles' / kind / iid / 'Dockerfile').read_text().split('\n'):
            if line.strip().startswith('ENV'):
                env.append(line.strip().replace('ENV', 'export', 1))
    selected = ','.join(json.loads(task['selected_test_files_to_run']))
    entry = '\n'.join(env) + f"""
cd /app
git reset --hard {task['base_commit']}
git checkout {task['base_commit']}
git apply -v /workspace/patch.diff
mkdir -p /tests && cp /workspace/test_patch.patch /tests/test_patch.patch
{task['before_repo_set_cmd'].strip().split(chr(10))[-1]}
bash /workspace/run_script.sh {selected} > /workspace/stdout.log 2> /workspace/stderr.log
python /workspace/parser.py /workspace/stdout.log /workspace/stderr.log /workspace/output.json
"""
    with tempfile.TemporaryDirectory(prefix='cs769-pro-') as ws:
        os.chmod(ws, 0o777)
        Path(ws, 'patch.diff').write_text(strip_binary_hunks(task['_model_patch']))
        for name in ('run_script.sh', 'parser.py'):
            Path(ws, name).write_text((PRO_HARNESS / 'run_scripts' / iid / name).read_text())
        # The pinned dataset's before_repo_set_cmd ends with `git apply /tests/test_patch.patch`; the published images
        # don't contain that file, so the task's own test patch is put there.
        Path(ws, 'test_patch.patch').write_text(task['test_patch'])
        Path(ws, 'entryscript.sh').write_text(entry)
        command = ['docker', 'run', '--rm', '--label', 'cs769.runner=1', '-v', f'{ws}:/workspace', '--entrypoint', '/bin/bash',
                   task['image_name'], '-c', 'bash /workspace/entryscript.sh']
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=3600)
            log = (done.stdout or '') + (done.stderr or '')
        except subprocess.TimeoutExpired:
            return {'patch_applied': None, 'reason': 'eval timeout (3600 s)'}
        out = Path(ws, 'output.json')
        if not out.exists():
            return {'patch_applied': 'error: patch failed' not in log, 'reason': 'no output.json', 'output_tail': log[-1500:]}
        passed = {t['name'] for t in json.loads(out.read_text()).get('tests', []) if t.get('status') == 'PASSED'}
    want = set(json.loads(task['FAIL_TO_PASS'])) | set(json.loads(task['PASS_TO_PASS']))
    missing = sorted(want - passed)
    return {'patch_applied': True, 'resolved': not missing, 'missing_tests': missing[:20], 'output_tail': log[-800:]}


def grade_msb(task, patch):
    """Multi-SWE-bench (heldout_ml_v1), with its own harness (multi_swe_bench.harness.run_evaluation) on one patch, using
    the settings OpenHands' adapter writes (its patch-apply command included), on the published per-task image."""
    row = json.loads(task['msb_row'])
    with tempfile.TemporaryDirectory(prefix='cs769-msb-') as work:
        w = Path(work)
        (w / 'dataset.jsonl').write_text(json.dumps(row) + '\n')
        (w / 'patch.jsonl').write_text(json.dumps({'org': row['org'], 'repo': row['repo'], 'number': row['number'],
                                                   'fix_patch': patch}) + '\n')
        for d in ('workdir', 'output', 'repos', 'logs'):
            (w / d).mkdir()
        config = {'mode': 'evaluation', 'workdir': str(w / 'workdir'), 'patch_files': [str(w / 'patch.jsonl')],
                  'dataset_files': [str(w / 'dataset.jsonl')], 'force_build': False, 'output_dir': str(w / 'output'),
                  'specifics': [], 'skips': [], 'repo_dir': str(w / 'repos'), 'need_clone': False, 'global_env': [],
                  'clear_env': True, 'stop_on_error': False, 'max_workers': 1, 'max_workers_build_image': 1,
                  'max_workers_run_instance': 1, 'log_dir': str(w / 'logs'), 'log_level': 'INFO',
                  'fix_patch_run_cmd': ('bash -c "apt update ; apt install -y patch ; '
                                        "sed -i 's@git apply.*@patch --batch --fuzz=5 -p1 -i /home/test.patch;"
                                        "patch --batch --fuzz=5 -p1 -i /home/fix.patch@g' /home/fix-run.sh ; chmod +x /home/*.sh  ; /home/fix-run.sh\"")}
        (w / 'config.json').write_text(json.dumps(config))
        try:
            done = subprocess.run([OPENHANDS_PY, '-m', 'multi_swe_bench.harness.run_evaluation', '--config', str(w / 'config.json'),
                                   '--mode', 'evaluation'], capture_output=True, text=True, timeout=3600, cwd=work)
        except subprocess.TimeoutExpired:
            return {'patch_applied': None, 'reason': 'eval timeout (3600 s)'}
        report = w / 'output' / 'final_report.json'
        if not report.exists():
            return {'patch_applied': None, 'reason': 'no final_report.json', 'output_tail': ((done.stdout or '') + (done.stderr or ''))[-1500:]}
        rep = json.loads(report.read_text())
    resolved = len(rep.get('resolved_ids') or []) > 0
    return {'patch_applied': True, 'resolved': resolved, 'report': {k: v for k, v in rep.items() if k.endswith('_instances')}}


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
        if task['source'] == 'swe-bench-pro':
            print(json.dumps({**out, **grade_swebench_pro({**task, '_model_patch': patch}, patch)}))
            return
        if task['source'] == 'multi-swe-bench':
            print(json.dumps({**out, **grade_msb(task, patch)}))
            return
        if task['source'] == 'promax':
            print(json.dumps({**out, **grade_promax(task, patches)}))
            return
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
        if task['source'] == 'r2e-gym':
            # The test script and hidden tests are moved aside first, so a patch that creates files with those names
            # still applies, and is then overruled by the real ones.
            # No "git reset --hard": the image's uncommitted environment edits must stay (see prepare_image.sh).
            r2e_setup = "git config --global --add safe.directory '*'\ngit update-index -q --refresh || true\n" + ('' if a.no_fix else f"{apply} /patches/model.diff || {{ echo CS769_PATCH_FAILED; exit 97; }}\n")
            script = ("mv /testbed/run_tests.sh /root/cs769_run_tests.sh\n" + r2e_setup
                      + "find . -name '*.pyc' -delete; find . -name __pycache__ -prune -exec rm -rf {} +; "
                        "find /r2e_tests -name '*.pyc' -delete; find /r2e_tests -name __pycache__ -prune -exec rm -rf {} +\n"
                        # Exactly R2E-Gym's layout (setup_env): pytest resolves the symlink, and collection fails if the
                        # tests sit at /r2e_tests itself (seen on aiohttp).
                        "rm -rf /testbed/r2e_tests /root/r2e_tests && mv /r2e_tests /root/r2e_tests && ln -s /root/r2e_tests /testbed/r2e_tests\n"
                        "timeout 300 bash /root/cs769_run_tests.sh")
            code, log = run(task['image_name'], task['workdir'], patches, script)
            if 'CS769_PATCH_FAILED' in log:
                print(json.dumps({**out, 'patch_applied': False, 'reason': 'patch did not apply', 'output': log[-1500:]}))
                return
            decolor = lambda d: {re.sub(r'\u001b\[\d+m', '', k): v for k, v in d.items()}
            parsed = {k.split(' - ')[0]: v for k, v in decolor(r2e_parse_pytest(log)).items()}
            expected = {k.split(' - ')[0]: v for k, v in decolor(json.loads(task['expected_output_json'])).items()}
            match = len(parsed) == len(expected) and all(not k or (k in expected and parsed[k] == expected[k]) for k in parsed)
            out.update(patch_applied=True, resolved=match, tests_seen=len(parsed), tests_expected=len(expected),
                       fail_to_pass={k: parsed.get(k, 'MISSING') for k, v in expected.items()},
                       pass_to_pass_failed=[], timed_out=code == 124, output_tail=log[-1500:])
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
