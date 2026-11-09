"""Grade a patch on a SWE-smith task with SWE-smith's own harness, and print the result as JSON.

Runs in /fsx/dhruv.savot/envs/cs769-smith, which holds swesmith at a pinned commit. It puts the task's original image
at the bug with its tests, applies the patch, restores test files, and runs and parses the repo's test command with
SWE-smith's own profile. Only finding the bug commit is ours (see bug_state_script), since SWE-smith's version breaks
on some mirrors.
  python grade_smith.py --instance-file task.json --patch-file model.patch --work-dir /tmp/somewhere
"""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from docker.models.containers import ContainerCollection

_create = ContainerCollection.create


def _labelled(self, *args, **kwargs):
    # Our cleanup only touches containers with this label, never anyone else's.
    kwargs['labels'] = {**(kwargs.get('labels') or {}), 'cs769.runner': '1'}
    return _create(self, *args, **kwargs)


ContainerCollection.create = _labelled

from swebench.harness.constants import ResolvedStatus  # noqa: E402
from swebench.harness.grading import get_resolution_status  # noqa: E402
from swesmith.constants import TEST_OUTPUT_END as END, TEST_OUTPUT_START as START  # noqa: E402
from swesmith.harness.grading import get_eval_tests_report  # noqa: E402
from swesmith.profiles import registry  # noqa: E402
from swesmith.profiles.base import RepoProfile  # noqa: E402

# SWE-smith asks GitHub's API whether each mirror is private before every grade. Unauthenticated, that allows only
# 60 requests an hour, and the mirrors we use are public, so skip the question.
RepoProfile._is_repo_private = lambda self: False


def bug_state_script(mirror, instance_id):
    """Shell steps that put the original image at the task's bug, with its tests present.

    SWE-smith's harness assumes every task branch has two commits, the bug and then the test removal, and steps back
    one. Some mirrors have only the bug commit, so step back only if the bug is still there one commit earlier.
    """
    return f"""set -e
cd /testbed
git config --global --add safe.directory '*'
git fetch -q https://github.com/{mirror}.git {instance_id}
git checkout -q -f FETCH_HEAD
if git rev-parse -q --verify HEAD~1 >/dev/null && git checkout -q -f HEAD~1 && git apply --reverse --check /patches/bug.diff 2>/dev/null; then
  echo CS769_BUG_AT_PARENT
else
  git checkout -q -f FETCH_HEAD
  git apply --reverse --check /patches/bug.diff 2>/dev/null || {{ echo CS769_BUG_NOT_FOUND; exit 96; }}
  echo CS769_BUG_AT_HEAD
fi
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--instance-file', required=True)
    p.add_argument('--patch-file', required=True)
    p.add_argument('--work-dir', required=True)
    p.add_argument('--gold', action='store_true', help='grade the task\'s own fix, for checking the grader')
    p.add_argument('--no-fix', action='store_true', help='run the tests with no patch, to check that they fail')
    a = p.parse_args()
    instance = json.loads(Path(a.instance_file).read_text())
    for key in ('FAIL_TO_PASS', 'PASS_TO_PASS'):
        if isinstance(instance[key], str):
            instance[key] = json.loads(instance[key])
    out = {'resolved': False, 'patch_applied': None, 'fail_to_pass': {}, 'pass_to_pass_failed': []}
    patch = '' if a.no_fix else Path(a.patch_file).read_text()
    if not a.gold and not a.no_fix and not patch.strip():
        print(json.dumps({**out, 'reason': 'empty patch'}))
        return
    rp = registry.get_from_inst(instance)
    work = Path(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)  # Some profiles clone the repo here to find its test files.
    (work / 'bug.diff').write_text(instance['patch'])
    # The task's own fix is its bug patch reversed.
    (work / 'model.diff').write_text(patch if patch.endswith('\n') or not patch else patch + '\n')
    apply = 'git apply --verbose --reverse' if a.gold else 'git apply --verbose'
    fix = '' if a.no_fix else (
        f"{{ {apply} /patches/{'bug' if a.gold else 'model'}.diff || patch --batch --fuzz=5 -p1 {'-R ' if a.gold else ''}-i /patches/{'bug' if a.gold else 'model'}.diff; }}"
        " || { echo CS769_PATCH_FAILED; exit 97; }\n")
    # Edits to tests don't count: put back any test file the patch changed.
    tests = [f for f in re.findall(r'^diff --git a/\S+ b/(\S+)$', patch, re.M) if rp._is_test_path(os.path.dirname(f), os.path.basename(f))]
    restore = f'git checkout -q HEAD -- {" ".join(tests)} 2>/dev/null || true\n' if tests and not a.gold else ''
    test_cmd, _ = rp.get_test_cmd(instance)
    if test_cmd.startswith('cd build && ctest'):
        # SWE-smith's C++ profiles run tests built into the image, so a patch never reaches them. Rebuild first.
        test_cmd = 'cmake --build build -j 16 2>&1 | tail -20; ' + test_cmd
    script = bug_state_script(instance['repo'], instance['instance_id']) + fix + restore + f"set +e\nexec 2>&1\necho '{START}'\n{test_cmd}\necho '{END}'\n"
    command = ['docker', 'run', '--rm', '--label', 'cs769.runner=1', '--memory', '10g', '-v', f'{work}:/patches:ro',
               '--entrypoint', '/bin/bash', rp.image_name, '-c', script]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=rp.timeout_ref)
        log = (done.stdout or '') + (done.stderr or '')
    except subprocess.TimeoutExpired:
        print(json.dumps({**out, 'reason': 'tests timed out'}))
        return
    if 'CS769_BUG_NOT_FOUND' in log:
        print(json.dumps({**out, 'reason': 'bug not found on the task branch', 'output': log[-1500:]}))
        return
    if 'CS769_PATCH_FAILED' in log:
        print(json.dumps({**out, 'patch_applied': False, 'reason': 'patch did not apply', 'output': log[-1500:]}))
        return
    body = log.split(START, 1)[-1].split(END, 1)[0]
    status = rp.log_parser(body)
    report = get_eval_tests_report(status, instance)
    f2p, p2p = report['FAIL_TO_PASS'], report['PASS_TO_PASS']
    resolved = get_resolution_status(report) == ResolvedStatus.FULL.value
    out.update(resolved=resolved, patch_applied=not a.no_fix,
               fail_to_pass={**{t: 'PASSED' for t in f2p['success']}, **{t: 'FAILED' for t in f2p['failure']}},
               pass_to_pass_failed=p2p['failure'], tests_seen=len(status), bug_at='parent' if 'CS769_BUG_AT_PARENT' in log else 'head',
               output_tail=body[-1500:])
    print(json.dumps(out))


if __name__ == '__main__':
    main()
