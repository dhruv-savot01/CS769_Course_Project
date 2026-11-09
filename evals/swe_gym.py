"""SWE-Gym tasks through EvalScope's agentic SWE-bench loop, for smoke tests and validation.

EvalScope's grader only knows the SWE-bench repos, so this adds the image naming and a grader.
Set SWE_GYM_IDS to a comma-separated list of instance IDs to pick tasks.
"""
import base64
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import docker
from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.metric import Score
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.swe_bench.swe_bench_agentic_adapter import _AGENTIC_EXTRA_PARAMS, _SWEBenchAgenticAdapterBase
from evalscope.constants import Tags

EXCLUSIONS = Path(__file__).resolve().parents[1] / 'configs' / 'exclusions.json'
RESULT_LINE = re.compile(r'^(PASSED|FAILED|ERROR|XFAIL|XPASS|SKIPPED)\s+(\S+)', re.M)
PASSING = {'PASSED', 'XFAIL'}


def docker_image(instance_id: str) -> str:
    return f"xingyaoww/sweb.eval.x86_64.{instance_id.replace('__', '_s_').lower()}:latest"


def check_not_excluded(repo: str) -> None:
    if repo.replace('/', '__') in json.loads(EXCLUSIONS.read_text())['repos']:
        raise ValueError(f'{repo} is a test-suite repo and must not be used')


def changed_files(patch: str) -> List[str]:
    return re.findall(r'^diff --git a/\S+ b/(\S+)$', patch, re.M)


def run(container, command: str, timeout: int = 1800):
    wrapped = f'source /opt/miniconda3/bin/activate testbed 2>/dev/null; cd /testbed; timeout {timeout} bash -c {_quote(command)}'
    code, output = container.exec_run(['bash', '-lc', wrapped])
    return code, output.decode('utf-8', 'replace')


def _quote(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


def write_file(container, path: str, text: str) -> None:
    encoded = base64.b64encode(text.encode()).decode()
    code, output = container.exec_run(['bash', '-c', f'echo {encoded} | base64 -d > {path}'])
    if code != 0:
        raise RuntimeError(f'could not write {path}: {output!r}')


def grade(instance: Dict[str, Any], patch: str, timeout: int = 1800) -> Dict[str, Any]:
    """Score a patch in a fresh container. Test files are restored before tests run, so edits to them don't count."""
    client = docker.from_env()
    container = client.containers.run(
        docker_image(instance['instance_id']), 'tail -f /dev/null', detach=True, working_dir='/testbed', labels={'cs769.runner': '1'}
    )
    result = {'resolved': False, 'patch_applied': False, 'fail_to_pass': {}, 'pass_to_pass_failed': []}
    try:
        if not patch.strip():
            return {**result, 'reason': 'empty patch'}
        write_file(container, '/tmp/model.patch', patch if patch.endswith('\n') else patch + '\n')
        code, output = run(container, 'git apply --whitespace=nowarn /tmp/model.patch || patch --batch -p1 < /tmp/model.patch')
        if code != 0:
            return {**result, 'reason': 'patch did not apply', 'output': output[-2000:]}
        result['patch_applied'] = True

        test_files = changed_files(instance['test_patch'])
        run(container, f"git checkout {instance['base_commit']} -- {' '.join(test_files)} 2>/dev/null; true")
        write_file(container, '/tmp/test.patch', instance['test_patch'])
        code, output = run(container, 'git apply --whitespace=nowarn /tmp/test.patch')
        if code != 0:
            return {**result, 'reason': 'test patch did not apply', 'output': output[-2000:]}

        python_tests = [f for f in test_files if f.endswith('.py')]
        code, output = run(container, f"pytest -rA --color=no -p no:cacheprovider {' '.join(python_tests)}", timeout)
        status = {name: state for state, name in RESULT_LINE.findall(output)}
        result['fail_to_pass'] = {t: status.get(t, 'MISSING') for t in instance['FAIL_TO_PASS']}
        result['pass_to_pass_failed'] = [t for t in instance['PASS_TO_PASS'] if status.get(t, 'MISSING') not in PASSING]
        result['tests_seen'] = len(status)
        result['resolved'] = bool(status) and all(s in PASSING for s in result['fail_to_pass'].values()) and not result['pass_to_pass_failed']
        result['output_tail'] = output[-1500:]
        return result
    finally:
        container.remove(force=True)


@register_benchmark(
    BenchmarkMeta(
        name='swe_gym_agentic',
        pretty_name='SWE-Gym_Agentic',
        tags=[Tags.CODING],
        description='SWE-Gym tasks run through the agentic SWE-bench loop.',
        dataset_id='SWE-Gym/SWE-Gym',
        metric_list=['acc'],
        eval_split='train',
        prompt_template='{question}',
        extra_params=_AGENTIC_EXTRA_PARAMS,
    )
)
class SWEGymAgenticAdapter(_SWEBenchAgenticAdapterBase):

    def sample_filter(self, sample: Sample) -> bool:
        check_not_excluded(sample.metadata['repo'])
        wanted = os.environ.get('SWE_GYM_IDS')
        return not wanted or sample.metadata['instance_id'] in wanted.split(',')

    def _post_process_samples(self):
        from evalscope.agent.tools.bash import BASH_TOOL_INFO

        for sample in self.test_dataset[self.default_subset]:
            sample.metadata['docker_image'] = docker_image(sample.metadata['instance_id'])
            sample.tools = [*(sample.tools or []), BASH_TOOL_INFO]
        super(_SWEBenchAgenticAdapterBase, self)._post_process_samples()

    def match_score(self, original_prediction, filtered_prediction, reference, task_state) -> Score:
        result = grade(task_state.metadata, filtered_prediction)
        return Score(
            extracted_prediction=filtered_prediction,
            prediction=original_prediction,
            value={'acc': float(result['resolved'])},
            metadata=result,
        )
