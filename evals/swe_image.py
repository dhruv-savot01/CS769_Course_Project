"""SWE-rebench-V2 and MEnvData-SWE tasks through EvalScope's agentic SWE-bench loop, for C, PHP and Ruby validation.

The agent sees exactly what it sees on SWE-bench: the same prompt, one bash tool and the same submission. Only the
sandbox image and the grader differ. Images come from evals/prepare_image.sh, and grading runs
evals/grade_image_task.py in its own environment. Set SWE_IMAGE_IDS to pick tasks.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.metric import Score
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.swe_bench.swe_bench_agentic_adapter import _AGENTIC_EXTRA_PARAMS, _SWEBenchAgenticAdapterBase
from evalscope.constants import Tags

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'data'))
from repo_filter import RepoFilter  # noqa: E402

TEST_REPOS = RepoFilter('exclusions.json')


def check_not_excluded(repo: str) -> None:
    if TEST_REPOS.blocked(repo):
        raise ValueError(f'{repo} is a test-suite repo and must not be used')

SMITH_PYTHON = '/fsx/dhruv.savot/envs/cs769-smith/bin/python'
DATASET = os.environ.get('SWE_IMAGE_DATASET', '/fsx/dhruv.savot/CS769_Datasets/validation/image_tasks_v1')


def docker_image(instance_id: str) -> str:
    return f'cs769-task/{instance_id.lower()}:v1'


def grade(instance: Dict[str, Any], patch: str, gold: bool = False) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix='cs769-image-') as work:
        Path(work, 'instance.json').write_text(json.dumps(instance, default=str))
        Path(work, 'model.patch').write_text(patch if patch.endswith('\n') or not patch else patch + '\n')
        done = subprocess.run([SMITH_PYTHON, str(HERE / 'grade_image_task.py'), '--instance-file', f'{work}/instance.json',
                               '--patch-file', f'{work}/model.patch', *(['--gold'] if gold else [])],
                              capture_output=True, text=True, timeout=3600)
    lines = [line for line in done.stdout.splitlines() if line.startswith('{')]
    if not lines:
        return {'resolved': False, 'reason': 'grader failed', 'output': (done.stderr or done.stdout)[-1500:]}
    return json.loads(lines[-1])


@register_benchmark(
    BenchmarkMeta(
        name='swe_image_agentic',
        pretty_name='SWE-image-tasks_Agentic',
        tags=[Tags.CODING],
        description='SWE-rebench-V2 and MEnvData-SWE tasks run through the agentic SWE-bench loop.',
        dataset_id=DATASET,
        metric_list=['acc'],
        eval_split='train',
        prompt_template='{question}',
        extra_params=_AGENTIC_EXTRA_PARAMS,
    )
)
class SWEImageAgenticAdapter(_SWEBenchAgenticAdapterBase):

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        return Sample(input=record['problem_statement'], metadata={
            'problem_statement': record['problem_statement'], 'instance_id': record['instance_id'], 'repo': record['repo'],
            'patch': record['patch'], 'image_name': record['image_name'], 'language': record.get('language'),
            **{k: record.get(k) for k in ('source', 'base_commit', 'test_patch', 'workdir', 'test_cmd', 'log_parser', 'eval_script', 'expected_output_json',
                                        'msb_row', 'before_repo_set_cmd', 'selected_test_files_to_run')},
            'FAIL_TO_PASS': self._parse_test_list(record['FAIL_TO_PASS']),
            'PASS_TO_PASS': self._parse_test_list(record['PASS_TO_PASS']),
        })

    def sample_filter(self, sample: Sample) -> bool:
        # The exclusion check keeps SWE-bench test repos out of training and validation. A held-out benchmark run
        # (SWE-Bench ProMax, which shares 5 repos with the SWE-bench test suites) only evaluates, so it skips it.
        if sample.metadata.get('source') != 'promax':
            check_not_excluded(sample.metadata['repo'])
        wanted = os.environ.get('SWE_IMAGE_IDS')
        return not wanted or sample.metadata['instance_id'] in wanted.split(',')

    def _post_process_samples(self):
        from evalscope.agent.tools.bash import BASH_TOOL_INFO

        for sample in self.test_dataset[self.default_subset]:
            sample.metadata['docker_image'] = docker_image(sample.metadata['instance_id'])
            sample.tools = [*(sample.tools or []), BASH_TOOL_INFO]
        super(_SWEBenchAgenticAdapterBase, self)._post_process_samples()

    def match_score(self, original_prediction, filtered_prediction, reference, task_state) -> Score:
        result = grade(task_state.metadata, filtered_prediction)
        return Score(extracted_prediction=filtered_prediction, prediction=original_prediction,
                     value={'acc': float(bool(result.get('resolved')))}, metadata=result)
