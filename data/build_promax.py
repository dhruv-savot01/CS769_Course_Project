"""SWE-Bench ProMax (arXiv:2608.09802) as a held-out evaluation suite for the swe_image harness (2026-11-18).

Dhruv (2026-11-18): run base and our best model on SWE-Bench ProMax, to see whether the SWE-bench gains are general SWE
ability or learnt quirks. 170 tasks, 7 languages, issues created 2025-01 to 2026-01, pinned to Hugging Face revision
014a411 of swe-bench-promax/SWE-Bench-ProMax. The agent sees the problem statement only (no hints_text, which ProMax
writes from the reference patch). Grading follows the official src/evaluation/test_run.py: apply the model patch
(git apply -v, else patch -p1), run the task's eval_script, resolved when it ends with OMNIGRIL_EXIT_CODE=0 and exit 0.
Evaluation only: written under <DATA_ROOT>/test, never read by training.
  python data/build_promax.py
"""
import argparse
import collections
import json
from pathlib import Path

REV = '014a4113c86327beacee3b85e567d32afd56ba56'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default=f'/fsx/dhruv.savot/CS769_Datasets/test/swe_bench_promax_{REV[:7]}')
    p.add_argument('--out', default='/fsx/dhruv.savot/CS769_Datasets/test/swe_bench_promax_v1')
    a = p.parse_args()
    tasks = json.load(open(f'{a.src}/swe-bench-promax.json'))
    scripts = json.load(open(f'{a.src}/eval.json'))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'train.jsonl', 'w') as f:  # the swe_image loader reads <dataset>/train.jsonl
        for t in tasks:
            f.write(json.dumps({
                'instance_id': t['instance_id'], 'repo': t['repo'], 'language': t['language'], 'source': 'promax',
                'problem_statement': t['problem_statement'], 'image_name': t['image_name'], 'base_commit': t['base_commit'],
                'workdir': '/testbed', 'eval_dir': t['working_dir'], 'patch': t['patch'], 'test_patch': t['test_patch'],
                'eval_script': scripts[t['instance_id']]['eval_script'], 'FAIL_TO_PASS': '[]', 'PASS_TO_PASS': '[]',
                'created_at': t['created_at']}) + '\n')
    (out / 'manifest.json').write_text(json.dumps({
        'source': f'swe-bench-promax/SWE-Bench-ProMax@{REV}', 'tasks': len(tasks),
        'languages': collections.Counter(t['language'] for t in tasks), 'license': 'not stated on the dataset card'}, indent=1))
    print(len(tasks), 'tasks ->', out)


if __name__ == '__main__':
    main()
