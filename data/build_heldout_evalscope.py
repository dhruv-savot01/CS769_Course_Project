"""heldout_ml_v1 as swe_image tasks for our EvalScope harness (option B, Dhruv 2026-11-20).

Same 293 tasks as data/build_heldout_multilang.py, in the row format evals/swe_image.py reads. The agent sees what it sees
on SWE-bench (prompt, one bash tool, submission); only the sandbox image and grader differ:
- Multi-SWE-bench: per-task image mswebench/<org>_m_<repo>:pr-<number>, repo at /home/<repo>; graded by the
  multi_swe_bench harness (evals/grade_image_task.py grade_msb).
- SWE-bench Pro: image jefzda/sweap-images:<dockerhub_tag>, repo at /app; problem text = problem statement + requirements +
  interface, as SWE-bench Pro presents it; graded as its swe_bench_pro_eval.py does (grade_swebench_pro).

  python data/build_heldout_evalscope.py --src <DATA_ROOT>/test/heldout_ml_v1 --out <DATA_ROOT>/test/heldout_ml_v1/evalscope
"""
import argparse
import json
from pathlib import Path

MSB_LANG = {'js': 'javascript', 'ts': 'typescript', 'c++': 'cpp'}
PRO_LANG = {'js': 'javascript', 'ts': 'typescript'}


def msb_problem(row):
    """The problem text OpenHands' Multi-SWE-bench formatter builds: the linked issues' titles and bodies."""
    issues = row.get('resolved_issues') or []
    parts = [f"{i.get('title') or ''}\n{i.get('body') or ''}".strip() for i in issues]
    return '\n\n'.join(p for p in parts if p) or f"{row.get('title') or ''}\n{row.get('body') or ''}".strip()


def pro_problem(row):
    text = row['problem_statement'].strip()
    if (row.get('requirements') or '').strip():
        text += '\n\nRequirements:\n' + row['requirements'].strip()
    if (row.get('interface') or '').strip():
        text += '\n\nNew interfaces introduced:\n' + row['interface'].strip()
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for line in open(src / 'multi_swe_bench.jsonl'):
        r = json.loads(line)
        rows.append({
            'instance_id': r['instance_id'], 'repo': f"{r['org']}/{r['repo']}", 'language': MSB_LANG.get(r['language'], r['language']),
            'source': 'multi-swe-bench', 'problem_statement': msb_problem(r),
            'image_name': f"mswebench/{r['org']}_m_{r['repo']}:pr-{r['number']}".lower(),
            'base_commit': r['base']['sha'], 'workdir': f"/home/{r['repo']}",
            'patch': r['fix_patch'], 'test_patch': r['test_patch'],
            'FAIL_TO_PASS': json.dumps(sorted(r.get('f2p_tests') or {})), 'PASS_TO_PASS': json.dumps(sorted(r.get('p2p_tests') or {})),
            'msb_row': json.dumps(r),
        })
    for line in open(src / 'swe_bench_pro.jsonl'):
        r = json.loads(line)
        rows.append({
            'instance_id': r['instance_id'], 'repo': r['repo'], 'language': PRO_LANG.get(r['repo_language'], r['repo_language']),
            'source': 'swe-bench-pro', 'problem_statement': pro_problem(r),
            'image_name': f"jefzda/sweap-images:{r['dockerhub_tag']}", 'base_commit': r['base_commit'], 'workdir': '/app',
            'patch': r['patch'], 'test_patch': r['test_patch'],
            'FAIL_TO_PASS': r['fail_to_pass'] if isinstance(r['fail_to_pass'], str) else json.dumps(list(r['fail_to_pass'])),
            'PASS_TO_PASS': r['pass_to_pass'] if isinstance(r['pass_to_pass'], str) else json.dumps(list(r['pass_to_pass'])),
            'before_repo_set_cmd': r['before_repo_set_cmd'], 'selected_test_files_to_run': r['selected_test_files_to_run'],
        })
    # One schema for every row (the datasets loader rejects files whose rows have different fields).
    keys = sorted({k for r in rows for k in r})
    rows = [{k: r.get(k, '') for k in keys} for r in rows]
    with open(out / 'train.jsonl', 'w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    (out / 'ids.txt').write_text('\n'.join(r['instance_id'] for r in rows) + '\n')
    print(len(rows), 'tasks ->', out)


if __name__ == '__main__':
    main()
