"""Failure modes of one policy's runs (2026-11-17, Dhruv: "see what are the failure modes of the model after update 25").

Reads validation runs and/or RL training rollouts (never test-suite runs). For each run: outcome class plus behaviour
features from the trajectory. Prints tables by set.
  python failure_modes.py <name>=<glob of result.json> ...
"""
import collections
import glob
import json
import re
import sys
from pathlib import Path

TEST_CMD = re.compile(r'\b(pytest|py\.test|unittest|tox|nosetests|go test|cargo test|npm (run )?test|yarn test|npx (jest|vitest|mocha)|jest|vitest|mocha|mvn\b.*test|gradle\w* .*test|ctest|make (check|test)|phpunit|rspec|bundle exec)\b')
REPRO = re.compile(r'(reproduce|repro|test_issue|test_fix|check_)\w*\.(py|js|ts|go|rs|java|sh)')
TEST_PATH = re.compile(r'(^|/)(tests?|__tests__|spec|testing)/|_test\.|\.test\.|/test_[^/]*$|\.spec\.', re.I)
LANG_BY_EXT = {'.py': 'python', '.go': 'go', '.rs': 'rust', '.java': 'java', '.ts': 'ts', '.tsx': 'ts', '.js': 'js', '.jsx': 'js',
               '.c': 'c', '.h': 'c/cpp', '.cc': 'cpp', '.cpp': 'cpp', '.hpp': 'cpp', '.php': 'php', '.rb': 'ruby', '.kt': 'kotlin'}


def find_messages(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == 'messages' and isinstance(v, list) and v and isinstance(v[0], dict) and 'role' in v[0]:
                return v
            r = find_messages(v)
            if r:
                return r
    elif isinstance(o, list):
        for v in o:
            r = find_messages(v)
            if r:
                return r
    return None


def text_of(content):
    if isinstance(content, str):
        return content
    out = []
    for p in content or []:
        if isinstance(p, dict):
            out.append(p.get('text') or p.get('reasoning') or '')
    return '\n'.join(out)


def commands(msgs):
    cmds = []
    for m in msgs:
        if m.get('role') != 'assistant':
            continue
        for c in m.get('tool_calls') or []:
            a = (c.get('function') or {}).get('arguments')
            if isinstance(a, str):
                try:
                    a = json.loads(a)
                except ValueError:
                    a = {'command': a}
            cmds.append((a or {}).get('command', '') if isinstance(a, dict) else str(a))
    return cmds


def longest_repeat(cmds):
    best = run = 0
    for i, c in enumerate(cmds):
        run = run + 1 if i and c == cmds[i - 1] else 1
        best = max(best, run)
    return best


def patch_files(patch):
    return re.findall(r'^diff --git a/(\S+)', patch or '', re.M)


def classify(r, msgs):
    g = r.get('grade') or {}
    patch = r.get('patch') or ''
    steps = int(r.get('steps') or 0)
    if r.get('resolved') in (True, 'True'):
        return 'resolved'
    if r.get('crashed') in (True, 'True') or r.get('status') != 'graded':
        return 'crashed'
    if steps >= 250:
        return 'step limit'
    if not patch.strip():
        return 'empty patch'
    if not patch.lstrip().startswith('diff'):
        return 'submitted text, not a diff'
    if g.get('patch_applied') is False:
        return 'patch did not apply'
    f2p = g.get('fail_to_pass') or {}
    p2p = g.get('pass_to_pass_failed') or []
    if isinstance(f2p, dict) and f2p:
        passed = sum(v == 'PASSED' for v in f2p.values())
        if passed == len(f2p) and p2p:
            return 'fixed target, broke other tests'
        if passed == 0:
            return 'wrong fix: no target test passes' + (' (+broke others)' if p2p else '')
        return 'partial fix: some target tests pass' + (' (+broke others)' if p2p else '')
    if p2p:
        return 'broke other tests'
    return 'tests fail (no per-test detail)'


def features(msgs, r):
    cmds = commands(msgs) if msgs else []
    asst = [m for m in (msgs or []) if m.get('role') == 'assistant']
    tools = [text_of(m.get('content')) for m in (msgs or []) if m.get('role') == 'tool']
    no_tool = [m for m in asst if not m.get('tool_calls')]
    patch = r.get('patch') or ''
    files = patch_files(patch)
    reasoning_chars = [len(text_of(m.get('content'))) + len(m.get('reasoning_content') or '') for m in asst]
    return {
        'steps': int(r.get('steps') or 0),
        'max_repeat': longest_repeat(cmds),
        'loop4': longest_repeat(cmds) >= 4,
        'runaway': any(len(text_of(m.get('content'))) + len(m.get('reasoning_content') or '') > 60000 for m in no_tool),
        'no_tool_turns': len(no_tool),
        'ran_tests': any(TEST_CMD.search(c) for c in cmds),
        'ran_repro': any(REPRO.search(c) for c in cmds),
        'edited_tests': any(TEST_PATH.search(f) for f in files),
        'files_changed': len(files),
        'patch_lines': sum(1 for l in patch.splitlines() if l.startswith(('+', '-')) and not l.startswith(('+++', '---'))),
        'cmd_timeouts': sum(('timed out' in t.lower() or 'timeout' in t.lower()[:200]) for t in tools),
        'nonzero_rc': sum(t.startswith('<returncode>') and not t.startswith('<returncode>0<') for t in tools),
        'total_chars': sum(reasoning_chars) + sum(len(t) for t in tools),
        'tests_after_last_edit': bool(cmds) and any(TEST_CMD.search(c) for c in cmds[-8:]),
    }


def language(task_dir, r):
    try:
        inst = json.load(open(task_dir / 'instance.json'))
    except (OSError, ValueError):
        inst = {}
    for k in ('language', 'lang'):
        if inst.get(k):
            return str(inst[k]).lower()
    if r.get('suite') == 'swe_gym':
        return 'python'
    exts = collections.Counter(LANG_BY_EXT.get(Path(f).suffix, '') for f in patch_files(r.get('patch')))
    exts.pop('', None)
    return exts.most_common(1)[0][0] if exts else '?'


def load(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        p = Path(f)
        r = json.load(open(p))
        msgs = None
        for pred in p.parent.glob('predictions/*/*.jsonl'):
            try:
                msgs = find_messages(json.loads(open(pred).readline()))
            except (OSError, ValueError):
                pass
        rows.append({'cls': classify(r, msgs), 'lang': language(p.parent.parent, r), 'suite': r.get('suite'),
                     'iid': r.get('instance_id'), **features(msgs, r), 'has_traj': msgs is not None})
    return rows


def pct(n, d):
    return f'{n}/{d} ({100 * n / d:.0f}%)' if d else '-'


def report(name, rows):
    n = len(rows)
    print(f'\n## {name}: {n} runs, resolved {pct(sum(r["cls"] == "resolved" for r in rows), n)}, trajectories {sum(r["has_traj"] for r in rows)}')
    fails = [r for r in rows if r['cls'] != 'resolved']
    print('\n| Failure class | Runs | % of failures |\n|---|---|---|')
    for k, v in collections.Counter(r['cls'] for r in fails).most_common():
        print(f'| {k} | {v} | {100 * v / len(fails):.0f}% |')
    sl = [r for r in fails if r['cls'] == 'step limit']
    if sl:
        print(f'\nStep-limit runs: exact loop (4+ identical commands) {pct(sum(r["loop4"] for r in sl), len(sl))}, '
              f'runaway reasoning turn {pct(sum(r["runaway"] for r in sl), len(sl))}, '
              f'neither (still exploring/editing) {pct(sum(not r["loop4"] and not r["runaway"] for r in sl), len(sl))}')
    res = [r for r in rows if r['cls'] == 'resolved']
    print('\n| Behaviour | Resolved runs | Failed runs |\n|---|---|---|')
    for k, label in (('ran_tests', 'ran the test suite'), ('ran_repro', 'wrote/ran a reproduction script'), ('edited_tests', 'patch touches test files'),
                     ('tests_after_last_edit', 'ran tests in its last 8 commands'), ('loop4', '4+ identical commands in a row'), ('runaway', 'runaway reasoning turn (>60k chars)')):
        print(f'| {label} | {pct(sum(r[k] for r in res), len(res))} | {pct(sum(r[k] for r in fails), len(fails))} |')
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else '-'
    for k, label in (('steps', 'median steps'), ('files_changed', 'median files changed'), ('patch_lines', 'median patch lines'),
                     ('cmd_timeouts', 'median command timeouts'), ('total_chars', 'median trajectory chars')):
        print(f'| {label} | {med([r[k] for r in res])} | {med([r[k] for r in fails])} |')
    by = collections.defaultdict(list)
    for r in rows:
        by[r['lang']].append(r)
    if len(by) > 1:
        print('\n| Language | Runs | Resolved | Top failure classes |\n|---|---|---|---|')
        for lang, rs in sorted(by.items(), key=lambda x: -len(x[1])):
            top = collections.Counter(r['cls'] for r in rs if r['cls'] != 'resolved').most_common(3)
            print(f'| {lang} | {len(rs)} | {pct(sum(r["cls"] == "resolved" for r in rs), len(rs))} | ' + ', '.join(f'{k} {v}' for k, v in top) + ' |')
    tasks = collections.defaultdict(list)
    for r in rows:
        tasks[r['iid']].append(r['cls'] == 'resolved')
    never = sum(1 for v in tasks.values() if not any(v))
    always = sum(1 for v in tasks.values() if all(v))
    print(f'\nTasks: {len(tasks)}; never solved {never}, always solved {always}, mixed {len(tasks) - never - always}')
    return rows


if __name__ == '__main__':
    out = {}
    for arg in sys.argv[1:]:
        name, pattern = arg.split('=', 1)
        out[name] = report(name, load(pattern))
    json.dump(out, open('/home/cs769_dhruv/runs/failure_modes_update25.json', 'w'))
