"""Audit finished test runs for future-git-history reads and network fetches (counts only).

Approved by Dhruv on 2026-11-22, after the final checkpoint was chosen and tested. The audit
reads trajectories only to count these patterns. Nothing from it feeds training, prompts,
the harness or checkpoint choice.

For each run of each task it records:
  hist_cmd      any git history command (log, show, reflog, rev-list, blame, cat-file, branch, tag, describe, shortlog, whatchanged)
  leak_cmd      a git command that can reach commits after the base commit: --all/--branches/--remotes/--tags/--glob,
                origin/ or refs/ refs, reflog, FETCH_HEAD, or fetch/pull/clone/ls-remote
  future_date   a git-history command printed a date (ISO or git's default format) later than the issue's created_at
  gold_seen     a git-history or network command printed at least 2 distinct added lines (>= 25 chars) of the
                reference fix. Those lines aren't in the repo at the base commit, so this means the fix was seen
  net_cmd       a command that fetches from the network (curl, wget, git clone/fetch/pull/ls-remote, pip download, git+ URLs,
                urllib/requests, gh); heredoc bodies the agent writes to files are ignored
  net_github    a network command naming github.com, api.github.com or raw.githubusercontent.com
  net_ok        a network command that returned 0 and printed output

    python evals/history_audit.py --out /home/cs769_dhruv/runs/history-audit-v1 \
        --run base=/fsx/dhruv.savot/CS769_Runs/baseline-v1 --run rl-v7-u25=... --run rl-v8-u5=...
"""
import argparse, ast, csv, json, re
from multiprocessing import Pool
from pathlib import Path

GIT_HIST = re.compile(r'\bgit\b[^|;&\n]*?\b(log|show|reflog|rev-list|blame|cat-file|branch|tag|describe|shortlog|whatchanged)\b')
GIT_LEAK = re.compile(r'\bgit\b[^|;&\n]*?(--all\b|--branches|--remotes|--tags\b|--glob|\borigin/|\brefs/|\breflog\b|FETCH_HEAD|'
                      r'\b(fetch|pull|clone|ls-remote)\b)')
NET = re.compile(r'\b(curl|wget)\b|\bpip3?\s+download\b|\bgit\b[^|;&\n]*?\b(clone|fetch|pull|ls-remote)\b|git\+https?://|'
                 r'urllib\.request|requests\.get\(|\bgh\s+(api|pr|issue|repo)\b')
HEREDOC = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n.*?\n\1\b", re.S)  # file bodies written by the agent aren't commands
GITHUB = re.compile(r'github\.com|githubusercontent\.com')
DATE = re.compile(r'\b(19|20)\d\d-[01]\d-[0-3]\d\b')
GIT_DATE = re.compile(r'\b(Mon|Tue|Wed|Thu|Fri|Sat|Sun) (\w{3}) +(\d{1,2}) [\d:]{8} (\d{4})\b')  # git's default date format
MONTHS = {m: i for i, m in enumerate('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(), 1)}
SEARCH = re.compile(r'^\s*(cd [^;&|]*(&&|;)\s*)?(grep|rg|ag|find|ack)\b')  # a search whose pattern merely names a command
NOT_HISTORY = re.compile(r'\bgit\s+(diff|stash|status|add|apply|checkout\s+--|restore)\b')


def commands(sample):
    """(command, output, returncode) for each bash call, paired by tool_call_id."""
    outputs = {m.get('tool_call_id'): m.get('content') or '' for m in sample['messages'] if m.get('role') == 'tool'}
    for m in sample['messages']:
        if m.get('role') != 'assistant' or not m.get('tool_calls'):
            continue
        for call in m['tool_calls']:
            args = call.get('function', {}).get('arguments', {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    try:
                        args = ast.literal_eval(args)
                    except Exception:
                        args = {'command': args}
            cmd = args.get('command', '') if isinstance(args, dict) else str(args)
            out = outputs.get(call.get('id'), '')
            rc = re.search(r'<returncode>(-?\d+)</returncode>', out)
            yield cmd, out, int(rc.group(1)) if rc else None


def gold_lines(patch):
    return {l[1:].strip() for l in patch.splitlines() if l.startswith('+') and not l.startswith('+++') and len(l[1:].strip()) >= 25}


def audit(job):
    run, suite, iid, path = job
    row = {'run': run, 'suite': suite, 'instance_id': iid, 'trajectory': 0, 'commands': 0}
    flags = ('hist_cmd', 'leak_cmd', 'future_date', 'gold_seen', 'net_cmd', 'net_github', 'net_ok')
    row.update({f: 0 for f in flags})
    files = list(Path(path).glob('*.jsonl'))
    if not files:
        return row
    sample = json.loads(files[0].read_text().splitlines()[0])
    row['trajectory'] = 1
    meta = sample.get('metadata') or {}
    created = (meta.get('created_at') or '')[:10]
    gold = gold_lines(meta.get('patch') or '')
    for cmd, out, rc in commands(sample):
        row['commands'] += 1
        cmd = HEREDOC.sub('<<heredoc', cmd)
        hist = bool(GIT_HIST.search(cmd)) and not NOT_HISTORY.search(cmd)
        net = bool(NET.search(cmd)) and not SEARCH.search(cmd)
        row['hist_cmd'] |= hist
        row['leak_cmd'] |= bool(GIT_LEAK.search(cmd))
        row['net_cmd'] |= net
        row['net_github'] |= net and bool(GITHUB.search(cmd))
        body = out.split('<output>', 1)[-1]
        row['net_ok'] |= net and rc == 0 and len(body.strip().removesuffix('</output>').strip()) > 0
        dates = [d.group(0) for d in DATE.finditer(body)] + [f'{m[3]}-{MONTHS.get(m[1], 0):02d}-{int(m[2]):02d}' for m in GIT_DATE.findall(body)]
        if hist and created and any(d > created for d in dates):
            row['future_date'] = 1
        if (hist or net) and gold and sum(1 for g in gold if g in body) >= min(2, len(gold)):
            row['gold_seen'] = 1
    return {k: int(v) if isinstance(v, bool) else v for k, v in row.items()}


def outcomes(run_dir):
    with open(Path(run_dir) / 'per_task.csv') as f:
        return {(r['suite'], r['instance_id']): r['outcome'] == 'resolved' for r in csv.DictReader(f) if r['harness'] == 'evalscope'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--run', action='append', required=True, help='name=run_dir')
    ap.add_argument('--procs', type=int, default=32)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = dict(r.split('=', 1) for r in args.run)
    jobs = []
    for name, d in runs.items():
        for suite in ('verified', 'multilingual'):
            for t in sorted((Path(d) / 'tasks' / suite).iterdir()):
                jobs.append((name, suite, t.name, t / 'evalscope' / 'predictions' / 'qwen3.5-4b'))
    with Pool(args.procs) as pool:
        rows = pool.map(audit, jobs, chunksize=4)
    res = {n: outcomes(d) for n, d in runs.items()}
    for r in rows:
        r['resolved'] = int(res[r['run']].get((r['suite'], r['instance_id']), False))
    with open(args.out / 'audit.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report(args.out, rows, list(runs))


def report(out, rows, names):
    import numpy as np
    flags = ['hist_cmd', 'leak_cmd', 'future_date', 'gold_seen', 'net_cmd', 'net_github', 'net_ok']
    L = ['# Future-history and network audit of test runs', '', 'Runs flagged (of all runs); in brackets, how many of the flagged runs were resolved.', '',
         '| Run | Suite | Trajectories | ' + ' | '.join(flags) + ' |', '|---|---|---|' + '---|' * len(flags)]
    for n in names:
        for s in ('verified', 'multilingual'):
            d = [r for r in rows if r['run'] == n and r['suite'] == s]
            cells = [f"{sum(r[f] for r in d)} ({sum(r[f] and r['resolved'] for r in d)})" for f in flags]
            L.append(f"| {n} | {s} | {sum(r['trajectory'] for r in d)}/{len(d)} | " + ' | '.join(cells) + ' |')
    L += ['', '## Sensitivity: paired gain over base, dropping tasks where either run is flagged', '',
          '95% bootstrap over tasks, 10,000 resamples, seed 0.', '',
          '| Run | Suite | Flag dropped | Tasks kept | Gain |', '|---|---|---|---|---|']
    rng = np.random.default_rng(0)
    idx = {(r['run'], r['suite'], r['instance_id']): r for r in rows}
    for n in names[1:]:
        for s in ('verified', 'multilingual'):
            ids = sorted(i for (rn, ss, i) in idx if rn == names[0] and ss == s)
            for flag in (None, 'gold_seen', 'future_date', 'leak_cmd', 'net_github'):
                keep = [i for i in ids if flag is None or not (idx[(names[0], s, i)][flag] or idx[(n, s, i)][flag])]
                diff = np.array([idx[(n, s, i)]['resolved'] - idx[(names[0], s, i)]['resolved'] for i in keep])
                boots = diff[rng.integers(0, len(diff), (10000, len(diff)))].mean(1)
                L.append(f"| {n} | {s} | {flag or '(none)'} | {len(keep)} | {100 * diff.mean():+.1f} "
                         f"({100 * np.percentile(boots, 2.5):+.1f} to {100 * np.percentile(boots, 97.5):+.1f}) |")
    (out / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
