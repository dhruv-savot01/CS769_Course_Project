"""Build SFT data from Open-SWE-Traces, re-rendered exactly as EvalScope would show it to the model.

The traces come from the same kind of agent, but differ from what our model sees: the tool schema, the
wrapping of tool output, and a trailing newline in the prompt. Tokens the model is trained on are the
ones it would generate itself, so tool output and prompts are never in the loss.
"""
import argparse
import collections
import glob
import hashlib
import json
import multiprocessing as mp
import random
import re
from pathlib import Path

import pyarrow.parquet as pq
from evalscope.agent.strategies.swe_bench._observation import _TRUNCATION_WARNING
from evalscope.agent.tools.bash import BASH_TOOL_INFO
from evalscope.benchmarks.swe_bench.swe_bench_agentic_adapter import INSTANCE_TEMPLATE
from transformers import AutoTokenizer

from repo_filter import RepoFilter

SYSTEM = 'You are a helpful assistant that can interact with a computer shell to solve programming tasks.'
PRE = INSTANCE_TEMPLATE.split('{problem_statement}')[0]
TOOLS = [{'type': 'function', 'function': BASH_TOOL_INFO.model_dump(exclude_none=True)}]
# Reading the repo's future is how agents have cheated on these tasks. Ordinary git log and blame on the
# checked-out history can't reach the fix, so they stay, since they're also normal debugging behavior.
HISTORY_HACK = re.compile(r'\bgit\s+(reflog|fetch|pull|cherry-pick|rev-list)\b|\bgit\s+log\b[^|;&]*(--all|-p\b|--patch)'
                          r'|\bgit\s+(show|checkout)\s+[0-9a-f]{7,}|\.git/(objects|refs|packed-refs|ORIG_HEAD)')
TEST_PATH = re.compile(r'(^|[\s/])(tests?|__tests__|spec|testing)(/|\b)|_test\.|\.test\.|test_[^\s/]*\.|conftest', re.I)


def envelope(raw):
    """Turn a trace's JSON tool result into EvalScope's text form. See format_exec_observation."""
    if isinstance(raw, str) and raw.startswith('<returncode>') and '</returncode>\n<' in raw:
        return raw  # The Flash-Next traces store the text form already (2026-11-17).
    d = json.loads(raw)
    rc = d['returncode']
    if 'output_head' in d:
        return (f"<returncode>{rc}</returncode>\n<warning>\n{_TRUNCATION_WARNING}\n</warning>\n"
                f"<output_head>\n{d['output_head']}\n</output_head>\n"
                f"<elided_chars>\n{d['elided_chars']} characters elided\n</elided_chars>\n"
                f"<output_tail>\n{d['output_tail']}\n</output_tail>")
    if 'exception_info' in d and d.get('exception_info'):
        return None  # Timeouts and exceptions have no exact EvalScope text in the trace.
    return f"<returncode>{rc}</returncode>\n<output>\n{d['output'].rstrip()}\n</output>"


def convert(messages):
    """Returns EvalScope-form messages, or a reason string for dropping the trace."""
    if messages[0]['content'] != SYSTEM:
        return 'system prompt differs'
    # The traces' instructions differ from EvalScope's in a few lines, so only the task text is kept.
    user = messages[1]['content']
    end = user.rfind('\n</pr_description>')
    if not user.startswith(PRE) or end < 0:
        return 'prompt template differs'
    problem = user[len(PRE):end]
    if any(m['role'] == 'user' for m in messages[2:]):
        return 'has a nudge turn'
    out = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': INSTANCE_TEMPLATE.format(problem_statement=problem)}]
    submitted = False
    for m in messages[2:]:
        if m['role'] == 'assistant':
            if not m.get('reasoning_content') or not m.get('tool_calls'):
                return 'turn without thinking or a tool call'
            calls = []
            for c in m['tool_calls']:
                args = c['function']['arguments']
                args = json.loads(args) if isinstance(args, str) else args
                if c['function']['name'] != 'bash' or set(args) - {'command', 'timeout'}:
                    return 'unexpected tool call'
                cmd = args.get('command', '')
                if HISTORY_HACK.search(cmd):
                    return 'reads repo history'
                if 'patch.txt' in cmd and 'git diff' in cmd and TEST_PATH.search(cmd.split('>')[0]):
                    return 'patch touches tests'
                submitted = submitted or 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT' in cmd
                calls.append({'type': 'function', 'function': {'name': 'bash', 'arguments': args}})
            out.append({'role': 'assistant', 'content': m.get('content') or '', 'reasoning_content': m['reasoning_content'], 'tool_calls': calls})
        elif m['role'] == 'tool':
            try:
                text = envelope(m['content'])
            except (ValueError, KeyError, TypeError):
                return 'tool result not JSON'  # Rare in the Flash-Next traces (2026-11-17).
            if text is None:
                return 'tool exception'
            out.append({'role': 'tool', 'content': text})
        else:
            return 'unexpected role'
    if not submitted:
        return 'never submits'
    if any('<|im_' in (m.get('content') or '') + (m.get('reasoning_content') or '') for m in out):
        return 'contains special tokens'
    return out


def trained_positions(ids, tok):
    """Everything the model generates: after each assistant prompt, up to and including its end token."""
    start, end = tok.convert_tokens_to_ids('<|im_start|>'), tok.convert_tokens_to_ids('<|im_end|>')
    head = tok.encode('assistant\n<think>\n', add_special_tokens=False)
    positions, i, n = [], 0, len(ids)
    while i < n:
        if ids[i] == start and ids[i + 1:i + 1 + len(head)] == head:
            j = i + 1 + len(head)
            while j < n and ids[j] != end:
                positions.append(j)
                j += 1
            if j < n:
                positions.append(j)
            i = j
        i += 1
    return positions


def tokenize(job):
    row, model, max_tokens = job
    global TOK
    if 'TOK' not in globals():
        TOK = AutoTokenizer.from_pretrained(model)
    ids = TOK.apply_chat_template(row['messages'], tools=TOOLS, tokenize=True, return_dict=False)
    if len(ids) > max_tokens:
        return None
    pos = trained_positions(ids, TOK)
    if not pos:
        return None
    return {'trajectory_id': row['trajectory_id'], 'instance_id': row['instance_id'], 'repo': row['repo'], 'language': row['language'],
            'resolved': row['resolved'], 'input_ids': ids, 'train_positions': pos, 'weight': 1.0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True, nargs='+', help='one or more trace folders')
    p.add_argument('--teachers', default='Qwen3.8-27B', help='comma-separated teacher model names to keep')
    p.add_argument('--languages', default='', help='comma-separated languages to keep (empty: all)')
    p.add_argument('--out', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--include-unresolved', action='store_true')
    p.add_argument('--target', type=int, default=6000)
    p.add_argument('--python-share', type=float, default=0.5)
    p.add_argument('--min-per-language', type=int, default=0, help='each non-Python language keeps at least this many, or all it has')
    p.add_argument('--per-task', type=int, default=2)
    p.add_argument('--per-repo', type=int, default=60)
    p.add_argument('--max-tokens', type=int, default=64000)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()

    blocked = RepoFilter('exclusions.json', 'validation_repos.json')
    files = sorted(f for src in a.source for f in glob.glob(f'{src}/**/*.parquet', recursive=True))
    teachers = set(a.teachers.split(','))
    languages = set(a.languages.split(',')) if a.languages else None
    drops, candidates = collections.Counter(), collections.defaultdict(list)
    # First pass without the conversations, because all of them don't fit in memory on a login node.
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=5000, columns=['trajectory_id', 'instance_id', 'repo', 'language', 'resolved', 'metadata']):
            for r in batch.to_pylist():
                meta = r['metadata'] if isinstance(r['metadata'], dict) else json.loads(r['metadata'])
                if (meta.get('teacher_model') or {}).get('name') not in teachers:
                    drops['teacher'] += 1
                elif languages is not None and r['language'] not in languages:
                    drops['language'] += 1
                elif blocked.blocked(r['repo']):
                    drops['blocked repo'] += 1
                elif r['resolved'] not in (1, True) and not a.include_unresolved:  # -1 means the outcome is unknown, and -1 is truthy
                    drops['unresolved'] += 1
                else:
                    candidates[r['language']].append((r['trajectory_id'], r['instance_id'], r['repo'], r['resolved'] in (1, True)))
    print('candidates', {k: len(v) for k, v in candidates.items()}, flush=True)

    # C and C++ are scarce, so they keep everything. Python gets its share, and the rest share what's left in proportion.
    rng = random.Random(a.seed)
    scarce, others = {'c', 'cpp'}, [k for k in candidates if k not in ('python', 'c', 'cpp')]
    quota = {'python': int(a.target * a.python_share)}
    left = a.target - quota['python'] - sum(len(candidates[k]) for k in scarce if k in candidates)
    # A language whose proportional share is under --min-per-language gets the floor (or all it has), and the
    # remaining languages share what is left in proportion.
    fixed = {}
    while True:
        rest = [k for k in others if k not in fixed]
        weight = sum(len(candidates[k]) for k in rest) or 1
        share = {k: int((left - sum(fixed.values())) * len(candidates[k]) / weight) for k in rest}
        low = {k: min(a.min_per_language, len(candidates[k])) for k in rest if share[k] < min(a.min_per_language, len(candidates[k]))}
        if not low:
            break
        fixed.update(low)
    quota.update(fixed)
    quota.update(share)
    print('quota', quota, flush=True)
    # Pick about twice the quota, since the conversion below drops some. With unresolved traces allowed they keep their natural share.
    wanted = {}
    for lang, pool in candidates.items():
        rng.shuffle(pool)
        per_task, per_repo, picked = collections.Counter(), collections.Counter(), 0
        for tid, iid, repo, resolved in pool:
            if lang not in scarce and picked >= 2 * quota.get(lang, 0):
                break
            if per_task[iid] < a.per_task and (lang in scarce or per_repo[repo] < a.per_repo):
                per_task[iid] += 1
                per_repo[repo] += 1
                picked += 1
                wanted[tid] = picked
    del candidates
    pools = collections.defaultdict(list)
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=500, columns=['trajectory_id', 'instance_id', 'repo', 'language', 'resolved', 'messages']):
            for r in batch.to_pylist():
                if r['trajectory_id'] not in wanted:
                    continue
                msgs = r['messages'] if isinstance(r['messages'], list) else json.loads(r['messages'])
                converted = convert(msgs)
                if isinstance(converted, str):
                    drops[converted] += 1
                else:
                    pools[r['language']].append({'order': wanted[r['trajectory_id']], 'trajectory_id': r['trajectory_id'], 'instance_id': r['instance_id'],
                                                 'repo': r['repo'], 'language': r['language'], 'resolved': r['resolved'] in (1, True), 'messages': converted})
    print('converted', {k: len(v) for k, v in pools.items()}, flush=True)
    print('dropped', dict(drops), flush=True)
    chosen = []
    for lang, pool in pools.items():
        pool.sort(key=lambda r: r['order'])
        chosen += pool if lang in scarce else pool[:quota.get(lang, 0)]
    blocked.check(r['repo'] for r in chosen)
    print('chosen', collections.Counter(r['language'] for r in chosen), flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with mp.Pool(a.workers) as pool:
        results = pool.imap_unordered(tokenize, ((r, a.model, a.max_tokens) for r in chosen), chunksize=8)
        kept, too_long, lengths, shard = [], 0, [], open(out / 'shard-00000.jsonl', 'w')
        for e in results:
            if e is None:
                too_long += 1
                continue
            lengths.append(len(e['input_ids']))
            kept.append({k: e[k] for k in ('trajectory_id', 'instance_id', 'repo', 'language', 'resolved')})
            shard.write(json.dumps(e) + '\n')
        shard.close()
    lengths.sort()
    manifest = {
        'source': f'nvidia/Open-SWE-Traces@4fa4c2a {a.source} teachers {sorted(teachers)}', 'license': 'CC BY 4.0', 'args': vars(a),
        'dropped': dict(drops), 'too_long': too_long, 'examples': len(kept),
        'tokens_total': sum(lengths), 'tokens_median': lengths[len(lengths) // 2] if lengths else 0, 'tokens_max': lengths[-1] if lengths else 0,
        'by_language': collections.Counter(r['language'] for r in kept), 'repos': len({r['repo'] for r in kept}),
        'resolved': sum(r['resolved'] for r in kept),
        'tools_digest': hashlib.sha256(json.dumps(TOOLS, sort_keys=True).encode()).hexdigest(), 'trajectories': kept,
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    print({k: v for k, v in manifest.items() if k not in ('trajectories', 'args')})


if __name__ == '__main__':
    main()
