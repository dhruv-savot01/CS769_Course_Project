#!/bin/bash
# One-screen summary of every running piece of work.
H=/home/cs769_dhruv/runs; L=/fsx/dhruv.savot/CS769_Runs/logs
date -u +%F\ %T; squeue -u "$USER" -h -o "%i %j %T %M %N" | grep -v JobHeldUser; echo "nodes running: $(squeue -u "$USER" -h -t R | wc -l)"
python3 - <<'PY'
import glob, json, os
for d in sorted(glob.glob('/home/cs769_dhruv/runs/val-*') + glob.glob('/home/cs769_dhruv/runs/screen-*')):
    if not os.path.isdir(d + '/tasks'):
        continue
    n = r = 0
    for f in glob.glob(d + '/tasks/*/*/evalscope.*/result.json'):
        n += 1
        try:
            r += bool(json.load(open(f)).get('resolved'))
        except Exception:
            pass
    print(f'{os.path.basename(d):34s} done {n:5d}  resolved {r:5d}')
PY
[ -f $H/rl-v2/history.jsonl ] && tail -n 3 $H/rl-v2/history.jsonl | cut -c1-200
for f in $L/launch-rl-v2.log $L/submit-val-base-nonpy.log $L/submit-scrsm-1.log $L/submit-scr2-1.log; do echo "$(basename $f): $(tail -n 1 $f 2>/dev/null)"; done
