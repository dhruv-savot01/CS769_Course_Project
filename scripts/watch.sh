#!/bin/bash
# Wait until something needs attention, then print a summary: a work item failed, an RL run stalled, we hold fewer
# than MIN_NODES nodes, or MAX_MINUTES passed.
H=/home/cs769_dhruv/runs; Q=$H/workqueue
done0=$(ls $Q/done | wc -l); t0=$(date +%s); max=${MAX_MINUTES:-120}; why=timer
while [ $(( $(date +%s) - t0 )) -lt $((max * 60)) ]; do
  sleep 120
  n=$(ls $Q/done | wc -l)
  if [ "$n" -gt "$done0" ]; then
    for f in $(ls -t $Q/done | head -$((n - done0))); do
      c=$(python3 -c "import json;print(json.load(open('$Q/done/$f')).get('returncode'))" 2>/dev/null)
      [ "$c" != 0 ] && [ "$c" != None ] && { why="item failed: $f ($c)"; break 2; }
    done
    done0=$n
  fi
  for r in rl-v2 rl-v2b; do
    h=$H/$r/history.jsonl
    item=$(ls $Q/running/*-${r}-coordinator.* 2>/dev/null | head -1)
    [ -n "$item" ] && [ -f $h ] || continue
    last=$(stat -c %Y $h); started=$(stat -c %Y "$item"); [ "$started" -gt "$last" ] && last=$started
    [ $(( $(date +%s) - last )) -gt 4500 ] && { why="$r: no update in 75 minutes"; break 2; }
  done
  [ "$(squeue -u "$USER" -h -t R | wc -l)" -lt "${MIN_NODES:-4}" ] && { why="fewer than ${MIN_NODES:-4} nodes running"; break; }
done
echo "WHY: $why"; date -u
squeue -u "$USER" -h -o "%i %j %T %M %N" | grep -v JobHeldUser
ls $Q/running $Q/pending
python3 - <<'P'
import json, os
for root in ('rl-v2', 'rl-v2b'):
    p = f'/home/cs769_dhruv/runs/{root}/history.jsonl'
    if os.path.exists(p):
        for l in list(open(p))[-6:]:
            r = json.loads(l)
            print(root, r['update'], 'res', r.get('resolved'), 'nopatch', r.get('no_patch'), 'limit', r.get('hit_step_limit'), 'tests', r.get('patch_touches_tests'),
                  'steps', r.get('mean_steps'), 's', r.get('update_s'), 'pool', r.get('pool_active'), 'ret', r.get('retired_total'))
for d in sorted(os.listdir('/home/cs769_dhruv/runs')):
    if d.startswith('val-rl') and os.path.exists(f'/home/cs769_dhruv/runs/{d}/summary.md'):
        print(d, [l.split('|')[3].strip() for l in open(f'/home/cs769_dhruv/runs/{d}/summary.md') if l.startswith('| swe')])
P
