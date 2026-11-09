#!/bin/bash
# Keep up to MAX_NODES nodes working: submit holder jobs (scripts/node_worker.sbatch) whenever we hold fewer, and
# resubmit elsewhere any that find someone else's processes on their GPUs. Stops when the queue's STOP file exists.
#   MAX_NODES=6 scripts/holders.sh
set -u
cd "$(dirname "$0")/.."
source scripts/busy_nodes.sh
max=${MAX_NODES:-6}
declare -A watched
while [ ! -e /home/cs769_dhruv/runs/workqueue/STOP ]; do
  for j in "${!watched[@]}"; do
    squeue -h -j "$j" 2>/dev/null | grep -q . && continue
    sleep 15
    log=/fsx/dhruv.savot/CS769_Runs/logs/worker-$j.log; node=$(sacct -j "$j" -X -n -o NodeList | tr -d ' ')
    if [ ! -s "$log" ] || grep -q -E "GPUs already in use|free for Docker on" "$log"; then echo "$(date -u +%T) $node refused job $j"; busy_add "$node"; fi
    unset "watched[$j]"
  done
  held=$(squeue -u "$USER" -h -t R,PD -o '%i %r' | grep -vc JobHeldUser)
  pending_work=$(ls /home/cs769_dhruv/runs/workqueue/pending/*.json 2>/dev/null | wc -l)
  if [ "$held" -lt "$max" ] && [ "$pending_work" -gt 0 ]; then
    j=$(sbatch --parsable --exclude="$(busy_exclude ip-10-0-176-117,ip-10-0-131-135)" scripts/node_worker.sbatch)
    watched[$j]=1; echo "$(date -u +%T) submitted holder $j (held $held, pending work $pending_work)"
  fi
  sleep 60
done
