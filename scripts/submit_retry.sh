#!/bin/bash
# Submit an sbatch job, and resubmit it elsewhere when it stops at startup because someone else's processes hold
# that node's GPUs or its Docker disk is full. Nothing of theirs is touched. Done once the job is serving the model, or after 20 tries.
#   MAX_NODES=3 scripts/submit_retry.sh <name> <sbatch script>     (the job's environment is passed through)
set -u
source "$(dirname "$0")/busy_nodes.sh"
name=$1; script=$2; max=${MAX_NODES:-3}
exclude=ip-10-0-176-117,ip-10-0-131-135   # No /fsx mount.
for try in $(seq 1 20); do
  until [ "$(squeue -u "$USER" -h -t R,PD -o '%i %r' | grep -vc JobHeldUser)" -lt "$max" ]; do sleep 60; done
  job=$(sbatch --parsable --job-name="$name" --exclude="$(busy_exclude "$exclude")" "$script") || exit 1
  log=$(scontrol show job "$job" | sed -n 's/.*StdOut=//p')
  echo "$(date -u +%T) try $try: job $job"
  # Wait until it serves, or ends. A log on /fsx can show up late, so look again after it ends.
  while squeue -h -j "$job" | grep -q . && ! grep -q "serving at" "$log" 2>/dev/null; do sleep 15; done
  sleep 20
  node=$(sacct -j "$job" -X -n -o NodeList | tr -d ' ')
  if grep -q "serving at" "$log" 2>/dev/null; then echo "$(date -u +%T) job $job serving on $node"; exit 0; fi
  if grep -q -E "GPUs already in use|only .* GB free for Docker" "$log" 2>/dev/null; then
    echo "$(date -u +%T) $node refused: $(grep -m1 -o -E 'GPUs already in use|only .* GB free for Docker' "$log"); trying another node"
    busy_add "$node"; sleep 30; continue
  fi
  if [ ! -s "$log" ]; then
    echo "$(date -u +%T) $node wrote no log, probably no /fsx mount; trying another node"; busy_add "$node"; continue
  fi
  echo "$(date -u +%T) job $job ended for another reason, see $log"; exit 1
done
echo "gave up after 20 tries"; exit 1
