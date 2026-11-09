#!/bin/bash
# Keep an RL run's three jobs placed: coordinator (serve), worker, learner. A job that stops at startup because the
# node's GPUs are held by someone else, or it has no /fsx, is resubmitted elsewhere; nothing of theirs is touched.
# Any other ending is a real failure: this script stops and leaves it for a person (or Claude) to look at.
# The learner has nothing to do until rollouts begin, so it's submitted once the first plan exists.
#   ROOT=... POOL=... START_POLICY=... MAX_NODES=6 scripts/launch_rl.sh
set -u
source "$(dirname "$0")/busy_nodes.sh"
max=${MAX_NODES:-6}
exclude=${EXCLUDE:-ip-10-0-176-117,ip-10-0-131-135}
declare -A job
# Jobs already queued can be adopted, so they keep their place in the queue.
[ -n "${WORKER_JOB:-}" ] && job[worker]=$WORKER_JOB
[ -n "${SERVE_JOB:-}" ] && job[serve]=$SERVE_JOB
submit() {  # role
  until [ "$(squeue -u "$USER" -h -t R,PD -o '%i %r' | grep -vc JobHeldUser)" -lt "$max" ]; do sleep 30; done
  job[$1]=$(ROLE=$1 sbatch --parsable --job-name="cs769-rl-$1" --exclude="$(busy_exclude "$exclude")" scripts/rl.sbatch)
  echo "$(date -u +%T) $1: job ${job[$1]}"
}
while true; do
  [ -e "$ROOT/STOP" ] && { echo "$(date -u +%T) STOP found, done"; exit 0; }
  for role in worker serve ${COLOCATE:+} $( [ -z "${COLOCATE:-}" ] && echo learner ); do
    if [ -z "${job[$role]:-}" ]; then
      [ $role = learner ] && [ ! -e "$ROOT/update_${RL_FIRST_UPDATE:-0}/plan.json" ] && continue
      submit $role; continue
    fi
    j=${job[$role]}
    squeue -h -j "$j" 2>/dev/null | grep -q . && continue
    sleep 15  # Logs on /fsx can show up late.
    log=/fsx/dhruv.savot/CS769_Runs/logs/rl-$j.log
    node=$(sacct -j "$j" -X -n -o NodeList | tr -d ' ')
    if [ ! -s "$log" ] || grep -q -E "GPUs already in use|GPUs still in use|free for Docker on" "$log"; then
      echo "$(date -u +%T) $role job $j could not start on $node, resubmitting"; busy_add "$node"; rm -f "$ROOT/nodes/$node"; submit $role
    else
      echo "$(date -u +%T) $role job $j ended on $node: $(sacct -j "$j" -X -n -o State | tr -d ' '). Stopping the launcher."; exit 1
    fi
  done
  sleep 30
done
