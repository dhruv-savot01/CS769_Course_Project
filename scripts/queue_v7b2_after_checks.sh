#!/bin/bash
# Start RL v7b2 (RL v7 without the teacher term; configs/rl_v7b2.json) only after the 2026-11-22 follow-up checks
# have finished: both base sampling arms and the official-grader rescore of Verified and Multilingual (Dhruv 2026-11-22:
# "queue RL v7b once the checks finish, only after the tests finish on Verified and Multilingual").
# It releases the follow-up nodes first and then takes 2 nodes, so we never hold more than 2.
#   nohup scripts/queue_v7b2_after_checks.sh > /fsx/dhruv.savot/CS769_Runs/logs/queue_v7b2.log 2>&1 &
set -u
R=/fsx/dhruv.savot/CS769_Course_Project; H=/home/cs769_dhruv/runs; LOGS=/fsx/dhruv.savot/CS769_Runs/logs
FOLLOWUP=${FOLLOWUP:-123505}; SERVE=${SERVE:-123504}; ROOT=$H/rl-v7b2
RESCORE=$H/official-rescore-v1/summary.md
log() { echo "$(date -u '+%F %T') $*"; }

# 1. Wait for every check to finish. If the follow-up job ends without all results, stop here and don't start RL.
until [ -s "$RESCORE" ] && grep -q "arm vendor_general done" $LOGS/basecheck2-$FOLLOWUP.log && grep -q "arm t10_pp0 done" $LOGS/basecheck2-$FOLLOWUP.log; do
  if [ -z "$(squeue -h -j $FOLLOWUP 2>/dev/null)" ]; then
    [ -s "$RESCORE" ] && grep -q "arm t10_pp0 done" $LOGS/basecheck2-$FOLLOWUP.log && break
    log "follow-up job $FOLLOWUP ended before all checks finished; not starting RL v7b2"; exit 1
  fi
  sleep 120
done
log "all checks finished"

# 2. Release the follow-up nodes: stop serving (the guard keeps removing STOP until its own file is gone).
rm -f $H/basecheck-GUARD; sleep 2; touch $H/basecheck-STOP_SERVING
until [ -z "$(squeue -h -u $USER -t RUNNING,PENDING,COMPLETING 2>/dev/null)" ]; do sleep 30; done
log "follow-up nodes released"

# 3. Find 2 nodes with 8 free GPUs, at least 150 GB for Docker and /fsx mounted.
probe='[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk "\$1>2000" | wc -l) -eq 0 ] && command -v docker >/dev/null && [ $(df -BG --output=avail /opt/sagemaker/docker/data-root | tail -1 | tr -dc 0-9) -ge 150 ] && [ -d /fsx/dhruv.savot ] && echo OK'
nodes=()
while [ ${#nodes[@]} -lt 2 ]; do
  for n in $(sinfo -p dev -N -h -t idle -o '%N' | sort -u | grep -vE '176-117|228-21'); do
    [[ " ${nodes[*]} " == *" $n "* ]] && continue
    [ "$(timeout 90 srun -p dev -w $n -N1 --exclusive --mem=4G -t 2 bash -c "$probe" 2>/dev/null)" = OK ] && nodes+=($n) && log "usable: $n"
    [ ${#nodes[@]} -ge 2 ] && break
  done
  [ ${#nodes[@]} -lt 2 ] && { log "only ${#nodes[@]} usable nodes (${nodes[*]:-}); retrying in 10 min"; nodes=(); sleep 600; }
done

# 4. Launch exactly as RL v7 was (workqueue/done/004-rl-v7-coordinator.*.json), plus --updates 26 (updates 0-25).
mkdir -p $ROOT; cp $H/rl-v5/pool.txt $ROOT/pool.txt
ENV="ALL,ROOT=$ROOT,CONFIG=configs/rl_v7b2.json,SWE_SMITH_DATASET=/fsx/dhruv.savot/CS769_Datasets/train/swe_smith_rl_v1,SWE_IMAGE_DATASET=/fsx/dhruv.savot/CS769_Datasets/train/image_rl_v2,RL_FIRST_UPDATE=auto"
C=$(sbatch --parsable -w ${nodes[0]} --export="$ENV,ROLE=serve,POOL=$ROOT/pool.txt,START_POLICY=/fsx/dhruv.savot/CS769_Models/Qwen3.5-4B,ARGS=--rollout-nodes 2 --colocate-learner --max-tokens 48000 --max-image-tasks-per-node 90 --updates 26" $R/scripts/rl.sbatch)
W=$(sbatch --parsable -w ${nodes[1]} --export="$ENV,ROLE=worker" $R/scripts/rl.sbatch)
log "RL v7b2 started: coordinator $C on ${nodes[0]}, worker $W on ${nodes[1]}, root $ROOT"
# Keep every policy (rl_loop keeps only every tenth) so update 25 and earlier ones can be validated.
/fsx/dhruv.savot/envs/cs769-eval/bin/python $R/training/rl_stop_at.py --root $ROOT --deadline 1900000000 &
KEEPER=$!
# After update 25 the coordinator ends on --updates 26; STOP releases the worker too.
until [ -d $ROOT/kept/update_25 ]; do
  [ -z "$(squeue -h -j $C 2>/dev/null)" ] && [ ! -d $ROOT/kept/update_25 ] && { log "coordinator $C ended before update 25; see $LOGS/rl-$C.log"; break; }
  sleep 120
done
touch $ROOT/STOP; kill $KEEPER 2>/dev/null
log "RL v7b2 done or stopped; kept policies: $(ls $ROOT/kept 2>/dev/null | tr '\n' ' ')"
