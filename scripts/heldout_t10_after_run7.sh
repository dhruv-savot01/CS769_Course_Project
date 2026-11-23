#!/bin/bash
# heldout_ml_v1 at T 1.0 for base, then for the final model (RL v8 u5), after test run #7 finishes (2026-11-23).
# Serving node: job 123504 (ip-10-0-228-21); sandboxes: holder job 123511 (ip-10-0-129-167). Never more than these 2 nodes.
# Serving is switched by ending only our own serving step (its STOP file), never the job's batch script.
#   nohup scripts/heldout_t10_after_run7.sh > /fsx/dhruv.savot/CS769_Runs/logs/heldout_t10.log 2>&1 &
set -u
R=/fsx/dhruv.savot/CS769_Course_Project; H=/home/cs769_dhruv/runs; PY=/fsx/dhruv.savot/envs/cs769-eval/bin/python
SERVE=123504; SAND=123511; URL=http://10.0.228.21:18100/v1; CFG=$R/configs/heldout_ml_v1_t10.json
BASE=/fsx/dhruv.savot/CS769_Models/Qwen3.5-4B; FINAL=$H/rl-v8/kept/update_5
log() { echo "$(date -u '+%F %T') $*"; }

until [ -e $H/test-v5-rl-v8-update_5-t10/DONE ]; do
  grep -q 'test run 7 stopped' /fsx/dhruv.savot/CS769_Runs/logs/test7.log && { log "run 7 stopped with crashed jobs; held-out runs not started"; exit 1; }
  sleep 120
done
log "test run 7 done"

serve() {  # $1 model path, $2 stop file
  for f in $H/final-STOP_SERVING $H/heldout-*-STOP_SERVING; do touch $f; done   # end any serving step we started
  # wait until every GPU has released its memory (a fixed 60 s was not enough on 2026-11-23)
  until [ "$(srun --overlap --jobid $SERVE -N1 -n1 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)" = 0 ]; do sleep 20; done
  rm -f $2
  nohup srun --overlap --jobid $SERVE -N1 -n1 bash -c "MODEL=$1 STOP=$2 bash $R/scripts/serve_model.sbatch" >> /fsx/dhruv.savot/CS769_Runs/logs/serve-heldout-$SERVE.log 2>&1 &
  until curl -sf -m 10 $URL/models | grep -q "\"root\":\"$1\""; do
    tail -1 /fsx/dhruv.savot/CS769_Runs/logs/serve-heldout-$SERVE.log | grep -q "not starting" && { log "serving $1 refused to start"; exit 1; }
    sleep 20; done
  log "serving $1"
}

clean() {  # our own leftovers on the sandbox node: labelled containers, and images this run pulled that no container uses
  srun --overlap --jobid $SAND -N1 -n1 bash -c "docker ps -a --filter label=cs769.runner -q | xargs -r docker rm -f >/dev/null; \
    cat $1/nodes/*/pulled_images.txt 2>/dev/null | sort -u | xargs -r docker rmi >/dev/null 2>&1; df -BG --output=avail /opt/sagemaker/docker/data-root | tail -1"
}

run() {  # $1 name, $2 model path
  RUN=$H/heldout-ml-v1-t10-$1
  for try in 1 2 3 4 5; do
    log "$1: attempt $try, Docker free $(clean $RUN)"
    srun --overlap --jobid $SAND -N1 -n1 bash -c "export HF_HOME=/fsx/dhruv.savot/.cache/huggingface SWE_IMAGE_DATASET=/fsx/dhruv.savot/CS769_Datasets/test/heldout_ml_v1/evalscope; cd $R; \
      $PY evals/baseline.py --config $CFG --run-dir $RUN --suites swe_image --ids '' --model-url $URL --model-path $2 --retry-crashed"
    $PY $R/evals/summarize.py --run-dir $RUN --config $CFG --suites swe_image --ids "" > $RUN/summary.md
    cat $RUN/summary.md
    grep -q "'crashed'" $RUN/summary.md || { touch $RUN/DONE; log "$1 done"; return 0; }
  done
  log "$1 still has crashed jobs after 5 attempts"
}

serve $BASE $H/heldout-base-STOP_SERVING; run base $BASE
serve $FINAL $H/heldout-final-STOP_SERVING; run rl-v8-u5 $FINAL
log "held-out T 1.0 runs finished"
