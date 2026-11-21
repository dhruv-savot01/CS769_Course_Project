#!/bin/bash
# Queue validation scores for every policy an RL run keeps, as soon as it appears: the 50-task Python and 50-task
# non-Python subsets (configs/tasks/*validation50_v1.txt), 3 runs each. Work-queue runners on nodes we already hold
# pick these up (evals/node_worker.py), so scoring never waits behind other people's jobs.
#   ROOT=/home/cs769_dhruv/runs/rl-v3 scripts/score_kept.sh
set -u
cd "$(dirname "$0")/.."
H=/home/cs769_dhruv/runs; Q=$H/workqueue; R=$PWD; PY=/fsx/dhruv.savot/envs/cs769-eval/bin/python
name=$(basename "$ROOT")
queue() {  # <priority> <run dir> <suites> <task list> <policy> <min docker GB>
  local run=$2 ids="@$R/configs/tasks/$4"
  [ -e "$run/.queued" ] && return
  mkdir -p "$run"; touch "$run/.queued"
  cat > "$Q/pending/$1-$(basename "$run").json" <<J
{"argv": ["$PY", "$R/evals/baseline.py", "--config", "$R/configs/validation_6gpu.json", "--run-dir", "$run", "--suites", "$3",
          "--ids", "$ids", "--model-url", "", "--model-path", "$5"],
 "env": {"HF_HOME": "/fsx/dhruv.savot/.cache/huggingface"}, "cwd": "$R", "min_docker_gb": $6, "needs_gpus": false,
 "after": "$PY $R/evals/summarize.py --run-dir $run --config $R/configs/validation_6gpu.json --suites $3 --ids $ids > $run/summary.md"}
J
  echo "$(date -u +%T) queued $(basename "$run")"
}
while true; do
  for policy in $(ls -d "$ROOT"/kept/update_* 2>/dev/null | sort -t_ -k2 -n); do
    u=$(basename "$policy")
    # Validation every EVERY updates (default 25; Dhruv 2026-11-13: "validation after every 25 updates", to keep
    # compute for checkpoints that have moved). Other kept policies stay on disk for later scoring.
    n=${u#update_}; [ $((n % ${EVERY:-25})) -eq 0 ] && [ "$n" -gt 0 ] || continue
    queue 030 "$H/val50-$name-$u" swe_gym swe_gym_validation50_v1.txt "$policy" 40
    queue 031 "$H/val50-nonpy-$name-$u" swe_smith,swe_image nonpython_validation50_v1.txt "$policy" 40
  done
  [ -e "$ROOT/STOP" ] && break
  sleep 120
done
