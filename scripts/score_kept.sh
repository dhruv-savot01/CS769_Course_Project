#!/bin/bash
# Queue a Python-validation score for every policy an RL run keeps, as soon as it appears. Work-queue runners on
# nodes we already hold pick these up (evals/node_worker.py), so scoring never waits behind other people's jobs.
#   ROOT=/home/cs769_dhruv/runs/rl-v2 scripts/score_kept.sh
set -u
cd "$(dirname "$0")/.."
H=/home/cs769_dhruv/runs; Q=$H/workqueue; R=$PWD; PY=/fsx/dhruv.savot/envs/cs769-eval/bin/python
name=$(basename "$ROOT")
while true; do
  for policy in $(ls -d "$ROOT"/kept/update_* 2>/dev/null | sort -t_ -k2 -n); do
    u=$(basename "$policy"); run=$H/val-$name-$u; item=$Q/pending/030-val-$name-$(printf '%05d' ${u#update_}).json
    [ -e "$run/.queued" ] && continue
    mkdir -p "$run"; touch "$run/.queued"
    cat > "$item" <<J
{"argv": ["$PY", "$R/evals/baseline.py", "--config", "$R/configs/validation.json", "--run-dir", "$run", "--suites", "swe_gym",
          "--ids", "@$R/configs/tasks/swe_gym_selection_v1.txt", "--model-url", "", "--model-path", "$policy"],
 "env": {"HF_HOME": "/fsx/dhruv.savot/.cache/huggingface"}, "cwd": "$R", "min_docker_gb": 60,
 "after": "$PY $R/evals/summarize.py --run-dir $run --config $R/configs/validation.json --suites swe_gym --ids @$R/configs/tasks/swe_gym_selection_v1.txt > $run/summary.md"}
J
    echo "$(date -u +%T) queued $policy"
  done
  [ -e "$ROOT/STOP" ] && break
  sleep 120
done
