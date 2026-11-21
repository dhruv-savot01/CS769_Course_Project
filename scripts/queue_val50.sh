#!/bin/bash
# Queue the 50-task Python and non-Python validation scores (3 runs each) for one policy.
#   scripts/queue_val50.sh <name> <policy dir> [priority prefix, default 030]
set -eu
cd "$(dirname "$0")/.."
H=/home/cs769_dhruv/runs; Q=$H/workqueue; R=$PWD; PY=/fsx/dhruv.savot/envs/cs769-eval/bin/python
name=$1; policy=$2; pri=${3:-030}
item() {  # <priority> <run dir> <suites> <task list> <min docker GB>
  local run=$2 ids="@$R/configs/tasks/$4"
  [ -e "$run/.queued" ] && return
  mkdir -p "$run"; touch "$run/.queued"
  cat > "$Q/pending/$1-$(basename "$run").json" <<J
{"argv": ["$PY", "$R/evals/baseline.py", "--config", "$R/configs/validation.json", "--run-dir", "$run", "--suites", "$3",
          "--ids", "$ids", "--model-url", "", "--model-path", "$policy"],
 "env": {"HF_HOME": "/fsx/dhruv.savot/.cache/huggingface"}, "cwd": "$R", "min_docker_gb": $5, "retries": 2,
 "after": "$PY $R/evals/summarize.py --run-dir $run --config $R/configs/validation.json --suites $3 --ids $ids > $run/summary.md"}
J
  echo "$(date -u +%T) queued $(basename "$run")"
}
item $pri "$H/val50-$name" swe_gym swe_gym_validation50_v1.txt 40
item $(printf %03d $((10#$pri + 1))) "$H/val50-nonpy-$name" swe_smith,swe_image nonpython_validation50_v1.txt 40
