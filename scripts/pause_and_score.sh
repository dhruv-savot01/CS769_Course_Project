#!/bin/bash
# On one node, interleave RL with validation: every INTERVAL_HOURS, let RL finish its update and stop, score the
# latest kept policy on Python validation, then resume RL from the next update. Both run as work-queue items on the
# node we hold, so nothing new is submitted to Slurm.
#   ROOT=/home/cs769_dhruv/runs/rl-v2 INTERVAL_HOURS=12 scripts/pause_and_score.sh
set -u
cd "$(dirname "$0")/.."
H=/home/cs769_dhruv/runs; Q=$H/workqueue; R=$PWD; PY=/fsx/dhruv.savot/envs/cs769-eval/bin/python
name=$(basename "$ROOT"); interval=$(( ${INTERVAL_HOURS:-12} * 3600 ))
while true; do
  sleep "$interval"
  policy=$(ls -d "$ROOT"/kept/update_* 2>/dev/null | sort -t_ -k3 -n | tail -1)
  [ -z "$policy" ] && continue
  u=$(basename "$policy"); run=$H/val-$name-$u
  coordinator=$(ls "$Q"/running/*-"$name"-coordinator* 2>/dev/null | head -1)
  [ -z "$coordinator" ] && { echo "$(date -u +%T) no running coordinator; skipping"; continue; }
  spec=$(python3 -c "import json,sys;d=json.load(open('$coordinator'));d['env']['RL_FIRST_UPDATE']='auto';[d.pop(k,None) for k in ('returncode','node','seconds')];print(json.dumps(d))")
  if [ ! -e "$run/summary.md" ]; then
    mkdir -p "$run"
    cat > "$Q/pending/100-val-$name-$u.json" <<J
{"argv": ["$PY", "$R/evals/baseline.py", "--config", "$R/configs/validation.json", "--run-dir", "$run", "--suites", "swe_gym",
          "--ids", "@$R/configs/tasks/swe_gym_selection_v1.txt", "--model-url", "", "--model-path", "$policy"],
 "env": {"HF_HOME": "/fsx/dhruv.savot/.cache/huggingface"}, "cwd": "$R", "min_docker_gb": 60,
 "after": "$PY $R/evals/summarize.py --run-dir $run --config $R/configs/validation.json --suites swe_gym --ids @$R/configs/tasks/swe_gym_selection_v1.txt > $run/summary.md"}
J
  fi
  echo "$spec" > "$Q/pending/110-$name-coordinator-resume.json"
  echo "$(date -u +%T) pausing $name to score $policy"
  touch "$ROOT/STOP"
  while [ -e "$coordinator" ]; do sleep 30; done   # The coordinator finishes its update, trains, and exits.
  rm -f "$ROOT/STOP"
  echo "$(date -u +%T) $name stopped; scoring, then resuming"
done
