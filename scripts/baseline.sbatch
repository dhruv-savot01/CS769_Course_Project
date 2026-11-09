#!/bin/bash
# Base-model baseline on one whole node.
#   sbatch scripts/baseline.sbatch                                    # both test suites
#   SUITES=swe_gym IDS=a,b,c sbatch scripts/baseline.sbatch           # smoke test, no test-suite tasks
#   RUN_DIR=/path/to/earlier/run sbatch scripts/baseline.sbatch       # resume, or add a node to a running baseline
#   MODEL_PATH=/path/to/checkpoint ...                                 # evaluate a checkpoint
#   RUN_DIR=... MODEL_URL=http://<serving node>:18100/v1 sbatch scripts/baseline.sbatch   # add a node that uses no GPUs of its own
#SBATCH --job-name=cs769-baseline
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=1T
#SBATCH --time=48:00:00
#SBATCH --output=/fsx/dhruv.savot/CS769_Runs/logs/baseline-%j.log
set -uo pipefail

REPO=/fsx/dhruv.savot/CS769_Course_Project
export HF_HOME=/fsx/dhruv.savot/.cache/huggingface
RUN_DIR=${RUN_DIR:-/fsx/dhruv.savot/CS769_Runs/baseline-$SLURM_JOB_ID}
SUITES=${SUITES:-verified,multilingual}
PYTHON=/fsx/dhruv.savot/envs/cs769-eval/bin/python

"$PYTHON" "$REPO/evals/baseline.py" --config "$REPO/${CONFIG:-configs/baseline.json}" --run-dir "$RUN_DIR" --suites "$SUITES" --ids "${IDS:-}" --model-url "${MODEL_URL:-}" --model-path "${MODEL_PATH:-}" ${RETRY_CRASHED:+--retry-crashed}
STATUS=$?
"$PYTHON" "$REPO/evals/summarize.py" --run-dir "$RUN_DIR" --config "$REPO/${CONFIG:-configs/baseline.json}" --suites "$SUITES" --ids "${IDS:-}" | tee "$RUN_DIR/summary.md"
exit $STATUS
