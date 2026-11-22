#!/bin/bash
# Rescore test runs #1, #2 and #5 (EvalScope) with the official swebench 4.1.0 harness. No model runs, no GPUs used.
#   sbatch -w <node> scripts/official_rescore.sbatch
#SBATCH --job-name=cs769-rescore
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=512G
#SBATCH --time=24:00:00
#SBATCH --output=/fsx/dhruv.savot/CS769_Runs/logs/rescore-%j.log
set -uo pipefail
export HF_HOME=/fsx/dhruv.savot/.cache/huggingface
echo "$(hostname) Docker free $(df -BG --output=avail /opt/sagemaker/docker/data-root | tail -1)"
exec /fsx/dhruv.savot/envs/cs769-eval/bin/python -u /fsx/dhruv.savot/CS769_Course_Project/evals/official_rescore.py \
  --out ${OUT:-/home/cs769_dhruv/runs/official-rescore-v1} --workers ${WORKERS:-48} --chunk ${CHUNK:-32} \
  --run base=/fsx/dhruv.savot/CS769_Runs/baseline-v1 \
  --run rl-v7-u25=/home/cs769_dhruv/runs/test-v2-rl-v7-update_25 \
  --run rl-v8-u5=/home/cs769_dhruv/runs/test-v3-rl-v8-update_5
