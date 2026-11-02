#!/bin/bash
# Serving load test on one GPU of a whole node. TRAJECTORIES is a SWE-Gym smoke run directory, never a test-suite run.
#   TRAJECTORIES=/fsx/dhruv.savot/CS769_Runs/smoke3 sbatch scripts/load_test.sbatch
#SBATCH --job-name=cs769-loadtest
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=256G
#SBATCH --time=3:00:00
#SBATCH --output=/fsx/dhruv.savot/CS769_Runs/logs/loadtest-%j.log
set -uo pipefail
REPO=/fsx/dhruv.savot/CS769_Course_Project
/fsx/dhruv.savot/envs/cs769-eval/bin/python "$REPO/evals/load_test.py" --config "$REPO/${CONFIG:-configs/baseline.json}" \
  --trajectories "$TRAJECTORIES" --out "$REPO/results/load_test.json" \
  --logs "/fsx/dhruv.savot/CS769_Runs/loadtest-$SLURM_JOB_ID"
