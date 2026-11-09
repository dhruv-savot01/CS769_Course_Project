#!/bin/bash
# Build SWE-smith sandbox images and check each task's grader with its own fix. Needs no GPUs, but Slurm hands out whole nodes.
#   OUT=/path/to/results.jsonl sbatch -w <node> scripts/check_smith.sbatch
#SBATCH --job-name=cs769-check-smith
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=256G
#SBATCH --time=8:00:00
#SBATCH --output=/fsx/dhruv.savot/CS769_Runs/logs/check-smith-%j.log
exec /fsx/dhruv.savot/envs/cs769-smith/bin/python /fsx/dhruv.savot/CS769_Course_Project/evals/check_smith.py \
  --dataset "${DATASET:-/fsx/dhruv.savot/CS769_Datasets/validation/swe_smith_v1}" --out "$OUT"
