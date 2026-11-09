#!/bin/bash
# Build C, PHP and Ruby sandbox images and check each task's grader with its own fix and with none. Needs no GPUs, but Slurm hands out whole nodes.
#   OUT=/path/to/results.jsonl sbatch -w <node> scripts/check_smith.sbatch
#SBATCH --job-name=cs769-check-image
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=256G
#SBATCH --time=8:00:00
#SBATCH --output=/fsx/dhruv.savot/CS769_Runs/logs/check-image-%j.log
exec /fsx/dhruv.savot/envs/cs769-smith/bin/python /fsx/dhruv.savot/CS769_Course_Project/evals/check_image_tasks.py \
  --dataset "${DATASET:-/fsx/dhruv.savot/CS769_Datasets/validation/image_tasks_v1}" --out "$OUT"
