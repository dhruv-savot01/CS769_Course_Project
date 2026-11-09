#!/bin/bash
# Check task graders. Needs no GPUs, but Slurm hands out whole nodes.
#   IDS=/path/to/list OUT=/path/to/results.jsonl sbatch -w <node> scripts/check_tasks.sbatch
#SBATCH --job-name=cs769-check
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=256G
#SBATCH --time=6:00:00
#SBATCH --output=/fsx/dhruv.savot/CS769_Runs/logs/check-%j.log
export HF_HOME=/fsx/dhruv.savot/.cache/huggingface HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
exec /fsx/dhruv.savot/envs/cs769-eval/bin/python /fsx/dhruv.savot/CS769_Course_Project/evals/check_tasks.py --ids "$IDS" --out "$OUT"
