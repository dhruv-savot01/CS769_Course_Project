#!/bin/bash
# One Docker node runs both 2026-11-22 follow-ups: the official-grader rescore (CPU) in the background and the
# base sampling check's sandboxes against a model served elsewhere (scripts/serve_model.sbatch).
#   MODEL_URL=http://<serving node>:18100/v1 STOP=<file> sbatch -w <node> scripts/followup_sandbox_node.sbatch
#SBATCH --job-name=cs769-followup
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=1T
#SBATCH --time=24:00:00
#SBATCH --output=/fsx/dhruv.savot/CS769_Runs/logs/followup-%j.log
set -u
R=/fsx/dhruv.savot/CS769_Course_Project
CHUNK=${CHUNK:-16} WORKERS=${WORKERS:-24} bash $R/scripts/official_rescore.sbatch > /fsx/dhruv.savot/CS769_Runs/logs/rescore-$SLURM_JOB_ID.log 2>&1 &
RESCORE=$!
MODEL_URL=$MODEL_URL bash $R/scripts/base_sampling_check.sbatch > /fsx/dhruv.savot/CS769_Runs/logs/basecheck-$SLURM_JOB_ID.log 2>&1
touch "$STOP"   # the serving node can stop
wait $RESCORE
