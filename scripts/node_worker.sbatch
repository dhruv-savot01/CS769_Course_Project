#!/bin/bash
# Hold a node and run queued work on it (evals/node_worker.py), giving it back after 20 minutes with nothing to do.
#   sbatch scripts/node_worker.sbatch
#SBATCH --job-name=cs769-worker
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=1T
#SBATCH --time=96:00:00
#SBATCH --output=/fsx/dhruv.savot/CS769_Runs/logs/worker-%j.log
# ALLOW_BUSY_GPUS (2026-11-18): comma-separated GPU indexes someone else already holds that we accept, e.g. "0" on
# ip-10-0-232-187 (Dhruv: take it and use its 7 free GPUs); the work queued for that node must not use them.
BUSY=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v allow=",${ALLOW_BUSY_GPUS:-}," '$2 > 2000 && index(allow, "," $1 ",") == 0')
if [ -n "$BUSY" ]; then echo "GPUs already in use by someone else, not starting: $BUSY"; exit 3; fi
FREE=$(df -BG --output=avail /opt/sagemaker/docker/data-root | tail -1 | tr -dc 0-9)
if [ "$FREE" -lt ${MIN_DOCKER_GB:-60} ]; then echo "only $FREE GB free for Docker on $(hostname), too little for queued work; not starting"; exit 3; fi
export HF_HOME=/fsx/dhruv.savot/.cache/huggingface
echo "$(hostname): Docker free $(df -BG --output=avail /opt/sagemaker/docker/data-root | tail -1)"
exec /fsx/dhruv.savot/envs/cs769-eval/bin/python /fsx/dhruv.savot/CS769_Course_Project/evals/node_worker.py --queue /home/cs769_dhruv/runs/workqueue
