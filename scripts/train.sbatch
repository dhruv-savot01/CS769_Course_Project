#!/bin/bash
# The shared trainer on one whole node.
#   DATA=/path/to/data OUT=/path/to/out sbatch -w <node> scripts/train.sbatch
#   GPUS=0,1,2,3 PORT=29501 ARGS="--max-steps 3" ...      # part of a node, or a smoke test
#SBATCH --job-name=cs769-train
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=1T
#SBATCH --time=48:00:00
#SBATCH --output=/fsx/dhruv.savot/CS769_Runs/logs/train-%j.log
set -uo pipefail
REPO=/fsx/dhruv.savot/CS769_Course_Project
PYTHON=/fsx/dhruv.savot/envs/vllm/bin/python
GPUS=${GPUS:-0,1,2,3,4,5,6,7}
BUSY=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=",$GPUS," 'index(g, ","$1",") && $2 > 2000')
if [ -n "$BUSY" ]; then echo "GPUs already in use by someone else, not starting: $BUSY"; exit 3; fi
mkdir -p "$OUT"
N=$(echo "$GPUS" | tr ',' '\n' | wc -l)
CUDA_VISIBLE_DEVICES=$GPUS PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PYTHON" -m torch.distributed.run --standalone --master-port "${PORT:-29500}" --nproc-per-node "$N" \
  "$REPO/training/trainer.py" --model "${MODEL:-/fsx/dhruv.savot/CS769_Models/Qwen3.5-4B}" --data "$DATA" --out "$OUT" ${ARGS:-}
