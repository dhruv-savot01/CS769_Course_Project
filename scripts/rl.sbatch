#!/bin/bash
# One node of the RL loop, by ROLE. All share ROOT, and all need the same node list.
#   ROLE=serve   ROOT=... POOL=... NODES=a,b START_POLICY=... sbatch -w a scripts/rl.sbatch   # coordinator: serves and runs sandboxes
#   ROLE=learner ROOT=... sbatch -w c scripts/rl.sbatch                                         # GPUs for the learner step
#   ROLE=worker  ROOT=... sbatch -w b scripts/rl.sbatch                                         # another rollout node: serves and runs sandboxes
#SBATCH --job-name=cs769-rl
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=1T
#SBATCH --time=96:00:00
#SBATCH --output=/fsx/dhruv.savot/CS769_Runs/logs/rl-%j.log
set -uo pipefail
REPO=/fsx/dhruv.savot/CS769_Course_Project
export HF_HOME=/fsx/dhruv.savot/.cache/huggingface
mkdir -p "$ROOT"
export SWE_SMITH_DATASET=${SWE_SMITH_DATASET:-/fsx/dhruv.savot/CS769_Datasets/train/swe_smith_rl_v1}
export SWE_IMAGE_DATASET=${SWE_IMAGE_DATASET:-/fsx/dhruv.savot/CS769_Datasets/train/rebench_rl_v1}
LOOP="/fsx/dhruv.savot/envs/cs769-eval/bin/python $REPO/training/rl_loop.py --root $ROOT --config $REPO/${CONFIG:-configs/rl_v2.json}"
case "$ROLE" in
  serve) exec $LOOP --pool "$POOL" ${NODES:+--nodes "$NODES"} --start-policy "$START_POLICY" ${ARGS:-} ;;
  worker) exec $LOOP --worker ;;
  learner)
    BUSY=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 > 2000')
    if [ -n "$BUSY" ]; then echo "GPUs already in use by someone else, not starting: $BUSY"; exit 3; fi
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    exec /fsx/dhruv.savot/envs/vllm/bin/python -m torch.distributed.run --standalone --nproc-per-node 8 "$REPO/training/trainer.py" \
      --model "${START_POLICY:-/fsx/dhruv.savot/CS769_Models/Qwen3.5-4B}" --data "$ROOT" --out "$ROOT/learner" --learner-dir "$ROOT" --lr 1e-6 --max-tokens 48000 --beta2 0.98 --eps 1e-15 ;;
esac
