#!/bin/bash
# Smoke test: serve base Qwen3.5-4B on one GPU and run both harnesses in parallel on a few
# SWE-Gym tasks, sharing one copy of each task image.
#   sbatch scripts/smoke.sbatch
#SBATCH --job-name=cs769-smoke
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/fsx/dhruv.savot/CS769_Runs/logs/smoke-%j.log
set -uo pipefail

REPO=/fsx/dhruv.savot/CS769_Course_Project
OUT=/fsx/dhruv.savot/CS769_Runs/smoke-$SLURM_JOB_ID
MODEL_PATH=/fsx/dhruv.savot/CS769_Models/Qwen3.5-4B
PYTHON=/fsx/dhruv.savot/envs/cs769-eval/bin/python
IDS=${IDS:-getmoto__moto-7365,getmoto__moto-5752,python__mypy-11567}
NAME=qwen3.5-4b
PORT=18100
mkdir -p "$OUT"
export HF_HOME=/fsx/dhruv.savot/.cache/huggingface
export PATH=/fsx/dhruv.savot/envs/vllm/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0

DOCKER_ROOT=$(docker info -f '{{.DockerRootDir}}')
FREE_GB=$(df -BG --output=avail "$DOCKER_ROOT" | tail -1 | tr -dc 0-9)
echo "$(date) node $(hostname), GPU $CUDA_VISIBLE_DEVICES, Docker free ${FREE_GB}G"
[ "$FREE_GB" -ge 50 ] || { echo "Not enough Docker disk on this node"; exit 1; }

# Pull each image once; both harnesses share it. Only images this job added get removed.
PULLED=()
for ID in ${IDS//,/ }; do
  IMAGE="xingyaoww/sweb.eval.x86_64.${ID/__/_s_}:latest"
  docker image inspect "$IMAGE" >/dev/null 2>&1 || PULLED+=("$IMAGE")
  docker pull -q "$IMAGE" || { echo "pull failed: $IMAGE"; exit 1; }
done
cleanup() {
  kill "${VLLM_PID:-}" 2>/dev/null
  [ ${#PULLED[@]} -gt 0 ] && docker rmi "${PULLED[@]}" >/dev/null 2>&1
}
trap cleanup EXIT

echo "$(date) checking the grader with reference patches"
"$PYTHON" "$REPO/evals/run_eval.py" check-grader --ids "$IDS" | tee "$OUT/grader_check.jsonl"
GRADER_OK=${PIPESTATUS[0]}
[ "$GRADER_OK" = 0 ] || { echo "Grader check failed, not running the model"; exit 1; }

vllm serve "$MODEL_PATH" --served-model-name "$NAME" --host 0.0.0.0 --port "$PORT" \
  --tensor-parallel-size 1 --max-model-len 262144 --language-model-only \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --override-generation-config '{"max_new_tokens":32768}' > "$OUT/vllm.log" 2>&1 &
VLLM_PID=$!
until curl -sf "localhost:$PORT/health" >/dev/null; do
  kill -0 "$VLLM_PID" 2>/dev/null || { echo "vLLM exited, see $OUT/vllm.log"; exit 1; }
  sleep 10
done
echo "$(date) vLLM is up"

for HARNESS in native opencode; do
  "$PYTHON" "$REPO/evals/run_eval.py" run --harness "$HARNESS" --ids "$IDS" --out "$OUT/$HARNESS" \
    --api-url "http://localhost:$PORT/v1" --model "$NAME" > "$OUT/$HARNESS.log" 2>&1 &
  PIDS+=($!)
  echo "$(date) started $HARNESS (pid $!)"
done
for PID in "${PIDS[@]}"; do wait "$PID"; echo "$(date) pid $PID exited with $?"; done
echo "$(date) done: $OUT"
