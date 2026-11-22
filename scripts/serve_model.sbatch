#!/bin/bash
# Serve one model on all 8 GPUs of a node that has no usable Docker, for sandbox nodes to use with --model-url.
# Same vLLM version and arguments as configs/validation.json; sampling is set per request by the client.
#   MODEL=/path STOP=/path/to/STOP_SERVING sbatch -w <node> scripts/serve_model.sbatch     # proxy on :18100
#SBATCH --job-name=cs769-serve
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=512G
#SBATCH --time=24:00:00
#SBATCH --output=/fsx/dhruv.savot/CS769_Runs/logs/serve-%j.log
set -u
R=/fsx/dhruv.savot/CS769_Course_Project; VLLM=/fsx/dhruv.savot/envs/vllm/bin/vllm; PY=/fsx/dhruv.savot/envs/vllm/bin/python
MODEL=${MODEL:-/fsx/dhruv.savot/CS769_Models/Qwen3.5-4B}; STOP=${STOP:?set STOP}; LOGS=/fsx/dhruv.savot/CS769_Runs/logs/serve-$SLURM_JOB_ID; mkdir -p $LOGS
BUSY=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)
[ "$BUSY" -gt 0 ] && { echo "$BUSY GPUs busy on $(hostname); not starting"; exit 3; }
export VLLM_USE_FLASHINFER_SAMPLER=0 PATH=$(dirname $VLLM):$PATH
pids=(); ports=()
for g in 0 1 2 3 4 5 6 7; do
  port=$((18110 + g))
  CUDA_VISIBLE_DEVICES=$g VLLM_CACHE_ROOT=/tmp/vllm-cache-serve-gpu$g setsid $VLLM serve $MODEL --served-model-name qwen3.5-4b \
    --host 127.0.0.1 --port $port --gpu-memory-utilization 0.9 --max-model-len 262144 --language-model-only \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --override-generation-config '{"max_new_tokens":32768}' > $LOGS/vllm-gpu$g.log 2>&1 &
  pids+=($!); ports+=($port)
done
setsid $PY $R/evals/lb_proxy.py 18100 "${ports[@]}" > $LOGS/proxy.log 2>&1 &
pids+=($!)
trap 'kill -- ${pids[@]/#/-} 2>/dev/null; kill ${pids[@]} 2>/dev/null' EXIT
for p in "${ports[@]}"; do until curl -sf -m 5 http://127.0.0.1:$p/health >/dev/null; do sleep 10; done; done
echo "$(date -u '+%F %T') serving $MODEL at http://$(hostname -I | awk '{print $1}'):18100/v1"
until [ -e $STOP ]; do sleep 30; done
