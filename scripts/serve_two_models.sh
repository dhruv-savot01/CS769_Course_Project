#!/bin/bash
# Serve base Qwen3.5-4B and RL v8 update 5 side by side on this node for the heldout_ml_v1 OpenHands run (2026-11-20).
# Same vLLM version and arguments as configs/test_v2_evalscope.json. Each model gets its own proxy, reachable from other nodes:
#   base: GPUs 1-4, proxy :18200     rl-v8-u5: GPUs 5-7, proxy :18300
# Runs until <run dir>/STOP_SERVING exists.
#   scripts/serve_two_models.sh <run dir>
set -u
RUN=$1; [ -e $1/STOP_SERVING ] && { echo "STOP_SERVING present; not serving"; exit 0; }; R=/fsx/dhruv.savot/CS769_Course_Project; LOGS=$RUN/serve_logs; mkdir -p $LOGS
VLLM=/fsx/dhruv.savot/envs/vllm/bin/vllm; PY=/fsx/dhruv.savot/envs/vllm/bin/python
export VLLM_USE_FLASHINFER_SAMPLER=0 PATH=$(dirname $VLLM):$PATH
pids=()
serve() {  # <model path> <proxy port> <gpu>...
  local model=$1 proxy=$2; shift 2; local ports=()
  for g in "$@"; do
    local port=$((proxy + 10 + g))
    CUDA_VISIBLE_DEVICES=$g VLLM_CACHE_ROOT=/tmp/vllm-cache-heldout-gpu$g setsid $VLLM serve $model --served-model-name qwen3.5-4b \
      --host 127.0.0.1 --port $port --gpu-memory-utilization 0.9 --max-model-len 262144 --language-model-only \
      --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
      --override-generation-config '{"max_new_tokens":32768}' > $LOGS/vllm-gpu$g.log 2>&1 &
    pids+=($!); ports+=($port)
  done
  setsid $PY $R/evals/lb_proxy.py $proxy "${ports[@]}" > $LOGS/proxy-$proxy.log 2>&1 &
  pids+=($!)
}
serve /fsx/dhruv.savot/CS769_Models/Qwen3.5-4B 18200 1 2 3 4
serve /home/cs769_dhruv/runs/rl-v8/kept/update_5 18300 5 6 7
trap 'kill -- ${pids[@]/#/-} 2>/dev/null; kill ${pids[@]} 2>/dev/null' EXIT
for p in 18211 18212 18213 18214 18315 18316 18317; do
  until curl -sf -m 5 http://127.0.0.1:$p/health >/dev/null; do sleep 10; done
done
echo "$(date -u '+%F %T') both models serving on $(hostname)" | tee $RUN/SERVING
until [ -e $RUN/STOP_SERVING ]; do sleep 30; done
rm -f $RUN/SERVING
