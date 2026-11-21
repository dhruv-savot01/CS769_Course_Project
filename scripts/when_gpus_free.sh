#!/bin/bash
# Wait until this node's GPUs are usable, then print "export FREE_GPUS=<list>" for eval.
# Usable means all 8 GPUs free, or GPUs 1-7 free (ip-10-0-232-187's GPU 0 is held outside Slurm).
# Other people's processes (root's vLLM) can take GPUs inside our allocations, so a queue item waits here instead of failing.
#   eval "$(scripts/when_gpus_free.sh)"
while true; do
  free=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<2000{print $1}' | paste -sd,)
  case "$free" in
    0,1,2,3,4,5,6,7|1,2,3,4,5,6,7) echo "export FREE_GPUS=$free"; echo "$(date -u '+%F %T') GPUs free on $(hostname): $free" >&2; exit 0 ;;
  esac
  sleep 30
done
