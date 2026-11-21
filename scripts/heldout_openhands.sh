#!/bin/bash
# heldout_ml_v1 in stock OpenHands (2026-11-20): base Qwen3.5-4B vs RL v8 update 5, sandboxes on this node, models served on
# $MODEL_HOST by scripts/serve_two_models.sh (base :18200, rl-v8-u5 :18300).
# Batches = one language of one dataset. Per batch: both models' inference (same tasks, same time), both graded by the
# dataset's own grader, then the batch's images removed (all pulled or built by this run). Two batches run at once.
#   scripts/heldout_openhands.sh <run dir>
set -u
RUN=$1; MODEL_HOST=${MODEL_HOST:-10.0.232.187}; WORKERS=${WORKERS:-6}; PARALLEL=${PARALLEL:-3}
OH=/fsx/dhruv.savot/CS769_Harnesses/openhands-benchmarks; R=/fsx/dhruv.savot/CS769_Course_Project
T=/fsx/dhruv.savot/CS769_Datasets/test/heldout_ml_v1/openhands; PRO_HARNESS=/fsx/dhruv.savot/CS769_Harnesses/SWE-bench_Pro-os
export SDK_SHA=43376f1 IMAGE_TAG_PREFIX=43376f1 EXTENSIONS_REF=21c88f56f02c7ebd4c3cac6ad3b7895290637348 BUILDX_BUILDER=default \
  HF_DATASETS_CACHE=/fsx/dhruv.savot/.cache/huggingface/datasets-openhands HF_HOME=/fsx/dhruv.savot/.cache/huggingface \
  CS769_SDIST=/fsx/dhruv.savot/CS769_Runs/baseline-v1/sdist/unknown-0.0.0.tar.gz CS769_REAL_UV=/home/dhruv.savot/.local/bin/uv \
  PATH=$R/evals/shims:$PATH OPENHANDS_SUPPRESS_BANNER=1
mkdir -p $RUN; cd $OH
log() { echo "$(date -u '+%F %T') $*" | tee -a $RUN/progress.log; }

for port in 18200 18300; do
  until curl -sf -m 10 http://$MODEL_HOST:$port/v1/models >/dev/null; do sleep 30; done
done
for m in base:18200 rl-v8-u5:18300; do
  mkdir -p $RUN/${m%%:*}
  cat > $RUN/${m%%:*}/llm.json <<J
{"model": "openai/qwen3.5-4b", "base_url": "http://$MODEL_HOST:${m##*:}/v1", "api_key": "EMPTY", "timeout": 1800, "temperature": 0.6, "top_p": 0.95, "top_k": 20}
J
done
log "models reachable; starting batches"

grade_msb() {  # <output.jsonl> <raw dataset>
  local out=$1 raw=$2 dir; dir=$(dirname $out)
  .venv/bin/python - "$out" "$raw" "$dir/config.json" <<'P'
import json, sys
from benchmarks.multiswebench.scripts.eval.update_multi_swe_bench_config import update_multi_swe_config
out, raw, cfg = sys.argv[1:]
update_multi_swe_config(out, cfg, raw)
c = json.load(open(cfg))
# Grade on the published per-task images this run already pulled, rather than rebuilding them from source.
c.update(force_build=False, need_clone=False)
json.dump(c, open(cfg, 'w'), indent=1)
P
  (cd $dir && $OH/.venv/bin/python -m multi_swe_bench.harness.run_evaluation --config $dir/config.json --mode evaluation > $dir/grade.log 2>&1)
}

grade_pro() {  # <output.jsonl> <dataset>
  local out=$1 data=$2
  .venv/bin/python -m benchmarks.swebenchpro.eval_infer $out --dataset $data --split test --official-harness-dir $PRO_HARNESS \
    --use-local-docker --dockerhub-username jefzda --workers 4 > $(dirname $out)/grade.log 2>&1
}

one_task() {  # <model> <instance id>; uses name kind data raw lang from batch()
  local model=$1 id=$2 o=$RUN/$1/$name/tasks/$2
  [ -n "$(find $o/infer -name output.jsonl -size +0 2>/dev/null | head -1)" ] && return
  rm -rf $o; mkdir -p $o; echo $id > $o/select.txt
  local args=(--split test --select $o/select.txt --workspace docker --max-iterations 250 --num-workers 1 --n-critic-runs 1
              --max-retries 1 --condenser-max-size 240 --condenser-keep-first 2 --output-dir $o/infer)
  # 2 hours per task, the same job limit as the test runs.
  if [ $kind = msb ]; then
    CS769_MSB_RAW=$raw LANGUAGE=$lang timeout 7200 .venv/bin/python $R/evals/openhands_heldout.py msb $RUN/$model/llm.json --dataset $data "${args[@]}" > $o/infer.log 2>&1
  else
    timeout 7200 .venv/bin/python $R/evals/openhands_heldout.py pro $RUN/$model/llm.json --dataset $data "${args[@]}" > $o/infer.log 2>&1
  fi
}
export -f one_task; export RUN R

batch() {  # <name> <msb|pro> <data file> [raw file] [language]
  local name=$1 kind=$2 data=$3 raw=${4:-} lang=${5:-}
  [ -e $RUN/done_$name ] && return
  until [ "$(df -BG --output=avail /opt/sagemaker | tail -1 | tr -dc 0-9)" -gt 90 ]; do sleep 60; done
  log "$name: inference"
  # One OpenHands process per task (as in run 1): several builds inside one process collide on shared folders.
  export name kind data raw lang
  python3 -c "import json; [print(m, json.loads(l)['instance_id']) for l in open('$data') for m in ('base', 'rl-v8-u5')]" \
    | xargs -P $((WORKERS * 2)) -L1 bash -c 'one_task "$@"' _
  log "$name: grading"
  for model in base rl-v8-u5; do
    local merged=$RUN/$model/$name/output.jsonl
    find $RUN/$model/$name/tasks -name output.jsonl -path '*/infer/*' -exec cat {} + > $merged 2>/dev/null
    log "$name $model: $(wc -l < $merged) of $(wc -l < $data) tasks have output"
    [ -s $merged ] || continue
    if [ $kind = msb ]; then grade_msb $merged $raw; else grade_pro $merged $data; fi
  done
  # Remove this batch's images: the task images it pulled and the OpenHands images built on them.
  if [ $kind = msb ]; then
    python3 -c "import json; [print(f\"mswebench/{r['org']}_m_{r['repo']}:pr-{r['number']}\".lower()) for r in map(json.loads, open('$raw'))]" > $RUN/images_$name.txt
  else
    python3 -c "import json; [print('docker.io/jefzda/sweap-images:'+json.loads(l)['dockerhub_tag']) for l in open('$data')]" > $RUN/images_$name.txt
  fi
  for img in $(cat $RUN/images_$name.txt); do
    tag=${img##*:}; repo=${img%%:*}; slug=${repo##*/}
    { echo "$img"; docker images --format '{{.Repository}}:{{.Tag}}' | grep '^ghcr.io/openhands/eval-agent-server:' | grep -F -- "$slug" | grep -F -- "$tag"; } \
      | xargs -r docker rmi -f >/dev/null 2>&1
  done
  touch $RUN/done_$name; log "$name: done"
}

jobs_list=(
  "msb_go msb $T/msb_go.json $T/msb_go.raw.jsonl go"
  "pro_python pro $T/pro_python.json"
  "msb_java msb $T/msb_java.json $T/msb_java.raw.jsonl java"
  "pro_go pro $T/pro_go.json"
  "msb_ts msb $T/msb_ts.json $T/msb_ts.raw.jsonl ts"
  "pro_js pro $T/pro_js.json"
  "msb_js msb $T/msb_js.json $T/msb_js.raw.jsonl js"
  "msb_rust msb $T/msb_rust.json $T/msb_rust.raw.jsonl rust"
  "msb_c msb $T/msb_c.json $T/msb_c.raw.jsonl c"
  "msb_cpp msb $T/msb_cpp.json $T/msb_cpp.raw.jsonl cpp"
)
for j in "${jobs_list[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge $PARALLEL ]; do sleep 20; done
  batch $j &
  sleep 60
done
wait
log "all batches done"
touch $RUN/ALL_DONE
