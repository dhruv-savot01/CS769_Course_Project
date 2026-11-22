#!/bin/bash
# Base Qwen3.5-4B on the 50-task Python and non-Python validation sets (3 runs each) under other sampling settings
# (follow-up 2026-11-22: does the gain survive the vendor's anti-repetition setting?). Arms run one after another.
#   sbatch -w <node> scripts/base_sampling_check.sbatch
#   ARMS="vendor_general t10_pp0" is the default; each arm uses configs/validation_<arm>.json.
#SBATCH --job-name=cs769-basecheck
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=1T
#SBATCH --time=24:00:00
#SBATCH --output=/fsx/dhruv.savot/CS769_Runs/logs/basecheck-%j.log
set -uo pipefail
REPO=/fsx/dhruv.savot/CS769_Course_Project; PY=/fsx/dhruv.savot/envs/cs769-eval/bin/python
export HF_HOME=/fsx/dhruv.savot/.cache/huggingface
echo "$(hostname) Docker free $(df -BG --output=avail /opt/sagemaker/docker/data-root | tail -1)"
# A remote server may still be loading; baseline.py treats an unreachable server as dead.
[ -n "${MODEL_URL:-}" ] && until curl -sf -m 10 "$MODEL_URL/models" >/dev/null; do sleep 20; done
for arm in ${ARMS:-vendor_general t10_pp0}; do
  CFG=$REPO/configs/validation_$arm${CONFIG_SUFFIX:-}.json; RUN=/home/cs769_dhruv/runs/basecheck-$arm-v1   # CONFIG_SUFFIX=_lowdisk: Docker thresholds only
  "$PY" "$REPO/evals/baseline.py" --config "$CFG" --run-dir "$RUN" --suites swe_gym,swe_smith,swe_image \
      --ids @$REPO/configs/tasks/val50_both_v1.txt --model-url "${MODEL_URL:-}" --model-path "" --retry-crashed
  "$PY" "$REPO/evals/summarize.py" --run-dir "$RUN" --config "$CFG" --suites swe_gym --ids @$REPO/configs/tasks/swe_gym_validation50_v1.txt > "$RUN/summary_python.md"
  "$PY" "$REPO/evals/summarize.py" --run-dir "$RUN" --config "$CFG" --suites swe_smith,swe_image --ids @$REPO/configs/tasks/nonpython_validation50_v1.txt > "$RUN/summary_nonpython.md"
  echo "$(date -u +%FT%TZ) arm $arm done"; cat "$RUN/summary_python.md" "$RUN/summary_nonpython.md"
done
