#!/bin/bash
# Python validation gold/empty check (configs/tasks/swe_gym_selection_v1.txt, 102 tasks; report §4.1 says it was never run).
# Dhruv 2026-11-22: run it after the current experiments. Waits for the official rescore to finish, then runs on the
# sandbox node already held by the follow-up job, so no extra node is taken. Writes DONE whatever the outcome;
# the RL v7b2 gate waits for it before releasing that node.
#   nohup scripts/queue_val_gold_after_rescore.sh > /fsx/dhruv.savot/CS769_Runs/logs/val_gold.log 2>&1 &
set -u
R=/fsx/dhruv.savot/CS769_Course_Project; H=/home/cs769_dhruv/runs; OUT=$H/val-gold-v1; JOB=${JOB:-123505}
mkdir -p $OUT
until [ -s $H/official-rescore-v1/summary.md ] && [ -e $H/test-v4-base-t10/DONE ]; do   # and after test run #6 (Dhruv 2026-11-23: T 1.0 first)
  [ -z "$(squeue -h -j $JOB 2>/dev/null)" ] && { echo "$(date -u '+%F %T') job $JOB ended first; gold check not run"; touch $OUT/DONE; exit 1; }
  sleep 120
done
echo "$(date -u '+%F %T') rescore finished; starting gold check"
srun --overlap --jobid $JOB -N1 -n1 bash -c "export HF_HOME=/fsx/dhruv.savot/.cache/huggingface HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1; \
  /fsx/dhruv.savot/envs/cs769-eval/bin/python $R/evals/check_tasks.py --ids $R/configs/tasks/swe_gym_selection_v1.txt --out $OUT/python.jsonl"
echo "$(date -u '+%F %T') gold check exited $?"; touch $OUT/DONE
