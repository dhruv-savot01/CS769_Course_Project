#!/bin/bash
# Test run #7: final model (RL v8 u5) at T 1.0 on SWE-bench Verified + Multilingual (all 800), EvalScope, same settings as runs #1/#2/#5.
# Sandboxes in holder job 123511 on ip-10-0-129-167, final model served by job 123504 on ip-10-0-228-21.
#   nohup scripts/test_base_t10.sh > /fsx/dhruv.savot/CS769_Runs/logs/test6.log 2>&1 &
set -u
R=/fsx/dhruv.savot/CS769_Course_Project; PY=/fsx/dhruv.savot/envs/cs769-eval/bin/python
RUN=/home/cs769_dhruv/runs/test-v5-rl-v8-update_5-t10; CFG=$R/configs/test_v5_final_t10.json; URL=${URL:-http://10.0.228.21:18100/v1}
srun --overlap --jobid ${JOB:-123511} -N1 -n1 bash -c "export HF_HOME=/fsx/dhruv.savot/.cache/huggingface; cd $R; \
  $PY evals/baseline.py --config $CFG --run-dir $RUN --suites verified,multilingual --ids '' --model-url $URL --model-path '' --retry-crashed"
echo "$(date -u '+%F %T') baseline.py exited $?"
$PY $R/evals/summarize.py --run-dir $RUN --config $CFG --suites verified,multilingual --ids "" > $RUN/summary.md
cat $RUN/summary.md
# Done only when no job is left crashed (a scheduler stop, e.g. on low disk, leaves jobs crashed for --retry-crashed).
if grep -q "'crashed'" $RUN/summary.md; then echo "$(date -u '+%F %T') test run 7 stopped with crashed jobs; rerun this script"; exit 1; fi
touch $RUN/DONE; echo "$(date -u '+%F %T') test run 7 done"
