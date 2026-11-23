#!/bin/bash
# Final model (RL v8 u5) at T 1.0 on the 50-task Python + non-Python validation sets, 3 runs each (2026-11-23).
# Model served by job 123504 on ip-10-0-228-21; sandboxes in holder job 123511 on ip-10-0-129-167.
set -u
R=/fsx/dhruv.savot/CS769_Course_Project; PY=/fsx/dhruv.savot/envs/cs769-eval/bin/python
RUN=/home/cs769_dhruv/runs/finalcheck-t10-v1; CFG=$R/configs/validation_final_t10.json; URL=${URL:-http://10.0.228.21:18100/v1}
srun --overlap --jobid ${JOB:-123511} -N1 -n1 bash -c "export HF_HOME=/fsx/dhruv.savot/.cache/huggingface; cd $R; \
  $PY evals/baseline.py --config $CFG --run-dir $RUN --suites swe_gym,swe_smith,swe_image --ids @configs/tasks/val50_both_v1.txt --model-url $URL --model-path '' --retry-crashed"
echo "$(date -u '+%F %T') baseline.py exited $?"
$PY $R/evals/summarize.py --run-dir $RUN --config $CFG --suites swe_gym --ids @$R/configs/tasks/swe_gym_validation50_v1.txt > $RUN/summary_python.md; cp $RUN/per_task.csv $RUN/per_task_python.csv
$PY $R/evals/summarize.py --run-dir $RUN --config $CFG --suites swe_smith,swe_image --ids @$R/configs/tasks/nonpython_validation50_v1.txt > $RUN/summary_nonpython.md; cp $RUN/per_task.csv $RUN/per_task_nonpython.csv
cat $RUN/summary_python.md $RUN/summary_nonpython.md
if grep -q "'crashed'" $RUN/summary_python.md $RUN/summary_nonpython.md; then echo "$(date -u '+%F %T') final T1.0 validation stopped with crashed jobs; rerun"; exit 1; fi
touch $RUN/DONE; echo "$(date -u '+%F %T') final T1.0 validation done"
