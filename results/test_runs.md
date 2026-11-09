# Test-suite runs

Every run on a SWE-bench test suite is logged here and counts toward one team-wide total.

| # | Date | Run ID | Model | Suites | Harnesses | Limits | Purpose | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026-11-02 | `baseline-v1` | Base Qwen3.5-4B (`851bf6e`) | Verified, Multilingual | EvalScope, OpenHands | 250 steps, 2 hours per job, 30 minutes per EvalScope command, 16 GB and 4 CPUs per EvalScope container | Base-model baseline | Finished 2026-11-03, see `baseline.md` |

**Run 1 notes:** started at commit `61a4b28`. About 45 minutes in, `grade_patch.py` was changed so OpenHands runs that hit the step limit are recorded as `max_steps` failures rather than crashes. Both count as failures, so scores aren't affected, but it stops them being rerun. At about 2 hours both nodes were restarted with `task_disk_growth_gb` lowered from 10 to 3, a speed setting that only affects how many tasks fit on disk. Jobs in progress were discarded and rerun, and no partial result was used. At about 2.6 hours both nodes were restarted again: concurrent OpenHands image builds were colliding in a shared folder and failing before any model call, so `evals/shims/uv` now gives each build one prebuilt copy of the same pinned source. All jobs recorded as crashed up to then were rerun, with their records kept in `<run>/crashed`. No job with a real result was rerun. At about 3.4 hours both nodes were restarted a third time, after running too many containers at once made them fail health checks before the agent ran. OpenHands starts are now staggered, concurrency is capped lower, and those crashed jobs were rerun the same way. That restart lost a further 30 minutes when the serving node's startup disk check failed, so its threshold was lowered to 80 GB. At about 4.3 hours root cancelled the job on the second node, for reasons not yet known. It was resubmitted with its own model servers, since its GPUs had become free. The cancellations were a new cluster reservation taking `ip-10-0-245-222`, so at about 4.8 hours the second node moved to `ip-10-0-228-213`. At about 7.5 hours two more nodes were added at the team's request, to finish sooner: ip-10-0-176-51 with its own model servers, and ip-10-0-224-46 as a sandbox-only node using ip-10-0-158-61's servers. After the main pass, a sweep reran jobs recorded as crashed, the same way as before. The first sweep job stopped itself when image builds kept the model idle for 30 minutes, so the sweep moved to `configs/baseline_sweep.json`, which differs only in speed settings (fewer concurrent jobs, slower starts, a longer stall limit). During the sweep the 30-minute command watchdog was stopped on all nodes, because it could reach containers it didn't start. It had stopped no commands in this run. Any EvalScope job rerun after that point had only the 2-hour job limit. Two sweep jobs stopped on the early-stop rule because the repeating OpenHands copy errors filled their first 40 jobs, so a final pass ran the remaining jobs with that rule off. It didn't rerun any recorded crash.

## Test subsets, fixed 2026-11-08 before any trained model ran on them

At Dhruv's request, a trained checkpoint gets a first look on subsets of the test suites before the full runs. The subsets
were drawn at random with fixed seeds and committed to before any trained model touched them:

| Subset | File | Tasks | Base (from run 1 above, same harness and limits) |
|---|---|---:|---|
| Verified | `configs/tasks/test_verified_subset50_v1.txt` | 50 | 18/50 (36.0%) |
| Multilingual | `configs/tasks/test_multilingual_subset100_v1.txt` | 100, sampled in proportion to language | 16/100 (16.0%) |

Rules for using them:
- Only a checkpoint chosen in advance on validation runs on them, once. Runs on them count toward the team's test-run total
  and are logged here. They're not for choosing between checkpoints or RL arms.
- At these sizes only large gains are detectable (roughly 12 to 15 points on Verified and 9 to 10 on Multilingual, paired
  against base). A smaller result is inconclusive, not negative. The full suites remain the reported result.
