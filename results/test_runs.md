# Test-suite runs

Every run on a SWE-bench test suite is logged here and counts toward one team-wide total.

| # | Date | Run ID | Model | Suites | Harnesses | Limits | Purpose | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026-11-02 | `baseline-v1` | Base Qwen3.5-4B (`851bf6e`) | Verified, Multilingual | EvalScope, OpenHands | 250 steps, 2 hours per job, 30 minutes per EvalScope command, 16 GB and 4 CPUs per EvalScope container | Base-model baseline | Launched |

**Run 1 notes:** started at commit `61a4b28`. About 45 minutes in, `grade_patch.py` was changed so OpenHands runs that hit the step limit are recorded as `max_steps` failures rather than crashes. Both count as failures, so scores aren't affected, but it stops them being rerun. At about 2 hours both nodes were restarted with `task_disk_growth_gb` lowered from 10 to 3, a speed setting that only affects how many tasks fit on disk. Jobs in progress were discarded and rerun, and no partial result was used. At about 2.6 hours both nodes were restarted again: concurrent OpenHands image builds were colliding in a shared folder and failing before any model call, so `evals/shims/uv` now gives each build one prebuilt copy of the same pinned source. All jobs recorded as crashed up to then were rerun, with their records kept in `<run>/crashed`. No job with a real result was rerun. At about 3.4 hours both nodes were restarted a third time, after running too many containers at once made them fail health checks before the agent ran. OpenHands starts are now staggered, concurrency is capped lower, and those crashed jobs were rerun the same way. That restart lost a further 30 minutes when the serving node's startup disk check failed, so its threshold was lowered to 80 GB.
