# Test-suite runs

Every run on a SWE-bench test suite is logged here and counts toward one team-wide total.

| # | Date | Run ID | Model | Suites | Harnesses | Limits | Purpose | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026-11-02 | `baseline-v1` | Base Qwen3.5-4B (`851bf6e`) | Verified, Multilingual | EvalScope, OpenHands | 250 steps, 2 hours per job, 30 minutes per EvalScope command, 16 GB and 4 CPUs per EvalScope container | Base-model baseline | Launched |

**Run 1 notes:** started at commit `61a4b28`. About 45 minutes in, `grade_patch.py` was changed so OpenHands runs that hit the step limit are recorded as `max_steps` failures rather than crashes. Both count as failures, so scores aren't affected, but it stops them being rerun.
