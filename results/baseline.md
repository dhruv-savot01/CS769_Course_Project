# Base Qwen3.5-4B baseline

Run `baseline-v1`, finished 2026-11-03. Model revision `851bf6e`. Each job had a 250-step limit and a 2-hour limit. Every task is in the denominator, and crashed jobs count as failures. Intervals are bootstrap 95% over tasks, from one run.

| Suite | Harness | Resolved | Rate | 95% CI | Test failures | Empty patches | Stuck | Out of steps | Crashed |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| Verified | EvalScope | 164/500 | 32.8% | 28.6% to 36.8% | 212 | 124 | n/a | n/a | 0 |
| Multilingual | EvalScope | 46/300 | 15.3% | 11.3% to 19.7% | 174 | 80 | n/a | n/a | 0 |
| Verified | OpenHands | 151/500 | 30.2% | 26.0% to 34.2% | 241 | 3 | 85 | 20 | 0 |
| Multilingual | OpenHands | 62/300 | 20.7% | 16.0% to 25.3% | 153 | 2 | 37 | 5 | 41 |

**EvalScope is the baseline for later gains.** OpenHands is kept for the record, and these numbers aren't a harness comparison: the harnesses differ in tools, prompts, and condenser, and EvalScope grades only what the model submits.

**OpenHands' 41 crashes:** 39 are `cp_testbed_repo` copy errors on Rust tasks, which repeated on rerun, so stock OpenHands can't run them. The other 2 are a failed health check and a failed container start, which weren't rerun.

**Reruns:** jobs that crashed before a final result were rerun, and their records are in `crashed/` in the run directory. No job with a real result was rerun. `results/test_runs.md` logs each restart and setting change, and `nodes/*/manifest.json` records each node's versions.

**Sources of per-task data:** `summary.md` and `per_task.csv` in `/fsx/dhruv.savot/CS769_Runs/baseline-v1`.
