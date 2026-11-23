# Test-suite runs

Every run on a SWE-bench test suite is logged here and counts toward one team-wide total.

| # | Date | Run ID | Model | Suites | Harnesses | Limits | Purpose | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026-11-02 | `baseline-v1` | Base Qwen3.5-4B (`851bf6e`) | Verified, Multilingual | EvalScope, OpenHands | 250 steps, 2 hours per job, 30 minutes per EvalScope command, 16 GB and 4 CPUs per EvalScope container | Base-model baseline | Finished 2026-11-03, see `baseline.md` |
| 2 | 2026-11-16 | `test-v2-rl-v7-update_25` | RL v7 update 25 (`rl-v7/kept/update_25`), chosen on validation before this run (Dhruv 2026-11-16) | Verified, Multilingual | EvalScope | Same as run 1's EvalScope track: 250 steps, 2 hours per job, 30 minutes per command, 16 GB and 4 CPUs per container, sampling 0.6/0.95/20 (`configs/test_v2_evalscope.json` = `baseline.json` + EvalScope only) | First trained-model test result | Finished 2026-11-18 02:48 UTC: Verified 259/500 (51.8%), Multilingual 110/300 (36.7%); see notes below |
| 3 | 2026-11-18 | `promax-v1-base` | Base Qwen3.5-4B (`851bf6e`) | SWE-Bench ProMax (170 tasks, HF `swe-bench-promax/SWE-Bench-ProMax@014a411`) | EvalScope | Same as run 2 (`configs/test_promax_v1.json` = `test_v2_evalscope.json` with the ProMax suite) | Held-out generality check, Dhruv 2026-11-18: "run base and our best performing model on SWE bench Pro Max" | Finished 2026-11-18: 25/170 (14.7%) |
| 4 | 2026-11-18 | `promax-v1-rl-v7-update_25` | RL v7 update 25 | SWE-Bench ProMax, as run 3 | EvalScope | As run 3 | As run 3 | Finished 2026-11-18: 28/170 (16.5%) |
| 5 | 2026-11-20 | `test-v3-rl-v8-update_5` | RL v8 update 5 (`rl-v8/kept/update_5`), chosen by Dhruv 2026-11-20 ~09:30 UTC as the final model on validation (50-task sets: Python 55/150 vs update 25 54/150, non-Python 69/150 vs 61/150; RL v10 update 10 was 47/150 and 60/150) | Verified, Multilingual | EvalScope | Same as run 2: 250 steps, 2 hours per job, 30 minutes per command, 16 GB and 4 CPUs per container, sampling 0.6/0.95/20 (`configs/test_v2_evalscope.json`; on ip-10-0-232-187 its copy served on GPUs 1-7, `test_v2_evalscope_gpus1to7.json`) | Final-model test result | Finished 2026-11-20 ~16:40 UTC: Verified 273/500 (54.6%), Multilingual 113/300 (37.7%); see notes below |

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

## Difficulty buckets from base's run (2026-11-16, for reporting only)

At Dhruv's request, the test-suite tasks are bucketed by how long base Qwen3.5-4B took to solve them in run 1, EvalScope track. The list is `results/test_difficulty_base_v1.csv`.
- **Easy:** base solved it at or under the suite's median solve time (Verified 6.8 min, Multilingual 8.1 min).
- **Medium:** base solved it, but slower than that.
- **Hard:** base didn't solve it.

| Suite | Easy | Medium | Hard |
|---|---:|---:|---:|
| Verified | 84 | 80 | 336 |
| Multilingual | 24 | 22 | 254 |

The buckets come from one base run, so solve times are noisy. They split a later test run's result by difficulty, and nothing else. Like any test-suite data, they must not feed training, the curriculum, checkpoint choice or prompts.

Run #2 note (2026-11-17 21:37 UTC): after ip-10-0-233-1 was lost (Docker hung; job 95518 failed 16:04 UTC), the same run resumed on ip-10-0-229-50 at ~19:19 UTC and stopped at 19:29 UTC on the early-stop rule: 14 of its first 40 jobs crashed in ~10 s with docker `ImageNotFound` inside EvalScope's `images.list()` (an image deleted between listing and inspecting, while the finished screening run on that node was removing its own images). Requeued in the same run directory with `--retry-crashed` (crashed records kept in `<run>/crashed`). Still the same test run, not a new one.
Run #2 note (2026-11-17 ~21:55 UTC): the `--retry-crashed` restart stopped again (24/40 crashed, same `ImageNotFound`). Cause: on ip-10-0-229-50 (Docker 29, containerd image store) the run's own removal of finished tasks' images races EvalScope's `images.list()`, which lists image IDs and then inspects each. Fix in `evals/run_evalscope_task.py` (`tolerate_vanishing_images`): the same listing, skipping an image that vanished in between. It changes nothing the agent sees or the grader does. Requeued again in the same run directory with `--retry-crashed`; 64 jobs graded and 0 crashed in the first 20 minutes after it.

**Run #2 result (scored 2026-11-18 02:30 UTC at 797/800 jobs; the 3 unfinished count as failures, final numbers can only go up):** RL v7 update 25, EvalScope, same packages, vLLM 0.30.0, sampling, 250-step limit and sandbox as run 1.

| Suite | Base (run 1) | RL v7 update 25 (run 2) | Gain, paired bootstrap 95% CI | Solved by both / only u25 / only base |
|---|---|---|---|---|
| Verified | 164/500 = 32.8% | 259/500 = 51.8% | +19.0 pts (+14.4 to +23.4) | 137 / 122 / 27 |
| Multilingual | 46/300 = 15.3% | 109/300 = 36.3% | +21.0 pts (+15.3 to +26.7) | 33 / 76 / 13 |

**Run #2 final (finished 2026-11-18 02:48 UTC, all 800 jobs graded, 0 crashed or missing):** Verified 259/500 = 51.8% (95% CI 47.2-56.0), +19.0 pts over base; Multilingual 110/300 = 36.7% (95% CI 31.3-42.3), +21.3 pts over base. Run directory `/home/cs769_dhruv/runs/test-v2-rl-v7-update_25`, summary in its `summary.md`.


**Runs #3-4 notes (SWE-Bench ProMax, 2026-11-18):** a new held-out benchmark (arXiv:2608.09802; 170 refactoring-style tasks from issues created 2025-01 to 2026-01; C 20, C++ 22, Go 23, Java 26, Python 29, Rust 22, TypeScript 28). The agent sees the problem statement only (not ProMax's `hints_text`, which is written from the reference patch). Sandboxes are the task images with future git history removed (`evals/prepare_image.sh`); grading uses the original image under the official `src/evaluation/test_run.py` rules (`evals/grade_image_task.py` `grade_promax`). A gold/no-fix check of all 170 tasks runs alongside run 3; scores are reported over all 170 and over the tasks whose reference fix passes. 5 ProMax repos are SWE-bench test repos (ruff, caddy, django, hugo, gson; 16 tasks) and 6 appear in our training data (nacos, hbase, pandas, plantuml, cargo, anubis; 16 tasks), so results are also reported without those 16 training-repo tasks.

**Runs #3-4 result (SWE-Bench ProMax, finished 2026-11-18 15:26 UTC; 168 graded and 2 crashed each, crashes counted as failures):** base 25/170 = 14.7%, RL v7 update 25 28/170 = 16.5%: +1.8 pts, paired bootstrap 95% CI −2.4 to +5.9 (solved by both 20, only update 25 8, only base 5). Without the 16 tasks from repos in our training data: 23 vs 27 of 154. Behaviour changed far more than the score: runs at the 250-step limit 38 → 6, empty patches 43 → 7, turns without a tool call 97 → 1, median steps 127 → 114; the extra submissions are mostly wrong fixes (tests fail or patch doesn't apply: 102 → 135). By language (base / update 25): C 7/8, C++ 6/8, Python 6/8, Java 0/1, Go 1/1, Rust 4/2, TypeScript 1/0. By files in the reference fix: 1-2 files 6/4 (27 tasks), 3-5 6/6 (43), 6-10 8/9 (45), 11+ 5/9 (55). Reading: RL's SWE-bench gains came largely from reliability (no loops, always submitting), which carries over to ProMax as behaviour but not as solved tasks; ProMax needs capability the model doesn't have yet. Gold/no-fix grader check: 70 of 74 checked tasks OK (2 C++ tasks pass with no fix, 2 reference fixes fail); 96 tasks still to check.

**Run #5 result (RL v8 update 5, finished 2026-11-20 ~16:40 UTC, all 800 jobs graded, 0 crashed or missing):** same EvalScope settings as runs #1-#2. Run directory `/home/cs769_dhruv/runs/test-v3-rl-v8-update_5`.

| Suite | Base (run 1) | RL v7 update 25 (run 2) | RL v8 update 5 (run 5) | Gain over base, paired 95% CI | Gain over update 25, paired 95% CI |
|---|---|---|---|---|---|
| Verified | 164/500 = 32.8% | 259/500 = 51.8% | 273/500 = 54.6% | +21.8 pts (+17.4 to +26.2); both 145 / only v8u5 128 / only base 19 | +2.8 pts (−1.0 to +6.6); 219 / 54 / 40 |
| Multilingual | 46/300 = 15.3% | 110/300 = 36.7% | 113/300 = 37.7% | +22.3 pts (+17.0 to +27.7); 38 / 75 / 8 | +1.0 pts (−3.7 to +5.7); 87 / 26 / 23 |

Run #5 notes: the first pass stopped itself at ~13:05 UTC on the 30-minute no-request rule after 453 Verified jobs (other users' root processes held the node's CPU above the scheduler's 70% throttle, so it ran no jobs); unfinished jobs only, no graded result was rerun. It resumed with `--retry-crashed` and `configs/test_v2_evalscope_gpus1to7_lowdisk.json` (identical except the startup Docker-space minimum 80 → 40 GB; other users' images hold most of ip-10-0-232-187's Docker disk).

**Run #6 (base Qwen3.5-4B at T 1.0, started 2026-11-23 ~01:00 IST / 2026-11-22 ~19:40 UTC):** Verified + Multilingual, all 800, EvalScope. Why: base at T 1.0 / top-p 0.95 / top-k 20 / no penalty came within ~5 points of RL v7 u25 on both 50-task validation sets (32.7% / 38.0% vs 36.0% / 40.7%), which met the decision rule fixed in report §12.3. Dhruv, 2026-11-23: "first complete the T=1 for the whole 800 tasks because we need too see whether the results are verifiable or not". Config `configs/test_v4_base_t10.json` = `test_v2_evalscope.json` with temperature 0.6 → 1.0 and Docker thresholds only; same unscrubbed images as runs #1/#2/#5. Base served on ip-10-0-228-21 (job 123504), sandboxes on ip-10-0-129-167 (job 123505). Run directory `/home/cs769_dhruv/runs/test-v4-base-t10`. The team-wide total becomes 6 logged test-suite runs.

**Run #6 result (finished 2026-11-23 02:08 UTC, all 800 graded, 0 crashed; three low-disk stops resumed with `--retry-crashed`):** base at T 1.0 Verified 251/500 = 50.2%, Multilingual 103/300 = 34.3%. Final model (run #5) minus base T 1.0, paired 95% CI: Verified +4.4 (+0.6 to +8.4), Multilingual +3.3 (−2.0 to +8.7). Base T 1.0 minus base T 0.6: +17.4 and +19.0. See report §12.3.

**Run #7 (final model RL v8 u5 at T 1.0, started 2026-11-23 ~09:10 IST / ~03:40 UTC):** Verified + Multilingual, all 800, EvalScope. Dhruv, 2026-11-23: "Run v8 update with temperatue 1.0 once to see if the gain translates". Config `configs/test_v5_final_t10.json` = run #6's config with the final model. Final model served on ip-10-0-228-21 (job 123504), sandboxes on ip-10-0-129-167 (job 123511). The official-grader rescore was paused for it and resumes afterwards. Run directory `/home/cs769_dhruv/runs/test-v5-rl-v8-update_5-t10`. The team-wide total becomes 7 logged test-suite runs.

**Held-out `heldout_ml_v1` at T 1.0 (queued 2026-11-23 ~13:30 IST, starts after run #7):** base, then the final model (RL v8 u5), on all 293 tasks. Dhruv, 2026-11-23: "Run the T=1.0 for base on our custom dataset and our best performing model as well". Config `configs/heldout_ml_v1_t10.json` = `heldout_ml_v1_evalscope.json` with temperature 1.0 (slots_max 40 → 32, pacing only). Orchestrated by `scripts/heldout_t10_after_run7.sh`; run dirs `/home/cs769_dhruv/runs/heldout-ml-v1-t10-{base,rl-v8-u5}`. heldout_ml_v1 is our own held-out benchmark, not a SWE-bench test suite, so these are not counted as test-suite runs.

**Run #7 result (finished 2026-11-23 10:27 UTC, all 800 graded, 0 crashed):** final model at T 1.0 Verified 242/500 = 48.4%, Multilingual 87/300 = 29.0%. Paired 95% CI: vs itself at T 0.6 −6.2 (−9.8 to −2.6) and −8.7 (−13.3 to −4.0); vs base at T 1.0 −1.8 (−5.8 to +2.2) and −5.3 (−10.7 to +0.0). See report §12.3.
