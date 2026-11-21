# Post-training log

Results after the base-model baseline (`results/baseline.md`). Validation only: no test-suite run has used a trained model yet. Every number here links to a run directory under `/home/cs769_dhruv/runs`.

## Validation sets

| Set | Tasks | Languages | Source | Grader check |
|---|---:|---|---|---|
| Python selection (`configs/tasks/swe_gym_selection_v1.txt`) | 102 | Python | SWE-Gym, 6 held-out repos | Real fix passes and empty patch fails on 43 of 44 checked |
| Non-Python (`configs/tasks/nonpython_validation_v1.txt`) | 175 | C++ 24, Go 12, JS 22, Rust 15, Java 12, C 11, PHP 25, Ruby 23, TS 31 | SWE-smith (85), SWE-rebench-V2 and MEnvData-SWE (90) | Each task's own fix resolves it and no fix doesn't |

All validation repos are frozen in `configs/validation_repos.json` and blocked from every training source. Tasks that failed the grader check are left out, listed in `/home/cs769_dhruv/runs/{smith,image}_checks_*.jsonl`.

## Base model on Python validation

Run `val-base-scrubbed`, scrubbed images (no repo history past the task's commit), 3 runs, 250 steps, sampling 0.6 / 0.95 / 20.

| Run | Resolved |
|---|---|
| 1 | 27/102 (26.5%) |
| 2 | 31/102 (30.4%) |
| 3 | 29/102 (28.4%) |
| Mean | 28.4% |

An earlier base run on unscrubbed images (27.5% and 19.6%) isn't comparable, because those images held each repo's future history.

## Base model on non-Python validation

Run `val-base-nonpy-v1`, 175 tasks x 3 runs, same limits and sampling as above: 194 of 525 runs resolved (37.0%).

| Language | Resolved / runs |
|---|---|
| C | 10/33 |
| C++ | 43/72 |
| Go | 15/36 |
| Java | 26/36 |
| JS | 28/66 |
| PHP | 21/75 |
| Rust | 9/45 |
| Ruby | 27/69 |
| TS | 15/93 |

## SFT v1: worse than base

Qwen3.8-27B traces from Open-SWE-Traces, re-rendered into EvalScope's exact prompt and tool format. One epoch, LR 1e-5 constant, traces up to 48k tokens.

| Checkpoint | Traces | Python validation (mean of 3) | Runs hitting 250 steps |
|---|---:|---:|---:|
| Base | | 28.4% | 25% |
| Mixed (resolved and unresolved), final | 2,681 | 15.7% | 49% |
| Mixed, halfway | | 11.1% (34/306) | |
| Resolved only, final | 3,165 | 18.3% (18.6, 18.6, 17.6) | |

The SFT models loop: the median run repeats one command 45 times (base: 4) and submits less (125 of 306 against 207). The training traces don't contain this (median 30 turns, almost no repeats, all submitted). The leading hypothesis is that training only on traces under 48k tokens never showed the model a long run, so it falls apart once a run gets long. Not yet tested.

## RL v1 (stopped)

5 updates on 40 pandas and dask tasks, stopped on 2026-11-05 because its recipe differed from published Qwen3.5-4B runs (`research_notes/Post training avenues for coding agents/qwen35_4b_recipes.md`). No validation score.

## RL v2 arm A (running, binary reward)

Run `/home/cs769_dhruv/runs/rl-v2`, per-update rows in its coordinator logs under `workqueue/logs/003-*`. Resolved of 128 training rollouts (temperature 1.0, 100 steps, so not comparable to validation):

| Update | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Resolved | 55 | 79 | 53 | 52 | 83 | 64 | 89 | 80 | 67 | 76 | 78 | 97 |

No rollout edited test files. The tasks change every update, so these rows are noisy; validation is the measure.

**Lost time, 2026-11-08 to 11-09:** update 12's vLLM startup failed on one GPU (an inductor error with eight replicas compiling into one shared cache). Stopping it left vLLM's engine processes holding memory on every GPU, so both retries failed, and the node then sat idle for about 30 hours. Fixed: one compile cache per replica, stop kills each server's whole process group, retries wait for the GPUs to free, and the queue requeues the RL item on failure (`retries`). Update 11's learner step had no full-precision copy on /home (that copy is refreshed every 5 updates), so the run resumed by redoing update 11 from update 10's state. The first update 11 is kept as `stopped_update_11_*`. Also, only update 0 had been kept for validation until then, because a restart skipped the keep step; every finished policy at a multiple of 5 is now kept.

### Validation (2026-11-09): no gain over base

Same sets, limits and sampling as base (250 steps, 0.6 / 0.95 / 20, 3 runs). Paired bootstrap over tasks against `val-base-scrubbed`.

| Policy | Python validation | Paired gain, 95% CI | Non-Python validation |
|---|---|---|---|
| Base | 87/306 (28.4%) | | 194/525 (37.0%) |
| Update 10 (`val-rl-v2-update_10`, `-nonpy`) | 84/306 (27.5%) | -1.0 pts, -5.2 to 3.3 | 196/525 (37.3%) |
| Update 15 (`val-rl-v2-update_15`) | 77/306 (25.2%) | -3.3 pts, -7.8 to 1.3 | not run |

The runs submit more (empty patches 80 at base, 70 at update 10, 65 at update 15, of 306) and stop sooner (median steps 87-95 at base, 77-88 after), but the extra patches are wrong. Training rollouts show the same: runs with no patch fell from 22 of 128 at update 11 to 0 by update 34, while resolved stayed around 75 of 128 from update 4 to 37. A likely cause is the 100-step training limit against 250 in evaluation: runs that hit the limit score 0, so the policy learns to submit early. Not yet tested. Rollouts touching test files reappeared at updates 15, 31, 32, 36 and 37 (1 to 4 per update), still graded against restored tests.

### Recipe

Changes from v1, following published Qwen3.5-4B runs:
- Pool of screened tasks (solved 1 to 3 of 4 times by base) from SWE-Gym, SWE-smith (Go, Java, JS, Rust, TS, C++) and SWE-rebench-V2 (real issues, same languages plus PHP and C). Tasks retire once always solved, or never solved in three updates running.
- 16 tasks x 8 rollouts per update, temperature 1.0 with no top-p or top-k, 100-step limit, first 40k tokens trained (48k before update 7).
- Binary reward, leave-one-out advantage, token-mean loss, AdamW LR 1e-6 with beta2 0.98 and epsilon 1e-15.
- Images scrubbed of future history.
- Updates 0-6 used two rollout nodes and a separate learner node. From update 7 (2026-11-08, one-node limit), one node serves the policy, rolls out, and trains between rounds, keeping full-precision state in RAM with a copy on /home every 5 updates.
- Arm B (`configs/rl_v2_partial.json`): the same with partial credit for unresolved runs, 0.5 x share of fail-to-pass tests passing x (1 - share of pass-to-pass tests broken).

## RL v3 (starting 2026-11-10)

Arm A stopped after update 38, since validation showed no gain. Arm A's policies at updates 20 to 35 are still queued for validation. V3 starts again from base, with the same pool, rollouts and loss as v2, and two changes (Dhruv, 2026-11-10):
- **Learning rate 3e-6** (v2: 1e-6). V2's training reward stopped rising after update 4, with gradient norms around 0.14 under a clip of 1.0.
- **Adaptive step limit per task.** A task starts at 150 steps. Each time none of its 8 rollouts is solved, its limit rises by 50, up to evaluation's 250. A task counts toward retirement as never solved only once it is at 250. A task nobody solves gives no learning signal, and v2's fixed 100-step limit, against 250 in evaluation, seemed to teach early submission.

Config `configs/rl_v3.json`, run `/home/cs769_dhruv/runs/rl-v3`. Every 5th policy is scored on Python validation by the second node.

## 50-task validation subsets (from 2026-11-10)

Each checkpoint is now scored on 50 Python and 50 non-Python validation tasks, 3 runs each, to score faster (Dhruv, 2026-11-10). The tasks are `configs/tasks/swe_gym_validation50_v1.txt` and `nonpython_validation50_v1.txt`, built by `data/build_validation_subsets.py`: random with seed 769, in proportion to each repo (Python) and each language (non-Python), with no model results used. Base and the earlier checkpoints are rescored from their existing full runs, paired on the same tasks:

| Policy | Python 50 | Gain, 95% CI | Non-Python 50 | Gain, 95% CI |
|---|---|---|---|---|
| Base | 42/150 (28.0%) | | 51/150 (34.0%) | |
| RL v2 update 10 | 45/150 (30.0%) | +2.0, -3.3 to 8.0 | 58/150 (38.7%) | +4.7, -1.3 to 11.3 |
| RL v2 update 15 | 34/150 (22.7%) | -5.3, -12.0 to 0.7 | | |
| RL v2 update 35 (`val50-rl-v2-update_35`) | 37/150 (24.7%), 0 empty patches | | rerunning, see below | |
| RL v3 update 0 (`val50-rl-v3-update_0`) | 41/150 (27.3%) | | not run | |
| RL v3 update 5 (`val50-rl-v3-update_5`) | 41/150 (27.3%), 39 empty patches | | rerunning, see below | |

**Outage, 2026-11-10 23:50 to 11-11 00:45 UTC:** on both of our nodes the serving stack (proxy and vLLM replicas) was stopped as dead within minutes of each other: validation on ip-10-0-139-110 at 23:51 and 23:56, and RL v3 update 9 on ip-10-0-184-219 three times between 00:12 and 00:44. No model error appears in the vLLM logs, so the cause was probably outside our code; not yet found. The queue items used up their retries, both nodes went idle and were given back, and about 11 hours were lost before anyone noticed. Runs that never started were recorded as crashed: 64 of 150 in v2 update 35's non-Python score, and all of v3 update 5's (set aside as `stopped_val50-nonpy-rl-v3-update_5_outage`). Both are requeued. RL v3 resumes from the update 5 learner copy on /home, so updates 6 to 8 are redone (update 8 had only 62 of 128 rollouts before the outage).

The subsets are noisier than the full sets: on the full sets, update 10's gains were -1.0 (Python) and +0.3 (non-Python). A gain on a subset should be confirmed on the full set before a checkpoint is picked for the test subsets.

## RL v4 and RFT v1 (queued 2026-11-11)

V3 stopped at update 8 after the outage and isn't resumed. A research sweep (`research_notes/avenues_2026-11-11.md`) found published Qwen3.5-4B RL runs with large gains, and two likely flaws in our loop: about half of each update's examples were cut at the 40k-token training window, and runs that hit the step limit were trained as plain failures. Both push toward early submission, which is what v2 learned.

- **RL v4** (`configs/rl_v4.json`, run `/home/cs769_dhruv/runs/rl-v4`, from base): v3 plus compact filtering. A run that hit its step limit unresolved, or is longer than 40k tokens, keeps its 0 in its group's leave-one-out baseline but isn't trained on. LR 2e-6. The 40k window stays, because 48k ran out of GPU memory in v2. On v3's update 7 rollouts this leaves out 44 runs (24 at the step limit, 20 too long) and keeps 78 examples: 59 positive, 19 negative.
- **RFT v1** (`data/build_rft.py`, data `/home/cs769_dhruv/runs/rft-v1/data`): supervised training on the base model's own resolved runs from screening and from RL v2/v3 update 0.
  - **Filtering:** of 1,513 resolved runs, 179 read git history, 132 repeat one command 5+ times, 12 touch test files, 2 are on blocklisted tasks, and 250 are over 40k tokens.
  - **Kept:** 592 runs on 336 tasks (at most 2 per task), 5.4M trained tokens.
  - **Training:** 2 epochs, LR 3e-6 with cosine decay.
  - **Scoring:** epoch 2 on both 50-task validation sets.
- **RL v4 change from update 1 (2026-11-11):** update 0 left out 33 runs over 40k tokens, and most of the long runs were resolved (34 of 47 across all 16 tasks). From update 1, a resolved run over 40k tokens trains on its first 40k tokens with its advantage. Only unresolved runs over 40k, or runs at the step limit, are left out. Update 0: 96 of 128 resolved, 6 without a patch, 1 patch touching tests, 74 examples, gradient norm 0.22.
- **Broken grader found (RL v4 update 3, 2026-11-11):** on `unidata__netcdf-c-2075` all 8 rollouts were resolved, one with a patch that only edits `dap4_test/test_thredds.sh`. Its only fail-to-pass "test" is a configure line ("checking command to parse /usr/bin/nm -B output from gcc object"), so its reward doesn't measure a fix. The same holds for `unidata__netcdf-c-2064`, `linuxwacom__libwacom-120` and `bfgroup__b2-259`/`-297` ("configure :PASSED"). All five went into `rl_task_blocklist.txt`, and the three in the pool came out of `rl-v4/pool.txt` (backup `pool.txt.bak-20261111`). RFT v1's data was rebuilt without them: one netcdf-c-2064 run had been in it. It gave no training signal: all 8 rollouts had the same reward, and the task retires automatically once always solved.
- **RL v4 run length and curriculum (Dhruv, 2026-11-11: "we'll go to about 50 updates"):**
  - Over updates 0-10, the policy solved about 73% of training rollouts. Of 176 task groups, 52 were solved by all 8 rollouts and 5 by none, so neither gave signal. In update 5, only 6 of 16 tasks gave a gradient.
  - From update 12 the pool is only tasks base solved 1 or 2 times out of 4 in screening: 165 tasks, 143 not yet retired (`rl-v4/pool_hard_1to2of4.txt`). Tasks solved 3 of 4 are dropped. The old pool is kept as `pool_full_until_update11.txt`.
  - Everything else is unchanged. Kept policies (every 5th) are scored on both 50-task validation sets as they appear. RFT v1 epoch 2 scored 34 of 149 finished runs on Python 50 (base 42/150), so it isn't pursued further.

### RL v4 and RFT v1 validation (Python 50, 3 runs; paired bootstrap against base on the same tasks)

| Policy | Python 50 | Gain, 95% CI |
|---|---|---|
| Base | 42/150 (28.0%) | |
| RL v4 update 5 (`val50-rl-v4-update_5`) | 42/150 (28.0%) | +0.0, -6.0 to +6.0 |
| RL v4 update 10 (`val50-rl-v4-update_10`) | 37/150 (24.7%) | -3.3, -8.7 to +2.0 |
| RFT v1 epoch 2 (`val50-rft-v1-epoch_2`) | 34/150 (22.7%) | -5.3, -14.0 to +2.0 |

Non-Python scores for these are queued. Training rollouts on the harder pool (from update 12) resolve 32-66 of 128, against 81-101 before.

**Lost node time, 2026-11-12 00:23 UTC:** the second node gave itself back after 20 idle minutes. The only items left needed 100 GB of free Docker disk (non-Python), and that node had about 97 GB free, since its disk is shared with other users. The non-Python items now ask for 50 GB, which is still above the scheduler's 30 GB floor for starting tasks. No node was free from then until at least 03:00 UTC, so the 4-node window (until 02:55 UTC) went unused.

### RL v4 stopped at update 29 (2026-11-12): looping

On the harder pool, the training rollouts got steadily worse.

| Updates | Resolved of 128 | No patch | At the step limit | Runs repeating one command 10+ times | Median steps |
|---|---|---|---|---|---|
| 11 | 81 | 15 | 27 | 2 | 68 |
| 14-18 | 32-66 | 14-42 | 25-85 | 7-13 | 112-125 |
| 26-28 | 23-33 | 42-48 | 59-78 | 27-36 | 150 (the limit) |

Leaving step-limit runs out of training made wandering until the limit free, while a wrong submission was penalized, so the policy learned not to submit and to loop. This is the risk the research sweep flagged. The kept policies at updates 15, 20 and 25 are still scored on validation. `rl-v4/STOP` ends the run after update 29.

**Lesson for v5:** a run that hits the step limit must count as a failure in training, as it does in evaluation. Use the evaluation limit, 250 steps, so the limit itself doesn't teach early submission (v2's problem with 100).

### R2E-Gym tasks (2026-11-12)

`data/build_r2e_train.py`:
- **Source:** 398 tasks, 40 per repo, from R2E-Gym-Subset at revision 2e8108ff. Ten repos, none of them test or validation repos.
- **Data:** `/fsx/dhruv.savot/CS769_Datasets/train/r2e_rl_v1`.
- **Agent image** (`evals/prepare_image.sh`):
  - Future history scrubbed; `/r2e_tests` and `run_tests.sh` deleted.
  - The image's uncommitted environment edits are committed, so the agent's diff holds only its own changes.
- **Grading** (`evals/grade_image_task.py`):
  - In the original image, with R2E-Gym's own layout and rule: the hidden tests' statuses must match `expected_output_json` exactly, with a 300 s limit.
  - On one task per repo, the gold fix resolves 10 of 10 and no fix resolves 0 of 10 (`/home/cs769_dhruv/runs/r2e_checks_v3.jsonl`).
  - Three grader bugs were fixed to get there: the hidden-test layout, the environment edits being reset, and a stale git index.
- **Screening** (`configs/screen_r2e_v1.json`): base model, 2 rollouts per task, at RL v5's settings (temperature 1.0, 250 steps).
- RL v4 update 5 on non-Python 50 (`val50-nonpy-rl-v4-update_5`): 48/150 (32.0%) vs base 51/150 (34.0%), paired gain -2.0, 95% CI -8.7 to +4.7.
- **Re-rendering check** (`training/check_rerender.py`, report `/home/cs769_dhruv/runs/rerender_check/report.json`): RL v4 update 27's examples, scored under update 26's policy (which generated them).
  - 0.10% of 7,973 trained tokens have probability below 1e-6 (0.7% below 1e-4).
  - None are template or tool-call markup: they are stray rare words, as expected from temperature 1.0 over the full vocabulary.
  - So no sign that the re-rendered training tokens differ from the sampled ones.
  - Only one example fit the check's 24k-token limit, so the evidence is thin, but it covers every token type.
- RL v4 update 15 on Python 50 (`val50-rl-v4-update_15`): 36/150 (24.0%) vs base 28.0%, paired gain -4.0, 95% CI -10.0 to +1.3.
- RL v4 update 20 on Python 50 (`val50-rl-v4-update_20`): 35/150 (23.3%) vs base 28.0%, paired gain -4.7, 95% CI -11.3 to +2.0.
- **RL v5 pool and Docker disk (2026-11-12):** R2E screening stalled on ip-10-0-215-33 at 40 GB free, still holding RL v4's images.
  - We removed only images our own records or labels show are ours, and that v5 won't use: 43 SWE-Gym images, 60 `cs769-smith`/`cs769-task` images for tasks outside v5's pool or blocklisted. Logged in `scripts_tmp/removed_images_215-33.log`.
  - That took free disk to 178 GB.
  - V5's pool drops SWE-Gym: its 8-13 GB images don't fit next to R2E-Gym's on one node, and DeepSWE found it gave little.

## RL v5 (starting 2026-11-12)

R2E screening (`screen-r2e-v1`, base, 2 rollouts, temperature 1.0, 250 steps):
- 374 of 796 runs resolved (47%), and no crashes.
- Per task: 173 solved in 0 of 2 rollouts, 76 in 1 of 2, and 149 in 2 of 2.

V5's pool (`data/build_rl_pool_v5.py --solved 1,2`, `rl-v5/pool.txt`): 306 tasks.
- The 225 R2E tasks solved at least once.
- 2 SWE-rebench tasks.
- 79 SWE-smith tasks in Java and Go from v4's harder pool.

The recipe is in `configs/rl_v5.json`:
- From base, every run trained, and a run at the 250-step limit counts as a failure.
- LR 1e-6, a 48k-token window, and learner state copied after every update.

On-policy distillation from Qwen3.6-27B (revision 8f33b989, `training/teacher_score.py` on the second node) is built, but off until it passes a test. It switches on through the config's `opd` key.
- **On-policy distillation switched on for RL v5 (from update 1, 2026-11-12):**
  - Teacher test: Qwen3.6-27B served by vLLM (prompt log-probs, no prefix caching) scored all 24 examples of RL v4 update 27 in 13 s. Its mean log-prob on the student's tokens is -0.68.
  - Config `opd`: coef 0.5, clip 3, wait 900 s.
  - Each trained token's weight is its outcome advantage plus 0.5 x clip(teacher - student log-prob, ±3).
  - Groups whose rollouts all got one reward now stay in training for the teacher term.
  - The scorer runs on ip-10-0-192-124, whose Docker disk (36 GB free, filled by other users' images) is too small for sandboxes.
- RL v5 update 1 (first with the teacher term): 74/128 resolved; the teacher scored all 130 examples in 63 s; the term covered 2.35M trained tokens with mean teacher-minus-student gap -0.105; gradient norm 0.60 (update 0, outcome only: 0.13); training 1,481 s. Watch for instability: the teacher term now dominates each step's direction.
- **Lost the teacher node, 2026-11-12 21:12 UTC:** job 62067 on ip-10-0-192-124 was cancelled after 15 h, with SIGKILL and no time limit reached; peak memory was 105 GB of 1 TB. The node went straight to another user's job. RL v5 continues on ip-10-0-215-33, training on the outcome only (teacher wait cut to 120 s) until a second node is found. The keeper requeued the scorer.
- **ip-10-0-133-47 (job 66757, 2026-11-13 ~03:00 node time) couldn't run vLLM:** every vLLM engine on it was SIGKILLed within about a minute of starting: the student, the base model, the teacher, with or without the FlashInfer JIT, and with compile parallelism capped. CUDA and NCCL tests passed. Cause unknown. We released the node (it holds a slot of our 2), told the keeper not to retry it for 24 h, and requeued its work (update 5 validation, teacher scorer). The scheduler now also puts vLLM's env bin on PATH (for FlashInfer's JIT on fresh nodes).
- **New second node ip-10-0-252-170 (job 66861, 459 GB Docker free), 2026-11-13:** it runs RL v5's validation and the teacher together. Validation items use `configs/validation_6gpu.json` (vLLM on GPUs 0-5, otherwise identical) with `needs_gpus: false` (the node worker would mistake our teacher for someone else's processes). The teacher (`teacher_score.py --gpus 6,7`) runs as a job step started by `scripts_tmp/start_teacher_when_free.sh` once update 5's all-GPU Python validation has freed GPUs 6-7. The RL loop's teacher wait goes back to 900 s when it is serving.
- RL v5 update 5 on Python 50 (`val50-rl-v5-update_5`): 36/150 (24.0%) vs base 28.0%, paired gain -4.0, 95% CI -10.0 to +1.3; empty patches 53 vs base 38; median steps 104 vs 89. Nearly every RL checkpoint so far is 3-5 points below base, so base is rerun now on the same tasks and harness (`val50-base-rerun-20261113`) to check for drift in the evaluation setup since base was run (2026-11-07/08).
- **RL v5 crash at update 9 (2026-11-13 01:53 UTC):** the learner hit `CUBLAS_STATUS_EXECUTION_FAILED` on rank 0, and torchrun stopped the other ranks. The full-precision state on /home is intact at update 8.
  - The queue's retries all failed instantly: a node rejoining the run needed 150 GB of free Docker disk (hard-coded), and ip-10-0-215-33 had 105 GB, most of the rest holding the run's own cached task images.
  - Fixes in `training/rl_loop.py`:
    - A node already registered with the run now needs 40 GB.
    - A failed learner step is retried once in place: the trainer writes its state only after a finished step, so a retry is safe.
  - The RL item is requeued pinned to ip-10-0-215-33, since the teacher node's worker would mistake our teacher for someone else's GPU processes and give the node back. It resumes after the base rerun that took the node meanwhile.
- Update 8 also trained without the teacher term: it still had the 120 s wait, and the teacher took 216 s on 2 GPUs.

### Why trained checkpoints score below base (independent read-only check, 2026-11-13)

Scripts and data: `/tmp/claude-2111/.../scratchpad/verify`. Every claim was checked against run directories unless marked inferred.

- **Size of the loss:**
  - Base's three Python-50 runs scored 13, 13 and 16 of 50. A 3-run score has about 2 points of sampling noise.
  - Pooled over all 11 trained checkpoints, the gain is -2.6 points (95% CI -9.0 to +3.5).
  - The more-trained checkpoints score -4.4 against the early ones (CI -8.9 to -0.5). That split was chosen after looking.
  - A partial fresh base rerun (127 of 150 runs) scores 3.1 points below the original base on the same cells. So base's single draw may have been lucky, and gains should be quoted against both base runs pooled.
- **Harness:** no difference in config, sampling, limits, prompts, versions, serving args, dataset digest or image scrubbing. The rerun uses 6 serving GPUs.
- **Failure mode:** trained models lose by looping to the 250-step limit.
  - Python-50 runs that hit the limit: base 36, v4 update 10 48, update 15 57, update 20 65, v5 update 5 56.
  - Runs that repeat one command 50+ times: base 29, v4 update 20 58, v5 update 5 56.
  - Example: on conan-11799, which base solves 3 of 3, v4 update 15 repeats one `curl` of a 404 URL 231 times.
  - V2 lost through wrong patches instead.
  - No crashes, no malformed tool calls, no test edits.
- **Cause:**
  - Training rollouts used temperature 1.0 with no top-p or top-k, while evaluation uses 0.6/0.95/20.
  - At temperature 1.0 loops almost never happen: 0 of 768 v5 rollouts, 0 of 796 R2E screening runs. At 0.6, 20% of base runs loop.
  - So RL never saw or penalized the main evaluation failure, and sharpening the policy made it more common (inferred, strongly supported).
- **Export:**
  - Config, tokenizer and template are identical, and vision tensors are bit-identical.
  - `save_export` cast the 48 F32 tensors (A_log, linear-attention norms) to BF16, changing 161 of 3,072 norm values by up to 0.0039. Fixed: each tensor now keeps the base model's dtype.
- **Sandboxes have internet access:** agents reached api.github.com in 2-6 runs per run directory. That's a contamination path, not yet blocked.

### RL v6 (from 2026-11-13 ~03:00 UTC)

Config `configs/rl_v6.json`, run `/home/cs769_dhruv/runs/rl-v6`, from base. It is RL v5's recipe, with:
- rollouts sampled like evaluation (0.6/0.95/20);
- on-policy distillation from the start (coef 0.5);
- v5's pool.

RL v5 stopped after update 8 (`rl-v5/STOP`). Its update 5 scored -4.0 on Python 50 and -3.3 on non-Python 50.

### Base rerun and RL v7 (2026-11-13)

- **Fresh base, Python 50** (`val50-base-rerun-20261113`, today's harness, 6 serving GPUs): 37/150 (24.7%), with 37 step-limit hits. The original run scored 42/150 (28.0%) with 36.
  - **Pooled base:** 79/300 (26.3%). Gains are quoted against this from now on.
  - Against it, RL v5 update 5 (24.0%) is about -2 points, within noise.
- **RL v6 was never started.** A research check of published recipes and our validation runs led to RL v7 instead.
  - Config `configs/rl_v7.json`, run `/home/cs769_dhruv/runs/rl-v7`, from base, started ~03:30 UTC on ip-10-0-215-33.
  - It is v6 (evaluation sampling 0.6/0.95/20), plus:
    - **Loop gate, training only** (`training/rl_examples.py --loop-gate 4`): 4 identical commands in a row means reward 0, the run cut after the 4th, and tokens from the 2nd on weighted 1.0 lower (`trainer.py --loop-penalty 1.0`). On RL v5 update 5's validation runs this gate fired on 55 of 150 runs, 1 of them resolved. Those runs were used only to test the code; the output was deleted.
    - **Teacher term** at coef 0.25, on unresolved runs only and never inside a loop (`--opd-failed-only`).
    - **More resident R2E tasks:** 90, up from 70.
  - Node A was pre-registered in rl-v7/nodes so it rejoins at 40 GB: its images are the same pool's.
- **Expectation** (research check): parity with base by about update 20, and at best +1 to +4 by updates 60-100.
  - Milestones: training limit hits fall by half by update 15. At update 20, validation limit hits are at or below base. If update 40 is 3+ points below pooled base on both sets, stop and fall back to a WiSE-FT average of base and the best checkpoint.
- **3-node limit from 2026-11-13 ~03:35 UTC (Dhruv):** the third node runs **RL v7b** (`configs/rl_v7b.json`, run `rl-v7b`), which is RL v7 without the teacher term, as a hedge and an ablation. `scripts_tmp/start_v7b_on_new_node.sh` queues it pinned to the node the keeper gets.
- **Third node ip-10-0-136-253 (job 68325) couldn't run vLLM** either: engines were killed seconds after starting, with both the FlashInfer and Triton GDN kernels. We released it and told the keeper to skip it for 24 h. RL v7b is parked; a placeholder makes the keeper look for another third node, and `start_v7b_on_new_node.sh` queues v7b on it. RL v7 runs on ip-10-0-215-33; the teacher and the non-Python base rerun on ip-10-0-252-170.
- **RL v7 updates 0-1:** 82 and 97 of 128 resolved. The loop gate fired 6 and 11 times; 4 of update 1's were resolved runs, so from update 2 on the gate applies to unresolved runs only. Update time is 57-67 min (learner 25-31 min). **Third node:** RL v7b failed the same way on ip-10-0-141-74, with the Triton kernel too, and that job was then cancelled from outside. That's 3 fresh nodes in a row where vLLM engines are killed at startup, so the third-node search has stopped and RL v7b stays parked.
- **Fresh base, non-Python 50** (`val50-nonpy-base-rerun-20261113`): 50/150 (33.3%), 32 step-limit hits. The original scored 51/150 (34.0%) with 27. **Pooled non-Python base: 101/300 (33.7%).** Pooled Python base: 79/300 (26.3%).
- **Monitoring and validation schedule (Dhruv, 2026-11-13):**
  - **KL every update:** `trainer.py` (`kl_to_reference`, switched on by `rl-v7/kl_monitor.json`) scores 16 of each update's examples, up to 24k tokens, under the policy that sampled them and under base.
    - It logs k1 (mean log-ratio) and k3 (non-negative) in `learner.json` from update 3 on.
    - It's fail-safe across GPUs, and rollouts are tempered, so it's a drift measure rather than an exact KL.
  - **Validation every 25 updates**, not every 5 (`score_kept.sh EVERY=25`).
  - Kept policies (every 5th update) stay on disk for later scoring. RL v7 update 0's validation was stopped.
- **Two-node rollouts for RL v7 from update 3** (Dhruv 2026-11-13: no idle GPUs): `training/rl_loop.py` gets `serving.gpus_by_node`, so ip-10-0-252-170 rolls out on GPUs 0-5 beside the teacher on 6-7. `scripts_tmp/switch_v7_two_nodes.sh` stops v7 at the update 2 boundary, requeues it with `--rollout-nodes 2`, adds a `--worker` item pinned to ip-10-0-252-170, and restarts the teacher and validation queueing. Expected: rollouts drop from about 55 to about 30-35 min per update. Training (25-30 min) stays on ip-10-0-215-33. Validation at update 25 will need the worker paused.
- **RL v7 rollout limits (from update 4):** runs capped at 1 h (`job_timeout_s` 3600, was 7200) with no crash retries (`max_infra_tries` 1). One straggler held update 3 at 127 of 128 for over 20 min. A cut run counts as crashed and is left out of its group. Evaluation limits are unchanged.
- **Validation cycle, automated** (`scripts_tmp/val_cycle_v7.sh`): at each multiple of 25 it ends RL v7 after that update (STOP set while it trains) and resumes on ip-10-0-215-33 alone. ip-10-0-252-170 then runs both 50-task validations on GPUs 0-5. Once both summaries exist, it returns to two rollout nodes at the next boundary. The teacher and validation queueing are restarted after each switch.
- **RL v7 learner time (2026-11-13):** the learner step (about 32 min) is now the largest cost per update. From update 6, groups where every rollout resolved are dropped from the examples: their outcome weight is 0, the teacher term applies only to unresolved runs, and the loop penalty only to gated failures, so they trained nothing. Updates 0-4 had 6-9 single-reward groups each. Pace with two-node rollouts is about 80 min per update, so update 25 (first validation) lands around 2026-11-14 16:00 UTC, and about update 85-90 is reachable before the test window.
- **RL v7 stalled about 11 h, 2026-11-13 ~15:00 to 2026-11-14 ~02:00:** ip-10-0-215-33's 97 GB root disk filled.
  - vLLM's compile and autotune caches lived under `/tmp/cs769-vllm-cache-<uid>` (20 GB of ours). The rest is the system's and other users'.
  - Update 6's vLLM start failed 5 times with "No space left on device" and the coordinator used up its retries.
  - The rollout worker on ip-10-0-252-170 had run its share of the first update 6 attempt and then waited for update 7.
  - Fixes:
    - Removed our cache.
    - vLLM caches now go to the node's local NVMe (`/opt/dlami/nvme/cs769-<uid>/vllm-cache`, \`evals/baseline.py: vllm_cache_base\`, and the teacher scorer).
    - The worker was resynced (stopped, requeued from update 6) and the coordinator requeued with 2 rollout nodes.
  - The lost time came from no one watching for about 11 h: my check-ins pause without user messages, and the keeper only requeues items whose job is gone, not items that fail.

### RL v7 loop watch (2026-11-14 ~05:00 UTC, after update 6)
Step-limit hits per update (of ~128 rollouts): 9, 11, 8, 11, 10, 17, 19 for updates 0-6. Most are exact loops (one command repeated 20+ times in a row): 6, 6, 4, 5, 7, 10, 13, always concentrated in 3-5 tasks. Update 6's 13 include 8 of 8 runs on one task (`r2e__coveragepy-d723b46460dc`). On R2E tasks the step-limit rate went from 7-12% (updates 0-4) to 18-19% (updates 5-6), partly a mix shift as more batch slots went to R2E. Resolved stays at 91/128, KL k3 is 0.003 at update 6. The loop gate penalises only commands 2-4 of a streak. Decision rule: if updates 7-8 show 15+ loop runs spread over 5+ tasks, strengthen the loop penalty (or lower the LR) before update 25 validation rather than wait for it.
Update 7 (rollouts of the update-6 policy): resolved 91/128, step-limit hits 3, loop runs 2 in 2 tasks, so update 6's 13 was mostly task sampling (one task contributed 8). No change to the loop penalty.

### Node A Docker space (2026-11-14 07:05 UTC)
ip-10-0-215-33 had 59 GB free for Docker, under the 60 GB rollout preflight, so it sat out RL v7 update 8 (update 8 trains on node B's 56 rollouts only). Cause: rl_v7 keeps task images between updates and older pools' images had piled up. Removed 51 cs769.runner-labelled agent images (~4 GB actually freed, shared layers) and 33 R2E/SWE-smith base images pulled during job 61502 (LastTagTime after its start), none needed by the active pool or in-flight update: free space 59 -> 82 GB. All logged in /home/cs769_dhruv/runs/removed_images_ip-10-0-215-33.log. `scripts_tmp/docker_trim.py` now does the same automatically every 30 min on any of our nodes below 100 GB free.

### RL v7 moved to one node (2026-11-14 12:56 UTC)
At ~11:56 another user's Docker container (`vllm serve openai/gpt-oss-20b --tensor-parallel-size 8`, started outside Slurm) took all 8 GPUs of ip-10-0-215-33 while our job 61502 held the node; our update-12 vLLM replicas died at 12:00. Their processes were left alone and Dhruv was notified. RL v7 now runs on ip-10-0-252-170 alone with `configs/rl_v7_nodeB.json` (same recipe; rollouts on GPUs 0-5, teacher on 6-7, which `scripts_tmp/teacher_yield.sh` frees for each training step; `rl_loop.py` waits for them via `opd.yield_gpus`). It resumed from the learner state after update 11; the partial update 12 is in `stopped_update_12_1794660976`. Node A is kept on no-GPU hold items. `evals/node_worker.py` no longer gives a node back when someone else holds its GPUs (the item goes back to the queue and the node is kept). The update-12 numbers below come from one node (16 tasks, 128 rollouts on 6 GPUs), so updates take about twice as long.
13:54 UTC: root cancelled job 61502; ip-10-0-215-33 is IDLE+DRAIN with reason "SlurmdSpoolDir is full [root@2026-11-14T01:48:07]". The drain time matches the overnight root-disk-full incident (our vLLM compile cache in /tmp, since moved to NVMe), so the loss of node A is most likely our doing. Node A is gone until an admin undrains it; keeper2.sh is looking for a second node under the 2-node limit. RL v7 continues on ip-10-0-252-170 alone.
Single-node cycle verified on update 12 (rollouts on GPUs 0-5 in 54 min, teacher scored, yielded GPUs 6-7 in 21 s, trained, teacher back at 14:49). Validation every 25 updates now runs through `scripts_tmp/val_cycle_nodeB.sh`: STOP while update N trains, pause the teacher, validate kept/update_N on all 8 GPUs of node B, then resume RL. The coordinator item retries itself (RL_FIRST_UPDATE=auto) if it fails, so the old two-node guard is retired.

### Back to three nodes (2026-11-14 20:30 UTC)
Dhruv raised the limit to 3 nodes (until 2026-11-21 23:00 UTC). keeper2.sh got ip-10-0-133-47 (job 86482) and ip-10-0-136-253 (job 86483, Slurm limit ends 2026-11-21 23:00). Both had SIGKILLed every vLLM engine on 2026-11-13; a vLLM smoke test (serve base, one request, alive after 60 s) now passes on both, plausibly because vLLM caches moved off the small root disk to NVMe. `scripts_tmp/add_rollout_node.sh` adds both as RL v7 rollout workers at the next update boundary (coordinator stays on ip-10-0-252-170 with its teacher).
21:25 UTC: RL v7 restarted from update 19 on three rollout nodes (coordinator, teacher and learner on ip-10-0-252-170). ip-10-0-136-253 first refused to register (107 GB free on its shared Docker disk, other users hold ~400 GB; registration wanted 150 GB); it now registers with RL_REGISTER_MIN_GB=90 (new env override in register()), and the 60 GB per-update preflight still guards it. Update 19 plan: 7 tasks on ip-10-0-136-253, 6 on ip-10-0-133-47, 3 on ip-10-0-252-170.
Update 25 had 80 rollouts, not 128: ip-10-0-136-253 sat out (53 GB free for Docker; other users hold ~400 GB of its 500 GB disk, ours was ~50 GB with shared layers). Removing all 47 of our images there (logged in removed_images_ip-10-0-136-253.log) freed almost nothing. New `scheduler_by_node` in the RL config (rl_loop.node_serving merges it into that node's scheduler settings): on ip-10-0-136-253, keep_images off, preflight 35 GB, pull floor 20 GB, so it rolls out with what space other users leave.

### RL v7 update 25 validation (2026-11-15 ~05:30 UTC): first significant gain
Same 50-task sets, 3 runs each, same harness and budgets; paired bootstrap over tasks (10,000 resamples) against the pooled base (two base runs each):

| Set | RL v7 update 25 | Base (pooled) | Gain | 95% CI | P(gain <= 0) |
|---|---|---|---|---|---|
| Python 50 (SWE-Gym) | 54/150 = 36.0% (34, 40, 34) | 79/300 = 26.3% | +9.7 pts | [+4.7, +15.3] | <0.001 |
| Non-Python 50 (SWE-smith + image) | 61/150 = 40.7% (smith 40/72, image 21/78) | 101/300 = 33.7% | +7.0 pts | [+2.0, +12.3] | 0.003 |

Biggest behavioural change on Python: empty patches fell from 12-18 per 50-task run (base) to 1-2. Runs: `val50-rl-v7-update_25`, `val50-nonpy-rl-v7-update_25`; policy `rl-v7/kept/update_25`. Bootstrap: `evals/paired_bootstrap.py`. RL v7 resumed afterwards; next validation at update 50.
05:30 UTC: another user's container (dhrumil_judge, vLLM) took GPUs 0-1 of ip-10-0-136-253 while it idled during validation; left alone. gpus_by_node now gives that node GPUs 2-7 for rollouts.
05:20 UTC: RL v7 resumed from update 26 on all three nodes. (A manual resume collided with val_cycle_nodeB2.sh's own, which was alive but missed by a wrong ps column check; duplicates removed: one cycle, one score_kept, one coordinator remain.)
05:58 UTC: root cancelled jobs 86482 (ip-10-0-133-47) and 86483 (ip-10-0-136-253); both went to viraj.thakur's 8-node job 81626 (microanneal_maths), which also holds ip-10-0-215-33. Update 26 had already finished its rollouts on all three. scripts_tmp/set_rollout_nodes.sh switches RL v7 back to ip-10-0-252-170 alone at the update-26 boundary; standby items keep keeper2.sh looking for up to 2 more nodes.
06:13 UTC: the keeper re-got ip-10-0-133-47 (job 88234) and ip-10-0-141-74 (job 88236) at 06:10 as viraj.thakur's job released them; root cancelled both again at 06:13. Those 8 nodes (job 81626's set) are now blocked in keeper.tried until 2026-11-22, the standby items are removed (node search paused pending Dhruv), and RL v7 goes back to ip-10-0-252-170 alone at the update-26 boundary.
06:45 UTC: Dhruv: "for now, constrain yourself to only 1 node". keeper2.sh node_limit set to 1; RL v7 stays on ip-10-0-252-170.

### Harder tasks added to the RL v7 pool (2026-11-15 ~08:15 UTC, before update 29)
The pool was running out: active tasks fell from 248 (update 10) to 142 (update 27) as mastered tasks retired (168 retired), and update resolve rates slipped (87, 67/80, 93, 82 of 128 for updates 24-27) as the remainder got harder. With Dhruv's OK ("the more harder tasks that we get, the better ... exactly the curriculum learning part"), the pool now also holds the 173 R2E-Gym tasks base solved 0 of 2 in screening (`data/build_rl_pool_v5.py --solved 0,1,2`; same exclusion and validation-repo filters): 479 tasks, previous pool kept as `rl-v7/pool_before_hard_r2e_20261115.txt`. Retirement rules are unchanged (all 8 solved, or 3 updates with all 8 failed). Expect lower per-update resolve counts and longer updates while hopeless tasks retire; validation, not training reward, judges progress.
08:30 UTC: Dhruv: "Find another node till then to continue training" -> keeper limit 2 (node B held but unusable + one training node) until node B's GPUs are free again; viraj.thakur's job-81626 nodes stay blocked.
17:21 UTC: keeper got ip-10-0-130-183 (job 94604; smoke test passed). RL v7 moved there with scripts_tmp/move_rl_to_node.sh: coordinator, teacher (GPUs 6-7) and learner on 130-183, resuming from the state after update 27 (update 28 redone). ip-10-0-252-170 (job 66861) stays held but idle while viraj.thakur's container holds its GPUs; 2 jobs total, per Dhruv's "find another node till then". Halt: 08:15-17:30 (~9 h).
18:53 UTC: root cancelled job 66861 (ip-10-0-252-170, idle since viraj.thakur's container took its GPUs at 08:15). RL v7 is unaffected on ip-10-0-130-183 (job 94604); keeper limit back to 1 node.
02:45 UTC Nov 16: Dhruv: "Take another GPU node if you can find 8t" -> keeper limit 2, standby item queued (job-81626 nodes still blocked); a found node joins as a second RL v7 rollout worker via scripts_tmp/set_rollout_nodes2.sh after a vLLM smoke test.
03:03 UTC: keeper got ip-10-0-252-170 back (job 94717; viraj's GPU container gone, smoke test passed, 122 GB Docker free). It joins RL v7 as a second rollout worker (all 8 GPUs) at the next update boundary; coordinator, teacher and learner stay on ip-10-0-130-183.
05:38 UTC Nov 16: root cancelled job 94717 (ip-10-0-252-170) for viraj.thakur's job 95492 (aime_eval_hold). Node blocked in keeper.tried until 2026-11-22; RL v7 back to ip-10-0-130-183 alone at the update-35 boundary.

### Signal from the added hard tasks, updates 29-38 (2026-11-16)
Rollouts split by whether the task came from the old pool or the 173 added R2E tasks base solved 0 of 2 (16 tasks x 8 rollouts per update):

| Updates | Old pool: rollouts solved | Old tasks with any solve | Added hard: rollouts solved | Hard tasks with any solve |
|---|---|---|---|---|
| 29-33 | 194/328 (59%) | 40/41 | 54/312 (17%) | 14/39 |
| 34-38 | 166/248 (67%) | 29/31 | 42/385 (11%) | 16/49 |

- Hard tasks with at least one solve out of 8 give a usable GRPO signal. That's about a third of them, rising to 5 of 10 in updates 37 and 38.
- The rest fail all 8 rollouts and give no gradient until they retire after 3 such updates. That is the cost of the curriculum: 58 of 88 hard tasks drawn (two thirds), or roughly a third of each update's rollouts.
- Old-pool tasks are still solved 60-70% of the time, but only 5-9 are drawn per update as the old pool drains.
- Training reward therefore fell because of the task mix, not because the model regressed. Validation at update 50 decides.

### Why update 38 is below update 25 on validation: runaway reasoning came back (2026-11-16)
Partial update-38 validation (143/150 Python, 147/150 non-Python runs): Python 32.2% vs update 25's 36.4% on the same runs, non-Python 38.8% vs 40.8%. Both are still above pooled base (26.9%, 33.7%).

**Cause: runaway thinking turns.** These are assistant turns of more than 60k characters that repeat "Actually, I think I need to check ..." until the 32k-token output cap. They end with no tool call, so EvalScope nudges the model, and a few of them use up the context or the budget.

| Run | Runs with a runaway turn | Of those, solved | No-tool-call nudges |
|---|---|---|---|
| Base, Python val | 60/150 (40%) | 4 | 154 |
| Update 25, Python val | 0/150 (0%) | 0 | 0 |
| Update 38, Python val | 31/145 (21%) | 3 | 76 |
| Base, non-Python val | 45/150 (30%) | 8 | 100 |
| Update 25, non-Python val | 1/150 (1%) | 0 | 4 |
| Update 38, non-Python val | 36/148 (24%) | 4 | 67 |

- RL had removed this base-model failure by update 25, and it came back. Training rollouts show when: 0-2% of runs in updates 15-34, then 10%, 17%, 15% and 18% in updates 35-38, so the update-34 policy is the first affected one.
- It's not an infrastructure change: RL moved to ip-10-0-130-183 at update 28, and nothing changed at update 34.
- It's concentrated on the added hard R2E tasks: 10-19 runs per update out of ~70-85, against 2-9 out of ~40-60 on old-pool tasks.
- **Training can't see most of it.**
  - The loop gate only catches 4 identical commands in a row, not a runaway thinking turn.
  - Each rollout segment trains on its first 48k tokens only. The first runaway turn starts at about 67k tokens (median), and only 22 of 75 such runs (updates 35-38) start it inside the window.
  - So most runaway turns never get a negative gradient. Long struggling runs on hard tasks reach deep contexts, where base's habit comes back unchecked.
- Smaller effect: submissions that aren't a diff rose (Python 2 -> 17). Most are step-limit hits, where the last message is taken as the patch, or runs ended by the runaway turns above. Plus 3 "No patch file found", where the model cat'ed a patch file it never wrote.

### RL v7 training pool by difficulty (2026-11-16)
`results/train_difficulty_base_v1.csv` sorts the 479 pool tasks the same way as the test buckets in `results/test_runs.md`.
- **Easy:** base solved it in screening, at or under the pool's median solve time (5.1 min).
- **Medium:** base solved it, but slower than that.
- **Hard:** base never solved it.

Screening was 2 runs at temperature 1.0 for R2E and 4 runs for SWE-smith. The test buckets come from one evaluation-sampling run, so the two aren't directly comparable.

| | Easy | Medium | Hard |
|---|---:|---:|---:|
| Original pool (306) | 153 | 153 | 0 |
| Added at update 29 (173 R2E) | 0 | 0 | 173 |
| RL v7 rollouts solved so far | 84% (132 tasks drawn) | 67% (142) | 14% (63) |
| For comparison, test: Verified / Multilingual tasks | 84 / 24 | 80 / 22 | 336 / 254 |

By construction the original pool held no task base couldn't solve. The test suites are 67% (Verified) and 85% (Multilingual) tasks base didn't solve.

### Update 33 validation and the choice of update 25 (2026-11-16)
| Checkpoint | Python 50×3 | Non-Python 50×3 | Pooled |
|---|---|---|---|
| Update 25 | 54/150 = 36.0% (+9.7 vs base) | 61/150 = 40.7% (+7.0) | 38.3% |
| Update 33 | 47/150 = 31.3% (+5.0; −4.7 vs u25, CI [−10.7, +0.7]) | 63/150 = 42.0% (+8.3; +1.3 vs u25, CI [−3.3, +6.7]) | 36.7% |
| Update 38 | 46/150 = 30.7% (+4.3; −5.3 vs u25) | 57/150 = 38.0% (+4.3; −2.7 vs u25) | 34.3% |

- Update 33 has almost no runaway turns: 3 of 147 Python runs and 4 of 150 non-Python. So the Python drop after update 25 started before the loops came back.
- Dhruv chose update 25 as the best checkpoint. Test run #2 runs on it; see `results/test_runs.md`.
- Next step: SFT on teacher traces, then RL (`research_notes/sft_then_rl_recipes_2026-11-16.md`).

### Two bugs found while preparing SFT v2 (2026-11-16)
- **All training so far ran on the slow PyTorch linear-attention fallback.** This covers SFT v1 and every RL learner step. transformers logs "`chunk_gated_delta_rule` is falling back to its reference PyTorch implementation because `flash-linear-attention` is not installed". The `fla` package in `envs/trainer_extra` lacked its `fla-core` kernels, and nothing put it on `PYTHONPATH`.
  - Fix: installed `fla-core==0.6.0` into `envs/trainer_extra`, and set `PYTHONPATH` on training jobs.
  - Benchmarked on one H100 with the trainer's own loss:

    | Length | Reference | fla | Loss (reference / fla) |
    |---|---|---|---|
    | 32k tokens | 64 s | 27 s | 0.97499 / 0.97513 |
    | 64k tokens | out of memory | 34 s, 58 GB | n/a |
    | 96k tokens | | out of memory | |
- **`data/build_sft.py` counted `resolved = -1` (outcome unknown in Open-SWE-Traces) as resolved,** because -1 is truthy. SFT v1's "resolved only" set probably included such traces. Fixed: only `resolved` 1/True counts.

### SFT v2 (started 2026-11-16 ~15:20 UTC on ip-10-0-130-183)
- **Data:** `/home/cs769_dhruv/runs/data/sft_v2_resolved`, built by `data/build_sft.py` with `--target 16000 --per-task 2 --per-repo 120 --max-tokens 100000 --seed 1`.
  - Source: Open-SWE-Traces mini-SWE-agent, Qwen3.8-27B, CC BY 4.0.
  - 14,781 resolved traces from 2,435 repos, 659M tokens, median 40.7k.
  - By language: Python 7,500; Go 3,026; JS 1,753; TS 1,348; Java 530; PHP 329; Rust 277.
  - Training keeps the 11,898 traces of up to 64k tokens: 433M tokens, 216M of them trained.
  - Exclusion filter by repo, against test and validation repos.
- **Training:** from base Qwen3.5-4B with fla kernels.
  - 2 epochs, LR 5e-5 cosine, 15 warmup steps, 800k trained tokens per step, 64k window.
  - Saves at 0.5, 1, 1.5 and 2 epochs.
- **Differences from SFT v1:** 3.8 times the traces, 2 epochs instead of 1, LR 5e-5 instead of 1e-5 constant, a 64k window instead of 48k, and truly resolved traces only.

### SFT v2 (from base) regresses; SFT from update 25 next (2026-11-17)
SFT v2: base Qwen3.5-4B, 11,898 Open-SWE-Traces Qwen3.8-27B resolved traces of up to 64k tokens, LR 5e-5 cosine, 2 epochs, 538 steps, 15.2 h (`/home/cs769_dhruv/runs/sft-v2`). Validation of `epoch_2` (partial: 149/150 Python, 133/150 non-Python runs graded):

| | SFT v2 epoch 2 | Base (pooled) | RL v7 update 25 |
|---|---|---|---|
| Python 50 | 24/149 = 16.1% | 26.3% | 36.0% |
| Non-Python 50 | 32/133 = 24.1% | 33.7% | 40.7% |
| Runs at the 250-step limit | 75/149, 61/133 | | 5/150, 11/150 |

The step-limit runs are mostly exact repeats of one command and its reasoning, the SFT v1 failure again. Dhruv (2026-11-17): SFT should have started from update 25, the best checkpoint, not from base. The plan note said base (following the papers), and this wasn't flagged clearly before launch.

Next (queued as `010-sft-v2b-u25`, ip-10-0-130-183): SFT from `rl-v7/kept/update_25` on `data/sft_v2b`. The data has Python, Go, TS, JS, Java, Rust and C++ only, from both teachers (Qwen3.8-27B and Qwen3.8-Flash-Next), with `--min-per-language 1000`. LR 1e-5 cosine (5x lower), 1 epoch, saves at 0.25/0.5/0.75/1 epoch, to keep update 25's behaviour. Each saved checkpoint gets validation, and the looping rate is watched. Builder fixes: Flash-Next tool results are already in EvalScope text form, so they are taken as they are; malformed results drop the trace with their own reason. Test run #2 (update 25) resumes on ip-10-0-233-1 alone.

### Failure modes of RL v7 update 25 (2026-11-17)
Dhruv stopped the SFT from update 25 and asked for update 25's failure modes before the next RL round. Sources: its validation runs (`val50-rl-v7-update_25`, `val50-nonpy-rl-v7-update_25`, 150 each) and the RL training rollouts it sampled itself (`rl-v7/update_26`, 127). No test-suite runs were read. Script: `evals/failure_modes.py`.

| Failure class (share of failed runs) | Python val (96 failed) | Non-Python val (89) | RL rollouts (34) |
|---|---|---|---|
| Clean patch, no target test passes | 82% (31% also break other tests) | 40% | 12% |
| Partial fix: some target tests pass | 8% | 28% | 68% |
| Fixed the target but broke other tests | 0 | 0 | 15% |
| Tests fail, graded by exit code only (MEnvData) | n/a | 13% | n/a |
| Step limit | 5% (0 loops) | 12% (2 loops) | 6% (0 loops) |
| No patch, text instead of a diff, or patch didn't apply | 4% | 6% | 0 |

Edited files against the reference fix, for failed runs with a patch:

| | Python val | Non-Python val | RL rollouts |
|---|---|---|---|
| Missed some of the files the fix needs | 37% | 44% | 59% |
| Right files, wrong change | 40% | 37% | 22% |
| Wrong files entirely | 14% | 3% | 0 |
| Files the reference fix touches (resolved vs failed runs) | 1.2 vs 3.3 | 1.4 vs 3.4 | 1.3 vs 1.6 |

Findings:
- **Looping is not update 25's problem.** No exact loops on Python, 2 of 150 runs on non-Python, and 1 runaway reasoning turn in 300 runs. It runs tests in 95% of Python runs.
- **Its failures are wrong or incomplete fixes, mostly on multi-file changes.** It edits one file (median), and it solves tasks whose fix touches about 1.2 files. On tasks needing about 3.3 files it usually stops after one or two. A third of Python failures also break existing tests.
- **The RL pool can't teach this.** Update 25 resolves 73% of the training rollouts it sampled, on tasks whose fixes touch about 1.5 files, and only Python, Go and Java are in the pool.
- **Weak languages on validation:** TS 2/27, PHP 3/21, JS 4/18, Rust 3/12. Strong: C++ 20/21, C 6/9, Java 6/9, Go 7/12.
- **Validation discriminates on few tasks:** Python has 27 never-solved, 14 always-solved and 9 mixed tasks; non-Python has 26, 17 and 7.

### SFT v3: targeted TS/JS/Rust SFT from update 25 (started 2026-11-18)
Stage-2 screening of update 25 (5 runs per task, partial) shows TS, JS and Rust tasks are mostly never solved (TS 39/45, JS 32/45, Rust 28/45 at 0/5), so RL gets no signal on them. Dhruv (2026-11-18) approved a small targeted SFT from update 25, then RL v8 (stage 2) from the best SFT checkpoint.
- **Teacher data:** `data/build_sft.py --languages ts,js,rust --teachers Qwen3.8-27B,Qwen3.8-Flash-Next --python-share 0 --target 5000 --min-per-language 864 --per-task 2 --per-repo 60 --max-tokens 64000 --seed 3` → `/home/cs769_dhruv/runs/data/sft_v3_teacher_tsjsrust`. Resolved candidates: JS 7,037, TS 7,231, Rust 864; quota Rust 864 (all), JS 2,039, TS 2,096.
- **Replay:** update 25's own resolved runs on training tasks (`data/build_rft.py --sources` the stage-2 screening run and `rl-v7/update_26/rollouts`, whose policy is update 25), all languages, at most 2 per task, to keep Python (Verified) and the no-loop behaviour.
- **Training:** from `rl-v7/kept/update_25`, LR 1e-5 cosine, 10 warmup steps, 1 epoch, 64k window, saves at 0.25/0.5/0.75/1 epoch (`/home/cs769_dhruv/runs/sft-v3-u25`, queue item `014-sft-v3-u25` on ip-10-0-130-183). Each checkpoint gets 50-task Python and non-Python validation; the step-limit rate is the early warning for copied loops (SFT v2's failure).
- Test run #2 (update 25) resumes on ip-10-0-229-50 once screening ends there (99/800 done).

### SFT v3 regresses like SFT v1/v2; RL v8 (stage 2) from update 25 (2026-11-17)
SFT v3 (`sft-v3-u25/epoch_1`, 72 steps, loss 0.92 → 0.61) on Python validation (50 tasks × 3): **19/149 = 12.8%**, with **100/149 runs at the 250-step limit**. For reference on the same set: update 25 54/150 (5 at the limit), base 38/149 (34), RFT v1 epoch 2 34/150 (40), SFT v2 epoch 2 24/150 (76). Every SFT on teacher traces so far brings back the looping that RL removed, even from update 25 at LR 1e-5 with 10% update-25 replay. Non-Python validation of SFT v3 and the 0.5-epoch checkpoint were parked (`workqueue/parked`), since Python alone rules it out as the next starting point.

RL v8 therefore starts from update 25 (the plan Dhruv approved: SFT v3, then RL v8 from the best checkpoint). Config `configs/rl_v8_stage2.json`: RL v7's algorithm unchanged; pool `/home/cs769_dhruv/runs/rl-v8/pool.txt` from `data/build_stage2_pool.py`: 146 tasks update 25 solves sometimes (1-4 of 5 in screen-stage2-u25, or mixed in RL v7 updates 20-38), Python capped at half: Python 73 (52 multi-file), Rust 22, JS 19, Java 19, Go 10, TS 3. Coordinator + learner + teacher on ip-10-0-237-45 (third node, taken by the keeper 2026-11-17 22:48 UTC), rollout worker on ip-10-0-130-183. Validation every 5 updates.

### RL v8 notes (2026-11-18)
- **Second screening batch** (`screen-stage2b-u25`, update 25, 4 runs per task, 160 tasks; finished 07:17 UTC on ip-10-0-137-212 after ip-10-0-229-50 was cancelled by root): 30 tasks with mixed results (Python 1-file 8, SWE-smith JS 9, Rust 11, Java 2, Go 0). pass@1: Python 1-file 56.2%, SWE-smith JS 49.0%, SWE-smith Rust 43.8%, SWE-rebench Rust 10.0%, SWE-rebench Go 5.0%. The RL v8 pool was rebuilt from both screening batches (`data/build_stage2_pool.py --min-graded 3`): 146 → 190 tasks (Python 95, Rust 33, JS 28, Java 21, Go 10, TS 3); the coordinator reads it before each update. Old pool kept at `stage2/pool_rl_v8_before_2b.txt`.
- **Update 3's learner step crashed** (07:16 UTC): memory ran out inside cuDNN attention's backward on a long sequence, raised as `RuntimeError: ... mha_graph.execute ... is_good()` rather than `OutOfMemoryError`, so the trainer's skip-on-OOM didn't catch it. `training/trainer.py` now skips such sequences too (other RuntimeErrors still raise). The coordinator retried, set the partial update aside (`stopped_update_3_*`) and is redoing update 3 from the saved update-2 state.
- **Node changes:** ip-10-0-130-183 released 2026-11-18 ~01:20 UTC (drop to 2 nodes); RL v8 runs on ip-10-0-237-45 alone since then.

### RL v9: clipped multi-step updates + partial-credit reward (prepared 2026-11-18, starts after ProMax)
Dhruv (2026-11-18): GRPO-style training has run its course; go with options B + C, then see. Evidence: RL v7's own solve rate on its rollouts held 70-83% through update 20 and collapsed to 30/128 at update 30 and 40/128 at update 35, and the RL step has nothing that limits drift; RL v8's teacher term timed out in every update, so RL v8 trained on the outcome alone.
- **B** (`training/trainer.py` `rl_step_ppo`, config `"ppo"`): each update's examples split into 4 minibatches with one Adam step each; per-token PPO clipping against the log-probs of the sampling policy (recomputed by the learner before the first step), DAPO clip-higher 0.2/0.28; k3 KL penalty 0.01 per token toward RL v7 update 25. The first minibatch is exactly the old step (ratio 1). `learner.json` gets `ppo` stats (clip fraction, mean |ratio-1|, KL, per-minibatch gradient norms).
- **C** (`"reward": "partial"`, existing `partial_reward`): unresolved runs earn 0.5 x share of fail-to-pass tests passing x (1 - share of pass-to-pass tests broken). In RL v8 update 2, every SWE-rebench/R2E rollout and 30 of 32 SWE-smith rollouts reported per-test results.
- Otherwise as RL v8: start RL v7 update 25, pool of 190 stage-2 tasks, LOO advantage, loop gate, LR 1e-6, β2 0.98, ε 1e-15, 250 steps, 48k tokens. No teacher term. Learner on the fast fla kernels (PYTHONPATH), which RL v7/v8 learners lacked (they logged the slow fallback).
- Runs as queue item `053-rl-v9-coordinator` on ip-10-0-137-212 after ProMax; validation every 5 updates (`score_kept.sh`). RL v8 stops after its update 5 on ip-10-0-237-45, whose 50-task validations then run there.
- `training/rl_loop.py`: `RL_REJOIN_MIN_GB` (rejoin disk threshold, default 40) for ip-10-0-237-45's ~28-70 GB of Docker space.

### RL v8 update 5 validation (2026-11-18)
| Set | RL v8 update 5 | RL v7 update 25 | Paired gain (95% CI) | Step-limit runs (u5 / u25) |
|---|---|---|---|---|
| Python 50 × 3 | 55/150 = 36.7% | 54/150 = 36.0% | +0.7 pts (−4.7 to +6.0) | 6 / 5 |
| Non-Python 50 × 3 | 69/150 = 46.0% | 61/150 = 40.7% | +5.3 pts (−0.7 to +11.3) | 5 / 11 |
Five updates of the RL v7 algorithm on the stage-2 pool (on ip-10-0-237-45 alone): Python level, non-Python up about 5 points (interval just includes 0). RL v8 stopped there (STOP after update 5); RL v9 (B + C) started from RL v7 update 25 on ip-10-0-237-45 at ~13:41 UTC.
- **RL v9 update 0** (first run of `rl_step_ppo`, 2026-11-18 ~14:40 UTC): learner 487 s (RL v8 with the slow fallback: ~1,600 s), 4 minibatch steps, gradient norms 0.20/0.19/0.66/0.50, clip fraction ~0, mean |ratio-1| 0.0065, k3 KL to update 25 0.00023 (bf16 reference vs fp32 policy). Rollouts 54/128 resolved, 26 partly fixed, 47 of 105 examples cut at 48k.
- **Multi-file push (Dhruv 2026-11-18, (a) + (b))**: (a) RL v9 resumes from update 2 with a 64k-token window (`--max-tokens 64000`; RL v8 cut 43-69 examples per update at 48k, the long multi-file runs most). (b) screening of 139 training tasks whose reference fix touches 3+ files (median 5; `screen-mf-u25`, 4 runs each) on ip-10-0-137-212 after ProMax; tasks whose partial-credit reward varies across runs join RL v9's pool. Only base or RL had ever solved 18 of the 512 eligible 3+-file tasks, so the binary reward could not have used them.
- **KL tracking** (Dhruv: continuously): `scripts_tmp/kl_track.py` writes `rl-v9/kl_track.tsv` every 10 min: k3 KL to update 25 on all trained tokens, k3/k1 KL to base on 16 fixed rollouts (`rl-v9/kl_monitor.json`), clip fraction, mean |ratio-1|, gradient norms, own solve rate; ALERT above KL 0.05 or clip 0.2.
- **Third node and two-node RL v9** (Dhruv 2026-11-18 ~15:50 UTC: take one more free node within our constraints; limit 3 until 2026-11-21 23:00 UTC): ip-10-0-130-183 was idle in Slurm but its GPUs held outside Slurm (~71 GB each); ip-10-0-233-1 (free since 12:05 UTC after jay.gupta's jobs; GPUs empty, 322 GB Docker, Docker responsive) taken as job 102348. RL v9 restarted at update 2 (64k window) with two rollout nodes, ip-10-0-237-45 (coordinator + learner) and ip-10-0-233-1 (worker); the 1-node update 2 in progress was set aside (`stopped_update_2_*`).
- **RL v9 runs to update 25** (Dhruv 2026-11-18 ~16:15 UTC; every 5th policy kept, the loop's own `kept/`): `scripts_tmp/rl_v9_stop_at_25.sh` sets STOP once update 25 starts, so the run ends after update 25 trains. Validation every 5 updates; update 25's is compared with RL v7 update 25.
- **3 rollout nodes for 10 h, then 2** (Dhruv 2026-11-18 16:20 UTC): `scripts_tmp/rl_v9_three_then_two.sh` waits for the multi-file screening on ip-10-0-137-212, then restarts RL v9 at an update boundary on ip-10-0-237-45 + ip-10-0-233-1 + ip-10-0-137-212 (`scripts_tmp/rl_v9_reshape.sh`: STOP, requeue coordinator and workers from the next update, clear STOP). At 2026-11-19 02:19 UTC it moves RL v9 to ip-10-0-237-45 + ip-10-0-137-212, cancels ip-10-0-233-1 (job 102348, whose Slurm limit was also cut to end by ~03:30 UTC as a backstop) and sets the limit back to 2. The ProMax gold recheck is parked meanwhile; RL v9's 5-update validations queue until a node is free.
- **One mid-run validation at update 12** (Dhruv 2026-11-18 ~16:40 UTC): `scripts_tmp/rl_v9_val_update12.sh` hard-links update 12's policy into `kept/update_12`, moves RL v9 to ip-10-0-237-45 + ip-10-0-233-1 at the next update boundary, runs both 50-task validations on ip-10-0-137-212, then returns RL v9 to 3 nodes (if still before the 02:19 UTC drop). No other mid-run validations (the every-5 queueing loops had already ended); update 25 is validated at the end.
- **Back to 2 nodes; no update-12 validation** (2026-11-18 ~18:00 UTC): at ~17:29 UTC root-owned vLLM processes took all 8 GPUs of ip-10-0-233-1 inside our allocation, and RL v9's update 4 stalled waiting for that node's rollouts. RL v9 was restarted on ip-10-0-237-45 + ip-10-0-137-212 (partial update 4 set aside; ~35 min lost). Dhruv: work on two nodes only, drop the update-12 validation, run to update 25 and validate then. ip-10-0-233-1 released (job 102348 cancelled), limit 2; the 3-then-2 and update-12 schedulers stopped. Multi-file screening finished: 19 of 139 tasks had a varying partial-credit reward and joined the pool (209 → 202 active after retirements).
- **Third node ip-10-0-232-187 with 7 GPUs** (Dhruv 2026-11-18 ~18:40 UTC: "take this node, we can use the GPUs for faster rollouts"): probe at 18:35 UTC showed GPU 0 held outside Slurm (74.8 GB) and GPUs 1-7 empty, 461 GB Docker. Taken as job 102380 (`scripts/node_worker.sbatch` got an opt-in `ALLOW_BUSY_GPUS=0`); RL v9 serves there on GPUs 1-7 (`serving.gpus_by_node`) and moves to three rollout nodes at the next update boundary (`rl_v9_reshape.sh`). Other candidates at 18:35 UTC: ip-10-0-228-49 (~38 GB on all GPUs), ip-10-0-188-34 (~80 GB on all, 2 GB Docker), ip-10-0-233-1 (root's vLLM on all 8); five more had been allocated by others.
- **Drop to 2 nodes at 2026-11-19 02:24 UTC** (Dhruv 2026-11-18 ~19:20 UTC: "after next 7 hours, drop down to 2 nodes"): `scripts_tmp/rl_v9_drop_to_2.sh` moves RL v9 to ip-10-0-237-45 + ip-10-0-137-212 at the next update boundary, then cancels ip-10-0-232-187 (job 102380) and sets the limit to 2. Backstop: job 102380's Slurm limit ends it by ~04:25 UTC regardless.
- **Root-owned vLLM takes idle GPUs inside our jobs** (2026-11-18): after ip-10-0-233-1 (~17:29 UTC), it happened to ip-10-0-137-212 (~19:13 UTC) while RL v9's worker there waited between updates; update 6 stalled. `training/rl_loop.py` workers now hold their GPUs with placeholder processes while waiting for the next plan (`hold_gpus`/`release_gpus`). RL v9 restarted from update 6 on ip-10-0-237-45 + ip-10-0-232-187 (GPUs 1-7). ip-10-0-137-212 released (Dhruv), limit 2. A probe of every eligible idle node at 19:50 UTC found none with all GPUs free (ip-10-0-255-251 had only GPU 0 free). ip-10-0-232-187's job ends ~04:23 UTC (its time limit was cut by mistake at 19:24 and Slurm won't let a user raise it), so `scripts_tmp/rl_v9_before_232_expiry.sh` moves RL v9 to ip-10-0-237-45 alone at the first update boundary after 03:30 UTC.
- **ip-10-0-232-187 hand-over instead of shrinking to one node** (2026-11-19 ~02:00 UTC): the keeper queued a successor job for 102380 (ends ~04:23 UTC), but without `ALLOW_BUSY_GPUS=0` it would have refused the node (GPU 0 is someone else's); replaced by job 106378 with it. `scripts_tmp/rl_v9_handover_232.sh` queues a fresh RL v9 worker for that node at the update in progress once 102380 ends, so the coordinator only waits for that node's share to rerun; the 03:30 move-to-one-node step was cancelled. Probe at 01:53 UTC: no eligible idle node had all GPUs free (ip-10-0-255-251: GPU 1 only).
- **Validation of RL v9 update 10** (Dhruv 2026-11-19 ~02:40 UTC): both 50-task sets queued on ip-10-0-232-187 with `configs/validation_gpus1to7.json` (validation.json served on GPUs 1-7; the model sees the same), while RL v9 runs on ip-10-0-237-45 alone (`scripts_tmp/rl_v9_val_update10.sh`, reshapes at update boundaries); RL v9 returns to both nodes afterwards.
- **RL v9 stopped after update 14; full validation first** (Dhruv 2026-11-19 ~03:50 UTC): KL to update 25 crossed 0.05 at update 12 (0.058) while the own solve rate fell 81 → 69 → 58 over updates 10-12. RL v9 stopped (STOP set; learner state at update 14; restart items parked). Full validation sets (Python 102 tasks, non-Python 175 tasks, 3 runs each) queued for RL v9 update 10 (ip-10-0-232-187, GPUs 1-7) and RL v7 update 25 (ip-10-0-237-45), which had only 50-task validation; base has `val-base-scrubbed` and `val-base-nonpy-v1` on the same sets.

### RL v9 update 10 validation; RL v8 resumed (2026-11-19)
| 50 tasks × 3 | RL v9 u10 | RL v7 u25 | RL v8 u5 | v9u10 − v7u25 | v9u10 − v8u5 |
|---|---|---|---|---|---|
| Python | 49/150 (7 at step limit) | 54/150 | 55/150 | −3.3 pts (−8.7 to +2.0) | −4.0 (−10.7 to +2.0) |
| Non-Python | 59/148 (3) | 61/150 | 69/150 | −1.3 (−7.3 to +5.3) | **−6.7 (−13.3 to −0.7)** |
RL v9 (clipped 4-minibatch steps + KL 0.01 + partial credit + multi-file tasks + 64k) did not beat RL v7 update 25 by update 10, and RL v8 update 5 (old algorithm, stage-2 pool) beat it on non-Python. RL v9 stays stopped (learner state at update 14; kept 0, 5, 10). RL v7 update 25's full-validation run was stopped (not needed for the 50-task comparison). Dhruv: resume RL v8 from update 5 on both nodes; a research agent looks at why RL v9's changes hurt.
RL v8 resumed at update 6 (~04:50 UTC) on ip-10-0-237-45 + ip-10-0-232-187 (GPUs 1-7), algorithm unchanged; the teacher term was removed from the config because it timed out in every one of updates 0-5 (never contributed). Learner on fast fla kernels; workers hold their GPUs between updates.
- **RL v8 validation cadence** (2026-11-19 ~05:05 UTC; default proposed to Dhruv, following the research agent's advice to watch for drift): `scripts_tmp/rl_v8_val_cycle.sh` stops RL v8 after updates 10, 15, 20 and 25, runs the 50-task Python (ip-10-0-237-45) and non-Python (ip-10-0-232-187, GPUs 1-7) validations in parallel, appends paired comparisons with RL v7 update 25 and RL v8 update 5 to `rl-v8/val_cycle.tsv`, and resumes RL v8 on both nodes; it stays stopped after update 25.
- **RL v8b: small partial credit from update 11** (Dhruv 2026-11-19 ~06:45 UTC): RL v9's partial credit (cap 0.5) coincided with more partial fixes (24-26 → 48-54 per update), longer runs (mean steps 87 → 125) and more empty patches; Dhruv: keep partial credit but make it much smaller than a full fix. `training/rl_examples.py` takes `--partial-cap` (config `partial_cap`, default 0.5 as before); RL v8 switches to `reward: partial`, `partial_cap: 0.1` while stopped for update 10's validation (`scripts_tmp/rl_v8b_partial_from_11.sh`), so updates 1-10 are binary and 11+ (RL v8b) have a resolve worth at least 10x the best partial fix. Results from update 11 on are reported as RL v8b.
- **Another user's job on our node; RL v8 moves to ip-10-0-232-187** (2026-11-19): from ~08:43 UTC vansh.gupta's `train_midtrain.py` (outside Slurm) used all 8 GPUs of ip-10-0-237-45 (our job 101815). RL v8 update 10's rollouts finished (52/128 resolved) but its learner ran out of memory twice and the coordinator exited; the update-10 validation then waited forever for a checkpoint (deadlock). Not touching the other user's processes. Fix (Dhruv approved): update 10 trained on ip-10-0-232-187's GPUs 1-7 from the existing examples with the same step settings (`scripts_tmp/rl_v8_train_u10_on_232.sh`, 7 ranks; GPUs held by placeholders while the learner state copied from /home); both 50-task validations of update 10 run there; RL v8 then resumes there alone from update 11 (`RL_LEARNER_GPUS=1,...,7`, new in `training/rl_loop.py`), with the 0.1 partial-credit cap (RL v8b). ip-10-0-237-45 stays held.
- **New node ip-10-0-247-180** (Dhruv 2026-11-19 ~11:15 UTC: find another node to speed things up): a probe of all eligible idle nodes found it fully free (8 GPUs at 0 MiB, 239 GB Docker); taken as job 106768 (limit raised to 3 while ip-10-0-237-45 is unusable). Update 10's Python validation runs there in parallel with the non-Python one on ip-10-0-232-187; RL v8b then resumes from update 11 on ip-10-0-247-180 (coordinator + learner, 8 GPUs) + ip-10-0-232-187 (worker, GPUs 1-7) (`scripts_tmp/rl_v8_after_u10b.sh`).
- **RL v8 update 10 validation** (50 tasks × 3; Python on ip-10-0-247-180, non-Python on ip-10-0-232-187): Python 49/150 (−3.3 vs RL v7 u25, CI −8.7..+2.0; −4.0 vs RL v8 u5, −10.0..+1.3), median steps 78, 4 at step limit; non-Python 60/150 (−0.7 vs u25, −5.3..+4.0; −6.0 vs RL v8 u5, −12.7..−0.0), median 70, 6 at step limit. RL v8 lost its update-5 non-Python gain by update 10, like RL v9 at update 10 (49 / 59). Best by validation so far: RL v8 update 5 (55 / 69) and RL v7 update 25 (54 / 61).

### Validation noise, and the plan for the last 50 hours (2026-11-19 ~12:20 UTC)
Noise check (same-policy re-run simulation from per-task solve rates): a 50-task × 3 validation moves by SD ≈ 4 solved runs of 150 (2.5-2.7 pts), 95% band ±7-8 runs (±5 pts). Every checkpoint since RL v7 update 25 is within that band of it (z: RL v8 u5 Python +0.2 / non-Python +2.1; RL v8 u10 −1.2 / −0.3; RL v9 u10 −1.2 / −0.5; RL v7 u33 −1.7 / +0.5; u38 −1.9 / −1.1; base −4.1 / −2.9). Only ~17-21% of validation tasks have mixed outcomes, so checkpoints differ on 2-6 tasks. The earlier "update 10 lost the gain" readings were within noise.
Dhruv (50 h left for all experiments, then the project ends): (1) full validation (102 Python + 175 non-Python tasks × 3) of RL v8 update 5 and RL v7 update 25; (2) screen ~400 fresh training tasks with update 25 (4 runs) for a bigger pool; (3) RL v10 = RL v7/v8 algorithm, 32 tasks × 8 per update (2x), partial credit cap 0.1, pool = RL v8 pool + newly screened 1-3/4 tasks, from the better of the two by full validation (`configs/rl_v10.json`, `scripts_tmp/rl_v10_launch.sh` launches it automatically); (4) full validation of RL v10's best checkpoints and a final test run (needs sign-off). RL v8b stopped after update 10 for this.

### Why RL stopped improving after RL v7 update 25 (diagnosis, 2026-11-19)
- **RL v7 (from base) mostly learned to stop looping.** Its own rollout solve rate barely moved (updates 0-4: 72%, 10-14: 77%, 20-25: 76%) while runs at the step limit fell 8% → 1% and mean steps 80 → 63-74. Base looped heavily on held-out tasks (38 of 166 ProMax runs at the step limit vs 6 after RL), so removing loops is what produced the +19 / +21 test gains. RL v7's lower solve rate after update 26 came from adding 173 hard R2E tasks to the pool (logged 2026-11-16), not from a collapse (an earlier note said "collapse"; corrected).
- **After update 25, RL does not improve even the tasks it trains on.** Per task, policy at update k minus update 25's screening solve rate (same tasks, same sampling): RL v8 updates 0-2 +5.4 pts, 3-5 −2.3, 6-8 −0.1, 9-11 −3.8; RL v9 0-2 −11.3, 3-5 −3.5, 6-8 +1.7, 9-11 +2.2, 12-14 −17.5. Updates 0-2 are essentially update 25 itself, so ±10 pts is this measure's noise; no run shows a trend above it.
- **The optimisation budget is tiny.** One Adam step per update: RL v7 25 steps to update 25, RL v8 10 more, RL v9 60 (4 per update, which drifted). Published 4B SWE-RL runs take ~250-1000 steps (Arctic-SWE peaked at step ~250; FrogNano 5 × 200 updates). Rollouts cost ~50 min per 128 on two nodes, so in the remaining ~50 h we can afford ~40-50 more steps at most.
- **Conclusion:** the cheap, high-signal behaviour (loops / not finishing) was learned in ~25 steps; what remains (wrong or incomplete fixes) is a capability gap whose per-step signal at 16 tasks × 8 binary rollouts is too weak to show in the 10-15 steps we added. Validation since update 25 is within noise, consistent with this.
- **How far each run moved the policy (KL k3 per token, `rl-v9/kl_track.tsv`).** Update 25 → base is 0.016-0.027 (≈0.018): that distance is the whole +19 / +21 test gain. RL v8 = 10 single Adam steps, grad norm 0.09-0.25; RL v9 needed ~4 updates (16 steps) to reach KL 0.002 from update 25, so RL v8 moved roughly 5-10% of base → update 25 — too little to change anything measurable. RL v9 (4 PPO steps per update, partial reward 0.5) moved as far as base → update 25 by update 8 (0.018) and 5x by update 13 (0.09), but along the partial-credit reward: partly-fixed runs 26 → 48-54 of 128, mean steps 87 → 124, token-window truncations 47 → 66, full solves 54-77 → 32-36. **The two failure modes: RL v8 too little movement; RL v9 enough movement in the wrong direction (partial credit).** RL v9's training stats showed the drift at updates 4-5, ~8 updates before validation.
- RFT v1 (34/150 vs base 42) and SFT v3 from update 25 (19/149, 100 runs at the step limit) rule out learning from saved trajectories.
- **Node incident, 2026-11-19 ~12:43 UTC:** root-owned vLLM took all 8 GPUs on ip-10-0-247-180 (job 106768) in the minute between stopping RL v8b and starting the full validation; RL v8 update 5's full validation (030/031) and the node's screening share (040) failed at startup. The node stays held; 040 is requeued behind a wait for free GPUs. RL v10's auto-launch (`scripts_tmp/rl_v10_launch.sh`) is stopped pending a decision on its settings.

### Update 25 failure modes on the full validation sets, and two new findings (2026-11-19 evening)
`evals/failure_modes.py` on valfull-rl-v7-update_25 (Python 240 runs so far, 74 resolved; non-Python 214, 125 resolved): Python failures are 80% wrong fixes (no target test passes), step limit 4% (no exact loops), format 2%. Non-Python failures: wrong/partial fixes 59%, patch did not apply 16%, text instead of a diff 13%, empty patch 7%.
- **Validation image bug (chrono):** all 14 "patch did not apply" runs are `chronotope__chrono` tasks whose fix is in a file not tracked at the image's git HEAD (src/time_delta.rs, round.rs, date.rs, weekday.rs, datetime/tests.rs): `git diff HEAD` shows it as a new file, which can't apply. Correct fixes there score 0 for every checkpoint (chrono: 8 resolved, 14 such). Not in training: 0 of 8,288 RL v7-v9 rollouts had an unapplied new-file diff.
- **Real format failures:** text or empty submissions are 18 of 214 non-Python validation runs (8%) and 4 of 240 Python, and 3.5-5.5% of RL v8/v9 training rollouts (rewarded 0 like any failure).
- **Trainer/sampler mismatch:** rollouts since RL v6 are sampled at T 0.6 / top-p 0.95 / top-k 20, but `training/trainer.py` scores them with log_softmax at T 1 over the full vocabulary, so the optimized policy is not the sampling (and evaluation) policy. Nebius (2508.03501) saw this kind of mismatch degrade training after 5-10 iterations.

### RL v10 (queued 2026-11-19 ~18:30 UTC; Dhruv: "Yeah sure")
Config `configs/rl_v10.json`, run `/home/cs769_dhruv/runs/rl-v10`, from RL v7 update 25, RL v8's 190-task stage-2 pool, RL v7/v8 algorithm (one Adam step per update, 16 x 8, LR 1e-6, loop gate) plus:
- `logit_temperature: 0.6` → `trainer.py --sample-temperature 0.6`: log-probs are softmax(logits / 0.6), the policy that samples and is evaluated (top-p/top-k truncation still not reproduced).
- binary reward, no partial credit; `invalid_reward: -1` → `rl_examples.py --invalid-reward -1` for an unresolved run whose submission has no `@@` hunk. Dry run on RL v9 update 13: 24 of 128 invalid; usable tasks 9 → 13.
- No training step cap (Dhruv: a 100-step cap would teach early wrong submissions; 16-17% of update 25's validation solves take > 100 steps).
Runs on ip-10-0-232-187 alone (GPUs 1-7) after update 25's non-Python full validation; ip-10-0-247-180 waits for root's vLLM to leave, then holds its GPUs (`040-hold-gpus`) for RL v10 to add as a worker. The 400-task screening is parked (more RL time instead). Full validation planned at about updates 10, 20, 30; update 25 stays the final model unless a checkpoint beats it with a CI above zero.
- **Temperature 1.0 from update 3** (Dhruv 2026-11-19 ~19:55 UTC: keep −1 for a submission with no diff; raise the temperature to 1.0): `configs/rl_v10.json` `sampling.temperature` 1.0 and `logit_temperature` 1.0, so rollouts sample at 1.0 and the trainer scores at 1.0 (top-p 0.95 / top-k 20 unchanged). The coordinator reads the config at the start of each update, so updates 0-2 are at 0.6 (sampled and scored) and 3+ at 1.0. Validation and test runs stay at 0.6, as for base. To watch: RL v2-v5 trained at 1.0 and didn't see the loops that appeared at 0.6, so validation step-limit counts are checked at each validation.
- **All three jobs cancelled by root** (2026-11-20 ~05:17 UTC, `CANCELLED by 0`: 106378 ip-10-0-232-187, 106768 ip-10-0-247-180, 101815 ip-10-0-237-45). RL v10 stopped during update 14 (learner state saved after update 13; kept 0, 5, 10). The keeper got ip-10-0-150-127 (job 106939) at 06:27 UTC, but root-owned vLLM took all 8 of its GPUs at ~06:42 while its worker idled, because RL v10's queue item was pinned to ip-10-0-232-187. Fix: `scripts/when_gpus_free.sh` (an item waits for all 8 GPUs, or GPUs 1-7, to be free on whatever node runs it) and `RL_SERVING_GPUS` in `training/rl_loop.py`; queue items are no longer pinned to a node.
- **RL v10 training stats through update 13:** updates 0-2 (T 0.6) solved 59/73/69 of 128, mean steps 84-89, invalid submissions 1/5/0. Updates 3-13 (T 1.0) solved 51/53/51/53/49/60/53/49/42/46/41, mean steps 97-130, invalid 5-17 per update (not falling under the −1 reward), partly-fixed 24 → 62. Part of the drop is the hotter sampler itself, and each update draws 16 different tasks from a pool whose easiest tasks retire, so these numbers can't separate drift from harder tasks. Next: 50-task validation of RL v10 update 10 at 0.6 (`020`/`021`), then RL v10 resumes (`050`).

### Final model and held-out check (2026-11-20)
- **RL v10 update 10 validation** (50 × 3, temperature 0.6): Python 47/150 (−4.7 vs RL v7 update 25, CI −10.0..+0.7); non-Python 60/150 (−0.7, −6.7..+4.7; −6.0 vs RL v8 update 5, −12.7..−0.7). RL v10 stopped (STOP; coordinator item parked).
- **Final model: RL v8 update 5** (Dhruv ~09:30 UTC). Test run #5 (`test-v3-rl-v8-update_5`, Verified + Multilingual, EvalScope, same settings as run 2) started 09:49 UTC on ip-10-0-232-187 (GPUs 1-7).
- **Held-out multi-language check, `heldout_ml_v1`** (Dhruv: worry about overfitting to our setup; new data in a new harness, all languages): 293 tasks from Multi-SWE-bench (mini + full, pinned) and SWE-bench Pro public (pinned), ~40 per language (C++ 13: the only held-out C++ repos), seed 769, only from repos that are neither SWE-bench test repos nor in any training set (`data/build_heldout_multilang.py`, `configs/tasks/heldout_ml_v1.txt`). Multi-SWE-bench's own Python tasks are SWE-bench Verified tasks, so Python comes from SWE-bench Pro. Evaluation-only, like the test suites.
- Harness: stock OpenHands (pinned, as in run 1) via its own `multiswebench`/`swebenchpro` adapters, through `evals/openhands_heldout.py`. Environment fixes found in a smoke test, none changing what the model sees: Multi-SWE-bench tasks use the per-task `:pr-<number>` image (the adapter's repo-level `:base` image is never checked out to the task's base commit); `SDK_SHA` short so SWE-bench Pro image tags stay under Docker's 128 characters; Multi-SWE-bench condenser settings passed as the SDK's documented defaults (240 / 2), which its command otherwise passes as empty. Base and RL v8 update 5 both run it after test run #5 (Dhruv: test run first).
- **Held-out check moved to EvalScope (option B, Dhruv 2026-11-20 ~20:00 UTC).** The OpenHands run was stopped: about half its task runs failed before the agent started (sandbox-image builds collided inside one process, then the shared Docker disk on ip-10-0-150-127 filled, and some OpenHands images fail an apt step); graded so far was base 0/9 vs 0/10 on Go and 2/8 vs 1/13 on Java, too few to mean anything. Option B runs the same 293 heldout_ml_v1 tasks in our EvalScope harness (new data, same harness as the test runs): `data/build_heldout_evalscope.py` writes swe_image rows; `evals/grade_image_task.py` gains `grade_msb` (Multi-SWE-bench's own harness on one patch, OpenHands' adapter settings, published per-task image) and `grade_swebench_pro` (as SWE-bench Pro's swe_bench_pro_eval.py: Dockerfile ENVs, before_repo_set_cmd, run_script.sh, parser.py; resolved = all FAIL_TO_PASS and PASS_TO_PASS PASSED; the pinned dataset's command applies /tests/test_patch.patch, which the images lack, so the task's test patch is put there). Gold/no-fix check: Multi-SWE-bench cli__cli-5671 and SWE-bench Pro ansible-106909 both resolved with the reference fix and unresolved without it. Config `configs/heldout_ml_v1_evalscope.json` (test_promax_v1.json's agent settings); RL v8 update 5 then base, sandboxes on ip-10-0-150-127, models served on ip-10-0-232-187 (`scripts/serve_two_models.sh`).
- ip-10-0-150-127 was lost for a few minutes (~20:15 UTC): moving a running queue item's file crashed its node worker and ended job 106939; retaken as job 114156 (`scripts/node_worker.sbatch` takes `MIN_DOCKER_GB`).

### Held-out multi-language check, heldout_ml_v1 in EvalScope (2026-11-21, provisional at ~10:15 UTC)
293 held-out tasks (Multi-SWE-bench 213 + SWE-bench Pro 80; none from SWE-bench test repos or any training repo), same agent settings as the test runs (bash only, 250 steps, 0.6/0.95/20, 2 h per task). Models served side by side on ip-10-0-232-187 (`scripts/serve_two_models.sh`); runs `heldout-ml-v1-evalscope-{rl-v8-u5,base}`. Graders checked against the reference fix (resolved) and no fix (unresolved) on one task each.

Paired over the 274 tasks both models have graded (RL v8 update 5 284/293 graded, base 279/293):

| | RL v8 update 5 | Base | Paired gain (95% CI) |
|---|---|---|---|
| All 274 | 38 (13.9%) | 19 (6.9%) | +6.9 pts (+3.3 to +10.9); solved only by v8u5 25, only by base 6 |
| Multi-SWE-bench (208) | 38 | 19 | +9.1 (+4.3 to +14.4) |
| SWE-bench Pro (66) | 0 | 0 | 0 (floor: too hard for a 4B model) |

By language (paired tasks, v8u5 / base): Rust 11/1 (40), Java 10/9 (40), TypeScript 7/5 (40), JavaScript 4/1 (28), C 3/1 (35), Go 2/1 (38), C++ 1/1 (13), Python 0/0 (40, all SWE-bench Pro).

Infrastructure notes: the OpenHands version of this check was abandoned (sandbox builds collided inside one process, disk filled; option B moved it to EvalScope). In EvalScope the shared Docker disks repeatedly filled: images up to ~10 GB (Material-UI, teleport), build cache from sandbox prep, and Multi-SWE-bench's ponyc grading containers (5-7 GB each, left behind after exit; runs stopped mid-grading left them running as orphans). `evals/scrub_git.sh` gained a fix for old git (ponyc images, Ubuntu 16.04) whose `git gc` failed on a dangling origin/HEAD. Every stop was resumed with `--retry-crashed`; no graded result was rerun.

**heldout_ml_v1 final (2026-11-21 ~12:30 UTC):** base 293/293 graded; RL v8 update 5 292/293 (ponylang__ponyc-3293 still grading after repeated orphaned gradings; counted as a failure). Over all 293 tasks, missing counted as failures:

| | RL v8 update 5 | Base | Paired gain (95% CI) |
|---|---|---|---|
| All 293 | 39 (13.3%) | 19 (6.5%) | **+6.8 pts (+3.1 to +10.6)**; only v8u5 26, only base 6 |
| Multi-SWE-bench (213) | 39 | 19 | +9.4 (+4.2 to +14.6) |
| SWE-bench Pro (80) | 0 | 0 | 0 (floor) |

By language (v8u5 / base, 40 tasks each unless noted): Rust 11/1, Java 10/9, TypeScript 7/5, C 4/1, JavaScript 4/1, Go 2/1, C++ 1/1 (13), Python 0/0 (all SWE-bench Pro). The gain over base holds on new repos and languages in the same harness, smaller in absolute terms than on SWE-bench (+22) because these tasks are harder (base 6.5% here vs 32.8% on Verified).
