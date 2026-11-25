# Long-Horizon Agentic RL for a 4B Coding Agent: Project Report

**CS769 Course Project, Project 2A (Coding Agents).** Post-training Qwen3.5-4B with agentic reinforcement learning to improve SWE-bench Verified and SWE-bench Multilingual in a bash-only EvalScope agent harness.

- **Team:** Dhruv Savot (PI, makes the decisions; called "Dhruv" below) and one teammate who shares the compute allocation. Engineering, runs and analysis were carried out by Claude Code sessions working for Dhruv; in this report "the assistant" means those sessions. Unless stated otherwise, the assistant proposed a change and Dhruv approved it. Decisions Dhruv made himself are quoted in his own words where the transcripts preserve them.
- **Period:** 2026-11-01 (project brief) to 2026-11-21 ~12:40 UTC (Dhruv declared the project complete and all compute was released).
- **Post-course checks:** 2026-11-22 to 2026-11-23 ~17:25 IST (§12), stopped at Dhruv's request with all compute released. They changed the headline: see the correction at the top of §0.
- **Later additions (no new runs):** token cost per task, 2026-11-24 (§12.7); the reward-vs-validation lessons, 2026-11-25 (§11.4, lessons 6–7). Appendix E.5 lists what changed.
- **Written:** 2026-11-21, from the repository (`CLAUDE.md`, `results/*.md`, `research_notes/*.md`, `configs/`, code), the run directories under `/home/cs769_dhruv/runs/` and `/fsx/dhruv.savot/CS769_Runs/`, the auto-memory notes, and the 12 session transcripts (2026-11-01 to 2026-11-21). All times are UTC. Where sources disagree, both values are given. Anything not checkable is marked **(unverified)**.

**Reading guide:** §0 is self-contained: results, the final recipe, a glossary, the base yardsticks and a one-line summary of every run. §§3–9 follow the project in time. §2 (infrastructure) and the appendices are reference material, and readers interested only in the science can skip them. Corrections made after review are listed in Appendix E.2–E.4, and post-course changes in E.5.

---

## 0. Summary

> **Correction, 2026-11-23 (test run #6, §12.3).** The headline gain below (+21.8 Verified, +22.3 Multilingual) is measured against base at T 0.6, the model card's coding setting. In this bash-only harness base loops at T 0.6. Run at **T 1.0** (top-p 0.95, top-k 20, no penalty) with everything else identical, base scores **251/500 = 50.2% on Verified and 103/300 = 34.3% on Multilingual**. Against that baseline the final model gains **+4.4 points on Verified (+0.6 to +8.4)** and **+3.3 on Multilingual (−2.0 to +8.7)**. RL v7 update 25 gains +1.6 (−2.4 to +5.6) and +2.3 (−3.0 to +7.7). About 80% of the headline gain was therefore a sampling effect: base stops looping at higher temperature. What RL adds over the best base setting found is a small Verified gain, a non-significant Multilingual gain, and a model that works at T 0.6, where base fails. The final model run at T 1.0 is no better than base at T 1.0, on validation and on the test suites (test run #7: 48.4% / 29.0%; §12.3), so final-at-T 0.6 vs base-at-T 1.0 (+4.4 / +3.3) is the fair, best-vs-best comparison. The held-out (+6.8) and ProMax comparisons also used base at T 0.6 and are subject to the same caveat.

**Final model: RL v8 update 5** (`/home/cs769_dhruv/runs/rl-v8/kept/update_5`, a link into `rl-v8/update_5/policy`). It is base Qwen3.5-4B after:
- **26 single Adam steps of RL v7** (updates 0–25; `kept/update_N` is the policy *after* training on update N's rollouts, so update 25 = 26 steps);
- **6 more steps of RL v8** (updates 0–5) on a harder "stage-2" task pool screened with update 25.

That is **32 optimizer steps in total**. Dhruv chose it on 50-task validation on 2026-11-20 (his message at 09:25 UTC; `results/test_runs.md` says ~09:30), before its test run. That choice overrode the selection rule the run plan had written down and the assistant's recommendation (§8.4).

| Benchmark (EvalScope, bash-only, 250 steps, T 0.6) | Base Qwen3.5-4B | RL v7 update 25 | **RL v8 update 5 (final)** | Final vs base, paired 95% CI |
|---|---|---|---|---|
| SWE-bench Verified (500) | 164 = 32.8% | 259 = 51.8% | **273 = 54.6%** | **+21.8 pts** (+17.4 to +26.2) |
| SWE-bench Multilingual (300) | 46 = 15.3% | 110 = 36.7% | **113 = 37.7%** | **+22.3 pts** (+17.0 to +27.7) |
| Held-out `heldout_ml_v1` (293; Multi-SWE-bench 213 + SWE-bench Pro 80; 8 languages; no test or training repos) | 19 = 6.5% | not run | **39 = 13.3%** | **+6.8 pts** (+3.1 to +10.6) |
| SWE-Bench ProMax (170) | 25 = 14.7% | 28 = 16.5% (+1.8, CI −2.4 to +5.9) | not run | |

Every denominator is the full suite; crashes, timeouts and empty patches count as failures. The CIs are paired bootstrap over tasks (`evals/paired_bootstrap.py`, 10,000 resamples). Run IDs are in §10.

**What produced the gain.** The RL v7 recipe as a whole, from base:
- on-policy policy gradient with a leave-one-out (RLOO-style) advantage and a binary execution-graded reward;
- rollouts sampled with the evaluation sampler and step budget (T 0.6 / top-p 0.95 / top-k 20, 250 steps);
- every run trained, with a step-limit hit counted as a failure;
- a training-only **loop gate** (4 identical consecutive commands: reward 0, cut, −1.0 weight on the loop tokens);
- a **teacher term**: on-policy distillation from Qwen3.6-27B at coefficient 0.25, on failed runs only. It was active in every RL v7 update, covering 0.16–1.15M tokens per update.

Two differences from evaluation remained:
- rollouts were capped at 1 h from update 4, and capped runs were dropped as crashes rather than scored as failures;
- training sees only the first 48k tokens of each segment, while evaluation allows a 262k context.

No ablation was run, so the contribution of each piece is unknown:
- The loop **penalty** acted only in updates 0–7 (`loop_tokens` > 0). After that the gate zeroed the reward of 1–4 runs per update until update 13, fired on 1 run in update 14, and on none in updates 15–34 (it fired again from update 35).
- The teacher's own ablation (RL v7b) never ran.

What the recipe taught is clear from behaviour, which changed far more than capability. The base model loops until the step limit, writes runaway thinking turns and often never submits. The trained model rarely does any of these:

| | Verified | Multilingual | Held-out |
|---|---|---|---|
| Empty patches, base → final | 124 → 3 | 80 → 5 | 143 → 32 |

**What did not work** (all negative or within noise):
- Four SFT attempts on teacher traces (Open-SWE-Traces, Qwen3.8-27B / Qwen3.8-Flash-Next). All brought the looping back.
- Rejection-sampling SFT (RFT v1) on the base model's own successes. It lost to base, without extra looping.
- RL at temperature 1.0 with a 100-step training limit (RL v2) or adaptive 150→250-step limits (RL v3). Neither saw the evaluation-time loops.
- Masking step-limit runs out of training (RL v4). It taught looping.
- Multi-step PPO updates with 0.5-capped partial credit (RL v9). The policy drifted towards long, partly fixed runs: more tests passed while full solves fell, and binary validation could not see the reward it was optimizing (§11.4, lessons 6–7).
- Temperature-matched scoring and a −1 reward for invalid submissions, sampled at T 1.0 (RL v10). No gain within 11 updates.

**Unresolved:** the teacher term. It was on in RL v5 and RL v7 (so it is part of the run that worked) and nominally in RL v8, where it timed out in every update and contributed nothing. Its effect was never isolated.

After RL v7 update 25, no checkpoint beat it beyond validation noise (±5 pts). RL v8 update 5's +2.8 / +1.0 over update 25 on the test suites is also within noise.

**Main lessons** (details in §11.4; its lesson numbers are given in brackets):
1. Make training rollouts behave like evaluation, so the dominant evaluation failure (loops at T 0.6) is seen and penalized (lesson 1).
2. Never make a failure mode free. Masking step-limit runs taught looping (lesson 2).
3. **Validate with the same measure you reward** (Dhruv's remark). Test-level partial credit (RL v9) raised the number of passing tests in unresolved runs while full solves fell, and binary validation saw only the fall. This is not a controlled result. With the task mix controlled, the rise in partial fixes holds (+6.8 per 100 rollouts), but most of the fall in full solves is task mix (lessons 6–7, §7.10).
4. SFT on short, resolved-only teacher traces repeatedly made this 4B model loop. The cause is a hypothesis (lesson 4).
5. 26–32 optimizer steps bought a behavioural gain but no measurable capability gain. Published 4B SWE-RL runs use 250–1,000 steps. That budget is a plausible cause of the plateau, not a proven one (§11.1; lesson 9).
6. The infrastructure dominated the schedule: node loss, shared Docker disks, GPUs taken by root's vLLM, Docker Hub limits and unattended failures (lesson 11).

### 0.1 The final model's recipe in one place
| Item | Phase 1: RL v7, updates 0–25 (26 steps) | Phase 2: RL v8, updates 0–5 (6 steps) |
|---|---|---|
| Start policy | Base Qwen3.5-4B @ `851bf6e` | `rl-v7/kept/update_25` |
| Dates (UTC) | 2026-11-13 ~03:30 → update 25 trained 2026-11-15 ~04:00. About 48 h wall-clock, including an ~11 h stall on a full root disk and several node moves | 2026-11-17 ~23:40 → update 5 trained 2026-11-18 ~11:45. Paused 08:27–~10:00 for ProMax on its node |
| Pool | `rl-v5/pool.txt`, 306 tasks: R2E-Gym 225 solved 1–2 of 2 by base, SWE-rebench 2, SWE-smith Java/Go 79. Fixes touch ~1.5 files. The 173 hard tasks were added only at update 29, after update 25 | Stage-2 pool, 146 → 190 tasks that update 25 solves sometimes: Python 95 (R2E), Rust 33, JS 28, Java 21, Go 10, TS 3 |
| Batch | 16 tasks × 8 rollouts (update 8: 56; update 25: 80 rollouts, 43 examples) | 16 × 8 |
| Sampling, budget | T 0.6, top-p 0.95, top-k 20; 250 steps; 1 h cap per rollout from update 4 | Same |
| Images | Future git history scrubbed | Same |
| Reward | Binary (resolved = all fail-to-pass pass and no pass-to-pass breaks, graded on a fresh container with tests restored); crashed rollouts left out | Binary |
| Advantage, loss | Leave-one-out mean baseline, no std; token-mean policy gradient over the update; groups with one reward dropped from update 6 | Same |
| Loop gate | 4 identical commands → reward 0, cut; −1.0 weight on loop tokens. Active tokens in updates 0–7 only | Configured; loop tokens only in update 3 (3,039) |
| Teacher (OPD) | Qwen3.6-27B @ `8f33b989`, coefficient 0.25, clip ±3, failed runs only, not in loops; 0.16–1.15M tokens per update | Configured at 0.25 but **timed out every update** (0 tokens), so outcome-only in effect |
| Optimizer | Pure Adam (`OffloadedAdamW`: β1 0.9, β2 0.98, ε 1e-15, **no weight decay**), LR 1e-6 constant, gradient clip 1.0, one step per update | Same |
| Token window | First 48k tokens of each segment (split at nudge turns) | Same |
| Kernels | Slow PyTorch reference linear attention (fla missing) | Updates 0–3 slow; updates 4–5 fla `chunk_gated_delta_rule` (learner 1,500 s → ~200–240 s). `causal_conv1d` stayed on its reference fallback throughout |
| Nodes | ip-10-0-215-33, ip-10-0-252-170, ip-10-0-133-47, ip-10-0-136-253, ip-10-0-130-183 at various times | ip-10-0-237-45, plus ip-10-0-130-183 until ~01:20 on 11-18 |
| Seeds | Task sampler `random.Random(769 + update)`; vLLM sampling unseeded; trainer `--seed 0` affects SFT batching only | Same |
| Configs | `configs/rl_v7.json`, `rl_v7_nodeB.json` | **Use `rl-v8/update_5/config_ip-10-0-237-45.json`**. `configs/rl_v8_stage2.json` was edited in place later (reward partial, cap 0.1) and no longer matches |
| Checkpoint | `rl-v7/kept/update_25` | `rl-v8/kept/update_5`; SHA-256 of the 37 shards concatenated in name order: see §10 |

### 0.2 Glossary
| Term | Meaning |
|---|---|
| update N, uN | One RL iteration: rollouts from the current policy, then one optimizer step. `update_N/policy` (= `kept/update_N` for multiples of 5) is the policy after training on update N's rollouts. Update N's rollouts come from `update_{N-1}/policy` |
| kept | Every 5th policy, preserved for validation |
| pool, resident | Candidate training tasks for an RL run; the subset whose images are on a node |
| retire | Removing a task from the pool once all 8 rollouts solve it, or after 3 updates in a row with all 8 failed |
| screening | Running a fixed policy several times per candidate task to measure its solve rate (pass@k) before RL |
| mixed task / group with signal | A task with some, but not all, rollouts resolved. Only these give a non-zero leave-one-out advantage |
| stage 2 | RL from update 25 on tasks update 25 solves sometimes (after Nebius' two-stage curriculum) |
| loop gate | Training-only rule: 4 identical commands in a row → reward 0, run cut, negative weight on loop tokens |
| runaway thinking turn | An assistant turn over 60k characters of repeated reasoning, with no tool call, ending at the 32k-token output cap |
| nudge | EvalScope's reminder message after a turn with no tool call; RL segments are split at nudges |
| OPD / teacher term | On-policy distillation: per-token weight += coefficient × clip(teacher log-prob − student log-prob) on the student's own rollouts |
| k1, k3 | KL estimators: k1 = mean log-ratio; k3 = non-negative estimator. Used to track drift from base or update 25 |
| val50, 50 × 3 | The 50-task Python or non-Python validation subset, 3 runs per task (150 runs) |
| valfull | Full validation sets: Python 102 × 3, non-Python 175 × 3 |
| pooled base | Base's two 50-task validation runs pooled (300 runs) |
| scrub | Rebuilding a task image so git holds no history past the task's base commit |
| test run #N | A logged run on SWE-bench Verified / Multilingual / ProMax, counted toward the team total |

### 0.3 Which base number each comparison uses
| Comparison | Base yardstick | Source |
|---|---|---|
| Test suites | Verified 164/500, Multilingual 46/300 (run 1, EvalScope, single run) | `baseline-v1` |
| Python val50, until 2026-11-12 | 42/150 = 28.0% (rescored from `val-base-scrubbed`) | §4.2 |
| Python val50, from 2026-11-13 | **Pooled 79/300 = 26.3%** (42/150 + rerun 37/150) | `val50-base-rerun-20261113` |
| Non-Python val50, until 2026-11-12 | 51/150 = 34.0% | `val-base-nonpy-v1` (rescored) |
| Non-Python val50, from 2026-11-13 | **Pooled 101/300 = 33.7%** (51 + 50) | `val50-nonpy-base-rerun-20261113` |
| Python valfull | 87/306 = 28.4% (3 runs, scrubbed images) | `val-base-scrubbed` |
| Non-Python valfull | 194/525 = 37.0% | `val-base-nonpy-v1` |
| SFT v3 comparison (§6.5) | "base 38/149 (34)", quoted in the post-training log. It matches no base run directory (val50 original 42/150 with 36 step-limit hits; rerun 37/150 with 37). **Unexplained**; probably a rescore at an intermediate point | post_training_log.md |
| ProMax | 25/170 (run 3) | `promax-v1-base` |
| Held-out | 19/293 | `heldout-ml-v1-evalscope-base` |

**Incomplete denominators** (e.g. 59/148, 19/149) were reported over graded runs. Where comparisons are paired, missing runs are dropped from both sides; in full-suite numbers they count as failures.

### 0.4 Every run in one table: hypothesis, change, result, why stopped
| Run | Hypothesis / reason | Main change | Result | Why stopped |
|---|---|---|---|---|
| SFT v1 (11-04) | SFT on strong-teacher bash traces gives quick gains and language coverage | ~3k Qwen3.8-27B traces, 1 epoch, LR 1e-5, 48k | Python 15.7–18.3% vs 28.4% base; loops | Below base |
| RL v1 (11-04) | Test the RL loop from base | 40 pandas/dask tasks, T 0.6, binary | 65–85/128 in training, never validated | Dhruv: wait for SFT; recipe differed from papers |
| RL v2 A/B (11-07) | Published recipe: T 1.0, bigger multilingual pool; arm B partial credit | T 1.0, 100 steps, 308 tasks | u10 −1.0, u15 −3.3 (Python full) | No gain; 100-step limit taught early wrong submissions |
| RL v3 (11-10) | Too-small updates; no signal on hard tasks | LR 3e-6, adaptive 150→250 steps | u5 = u0 (41/150) | Outage; superseded by RL v4 |
| RFT v1 (11-11) | Low-risk self-distillation | 592 own resolved runs, 2 epochs | 34/150 vs 42 | Below base |
| RL v4 (11-11) | Truncation and step-limit zeros teach early submission | Mask step-limit and overlong unresolved runs; LR 2e-6; hard pool from u12 | Collapsed into loops; val −3 to −5 | Looping |
| RL v5 (11-12) | Step-limit = failure; 250 steps; R2E data; teacher signal | Every run trained, OPD 0.5 | u5 −4.0 / −3.3 | T 1.0 never shows evaluation loops (§7.7) |
| **RL v7** (11-13) | Sample like evaluation; penalize loops | T 0.6, loop gate, OPD 0.25 on failed runs | **u25 +9.7 / +7.0 on val; +19.0 / +21.3 on test** | Hard tasks added at u29 coincided with decline; Dhruv chose u25 |
| SFT v2 (11-16) | Papers: large teacher SFT first | 11.9k traces, 2 epochs, LR 5e-5, 64k, from base | 16.0% / 22.0%; loops | Below base; should have started from u25 |
| SFT v3 (11-18) | TS/JS/Rust get no RL signal | 3.8k TS/JS/Rust traces + 10% u25 replay, from u25 | 12.8% Python, 100/149 at step limit | Loops |
| **RL v8** (11-17) | Stage-2 pool of mixed tasks targets u25's failures | Pool screened with u25 | **u5 Python 55, non-Python 69 /150; test +21.8 / +22.3** | Paused for RL v9 (decided before u5's validation), resumed, stopped after u10 for the 50-hour plan |
| RL v9 (11-18) | More learning per batch; reward partial and multi-file progress | 4 PPO minibatches, KL 0.01, partial 0.5, 64k | u10 −3.3 / −1.3 vs u25; KL drift; with the task mix controlled, partly fixed runs +6.8 per 100 above u25's rate by u10–14 (binary RL v8: ±1.2), full solves level until u13–14 (§7.10) | KL > 0.05; Dhruv stopped it |
| RL v10 (11-19) | Fix sampler/trainer mismatch; punish invalid output; T 1.0 like the papers | Logit temperature, −1 invalid, T 1.0 from u3 | u10 −4.7 / −0.7 vs u25 | No gain; final model chosen |

---

## 1. Problem, scope and rules

### 1.1 Brief and goal
- Project brief (pasted by Dhruv, 2026-11-01 20:49): "Frontier Agentic Reinforcement Learning for Long-Horizon Software Engineering and Coding Agents". It names BharatGen's foundation models; the team chose **Qwen3.5-4B** as the target, and BharatGen is background only.
- Goal (CLAUDE.md): post-train Qwen3.5-4B with long-horizon agentic RL to get as close to the state of the art as possible on coding-agent benchmarks, with every step a reproducible pipeline. The aim became a "publishable result" (Dhruv, 2026-11-07 12:59: "I believe that we can produce a publishable result by the end of this project").
- **Success = the model's own gain over base Qwen3.5-4B in the same harness and budgets** (Dhruv, 2026-11-01 21:49: "We only want to know how much better performance we can get through the model itself. that's why we use a minimal harness like Evalscope so that Harness-specific increments dont pollute the result"; 22:21: "We onnly care about the model's gain"). Comparisons with other models were dropped (decision logged 2026-11-01).

### 1.2 Target model
`Qwen/Qwen3.5-4B`:
- Apache-2.0; class `Qwen3_5ForConditionalGeneration` (multimodal, used text-only with `--language-model-only`); 32 layers; hidden size 2560; `max_position_embeddings` 262,144.
- Pinned to revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` at `/fsx/dhruv.savot/CS769_Models/Qwen3.5-4B` (9.3 GB).
- Served with vLLM 0.30.0: `--max-model-len 262144 --language-model-only --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --override-generation-config {"max_new_tokens":32768}`.

### 1.3 Benchmarks and how the scope changed
| Date | Decision | Who | Reasoning |
|---|---|---|---|
| 2026-11-01 21:49 | BIRD "off limits" for evaluation. Splits kept separate in one umbrella data folder outside the repo, to be published to Hugging Face | Dhruv | Keep test data clean; datasets don't belong on GitHub |
| 2026-11-01 22:21 | BIRD Mini-Dev briefly kept as validation, the rest of BIRD for training; use "the agentic variant"; deadline "in next 2 weeks"; data must be public or synthetic | Dhruv | |
| 2026-11-02 01:06 | **BIRD dropped entirely. Benchmarks: SWE-bench Verified and Multilingual only** | Dhruv ("Nevermind, we'll drop Bird at all") | Focus |
| 2026-11-01/02 | Only the `_agentic` EvalScope variants (`swe_bench_verified_agentic`, `swe_bench_multilingual_agentic`) | Assistant, accepted | The non-agentic `swe_bench_verified` gives oracle context and one turn, so it does not measure agent behaviour |

| Suite | Size | Content | Graded by |
|---|---|---|---|
| SWE-bench Verified (`princeton-nlp/SWE-bench_Verified`, test) | 500 | 12 Python repos | Fail-to-pass and pass-to-pass tests |
| SWE-bench Multilingual (`SWE-bench/SWE-bench_Multilingual`, test) | 300 | 41 repos (EvalScope docs say 42), 9 languages: C, C++, Go, Java, JavaScript, TypeScript, PHP, Ruby, Rust | Same |

**Dataset revisions.** No revision pin was written into the configs. The local Hugging Face cache used by EvalScope holds `princeton-nlp/SWE-bench_Verified` snapshot `c104f840cc67f8b6eec6f759ebc8b2693d585d4a` and `SWE-bench/SWE-bench_Multilingual` snapshot `846e647b9f33c0b51b739d005d13d85493c9af09`. These are presumed to be the revisions every test run used: the 2026-11-13 harness check found the dataset digest unchanged. The run manifests do not record them **(partly unverified)**.

**Requests of 2026-11-03 and what happened to them:**
- 07:30, Dhruv: "we need to introduce C, C++ and Ruby into the mix as well. Can we do that through SFT here? And for wrong patches, RL should be the main point of focus right?"
  - The assistant found no ready-made traces: Open-SWE-Traces has 220 C, 86 C++ and 0 Ruby. It said generating traces with the teacher would be needed. That was never done.
  - C, C++ and Ruby entered **validation** only (2026-11-07) and a handful of SWE-rebench RL tasks.
  - The final model was trained on Python (R2E-Gym), Go and Java tasks and, in stage 2, Rust, JS and TS tasks. Its pool held essentially no Ruby, C or C++: one Ruby task (`ruby__bigdecimal-243`), one C++ task (`mavlink__mavsdk-2595`) and no C or PHP. Yet it improved on Ruby (5 → 18 of 44), PHP (6 → 20) and C/C++ (5 → 14) on Multilingual. This is consistent with the reliability explanation in §0 and §11.1 (§8.6).
- 09:37, Dhruv: "we need to include Birdbench as well as Other languages". BIRD had been dropped on 11-02. The assistant budgeted about 30 GPU-h for BIRD SQL traces in its estimate, but no BIRD data was ever built or used. BIRD stayed out of scope per the 11-02 decision. No later explicit re-drop is recorded **(unverified)**.
- 09:42: the assistant forecast **+5 to +12 on Verified and +1 to +6 on Multilingual for RL alone**. The outcome, +21.8 and +22.3, far exceeded it, mostly through the reliability gain the forecast did not anticipate.

### 1.4 Harness decisions
| Date | Decision | Who | Alternatives and reasoning |
|---|---|---|---|
| 2026-11-01 21:49 | EvalScope (minimal) as the primary harness | Dhruv | Harness-specific gains must not pollute the model gain |
| 2026-11-01 22:21–22:33 | A second, "tuned" harness alongside it: first **OpenCode** | Dhruv | Shows whether the gain holds in a realistic harness. OpenCode's smoke results (job 52227) were dropped with it |
| 2026-11-02 01:02 | **No harness tuning at all**; use stock **OpenHands** as the second harness | Dhruv ("we dont tune according to the harneess to all, because this pollutes the results. We'll use OpenHands") | Tuning a harness pollutes the result |
| 2026-11-02 22:31 | **Test runs in EvalScope only from now on**; OpenHands' baseline stays on record | Dhruv ("Seeing the results, we can conclude that both harnesses perform almost similarly. So going forward, we are just going to use Evalscope") | The assistant warned that at that moment 167 OpenHands jobs were still unfinished, so "similar" was not yet established. The final numbers (§3) showed Verified close (32.8 vs 30.2) and OpenHands +5.4 on Multilingual, so the decision stood |
| 2026-11-20 10:07 | Held-out generality check: "Not a new harness, but a new dataset ... Lets try another harness, and another whole new dataset" | Dhruv | Concern about overfitting "our current setup" (§9) |
| 2026-11-20 20:04 | Held-out check moved from OpenHands to EvalScope ("option B") | Dhruv ("I'd go with B") | OpenHands run broke on infrastructure (§9.3) |

The EvalScope-only decision was taken on partial OpenHands data and **was never revisited**. Final OpenHands numbers had OpenHands +5.4 pts on Multilingual (20.7% vs 15.3%) and −2.6 on Verified. Part of the Multilingual gap may come from OpenHands' tools and condenser, which EvalScope's bash-only agent lacks. The held-out OpenHands attempt of 2026-11-20 (§9.3) was the only later step toward a second harness, and it was abandoned.

**EvalScope Track A rules.** The default `swe_bench_toolcall` agent gives the model one `bash` tool in a per-instance Docker container. The model submits by printing `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` followed by its patch. No planners, retrieval, memory, context management or custom tools are added. Pins: `evalscope==1.14.1` and `swebench==4.1.0` (`pyproject.toml`, `uv.lock`). Earlier smoke runs used 1.12.0. EvalScope drops crashed samples from its own report (smoke job 52227 reported 1/2 when the truth was 1/3), so every score in this project is recomputed against the full task list by `evals/summarize.py`.

**OpenHands Track B pins** (`configs/baseline.json`):
- `OpenHands/benchmarks` commit `542cb71c`, SDK `43376f18`, extensions `21c88f56`.
- `n_critic_runs` 1 instead of 3, so a run cannot spend 750 steps.
- `max_retries` 1.
- A separate `HF_DATASETS_CACHE`: its datasets 3.0.1 can't read EvalScope's 4.8.4 cache.
- `IMAGE_TAG_PREFIX` set to the SDK short SHA.
- Model URL set to the Docker gateway.
- `evals/shims/uv` serves one prebuilt copy of the OpenHands source package, because concurrent `uv build --sdist` collided.
- Stuck-detector stops are counted as model failures (`agent_stuck`).

### 1.5 The held-out rule (the project's most important rule)
- No SWE-bench test data (Verified, Multilingual, or any subset or variant such as Lite, Verified Mini or oracle) may be used for training, reward shaping, curriculum, prompts, few-shot examples, memory or checkpoint selection.
- **Repo-level exclusion:** a task from a test repo at another commit can contain a test instance's fix. `configs/exclusions.json` therefore lists the **53 repos** behind both test suites, read from their instance IDs on 2026-11-01.
  - CLAUDE.md says the list "holds repos as well as instance IDs". The file itself holds repos only; repo-level exclusion subsumes instance-level exclusion.
- `data/repo_filter.py` normalizes names (`owner/name`, `owner__name`, `pallets_1776_flask`, `swesmith/owner__name.<commit>`) and matches both owner/name and the bare name, so forks and renames are caught.
  - Every training and validation build calls it, and fails with `BUILD FAILED` if a blocked repo appears.
  - Validation repos are blocked too: `configs/validation_repos.json`, frozen 2026-11-04 before any training data existed.
- Test-suite runs need Dhruv's sign-off, count toward one team-wide total, and are logged in `results/test_runs.md`.
- Checkpoints are chosen on validation only, and prompts and harness are never tuned from test trajectories.
  - The assistant applied this from the start. On 2026-11-02 22:54 it declined to set step penalties from baseline numbers ("That would be tuning on test data").
  - The failure-mode analyses (§7.8.4, §8) used validation and training runs only.
- **Official-grader check (required by CLAUDE.md): not done.** No check comparing EvalScope's SWE-bench grading with the official `swebench` harness at pinned dataset revisions was found in the logs, transcripts or run directories. EvalScope documents `swebench==4.1.0` as its grader, and that version is pinned, but grading equivalence is assumed, not verified. Base and trained models are graded identically, so the *gain* is unaffected by any systematic grader difference. Absolute rates could differ from official leaderboard numbers.
- **Test-suite images were not scrubbed.** `scrub_git_future` is set in `validation.json` and every RL and screening config, but **not** in `baseline.json` or `test_v2_evalscope*.json`. The scheduler only scrubs when the flag is set (`evals/baseline.py` ~line 557).
  - So runs #1, #2 and #5 used stock EvalScope SWE-bench images. These may contain git history past the task's base commit, the known SWE-bench "future commit" leak.
  - ProMax and held-out sandboxes *were* prepared with history removed (`prepare_image.sh`).
  - Whether base or the trained models read future history on the test suites was **not measured**, because measuring it means reading test-suite trajectories, which the project's held-out rule forbids (§11.2).
  - Mitigating factors: base and trained models ran on the same images, so a leak inflates both. RL training images were scrubbed, so RL could not learn to exploit history. RFT filtering found 179 of 1,513 base resolved *training* runs reading history (§6.2), so base does sometimes look.
  - The direction of any bias on the *gain* is unknown.
- The local `/fsx/dhruv.savot/eval_reports/` (other models' Multilingual results) were never used for training or prompts.

### 1.6 Deadlines
| Said on | Deadline | Source |
|---|---|---|
| 2026-11-01 22:21 | "in next 2 weeks" (~11-15) | Dhruv |
| 2026-11-07 12:59 | "the deadline is in 10 days" (~11-17) | Dhruv |
| 2026-11-11 12:20 | "assuming that the deadline is on 21st Nov" | Dhruv |
| 2026-11-12 | Goal: "an appreciable climb on ... SWE bench verified and multilingual in the next 10 days while using at max 2 nodes. Keep those nodes constantly running, do not let go of them." | Dhruv (session goal) |
| 2026-11-16 14:38 | "I want everything to be finished by 22 Nov" | Dhruv |
| 2026-11-19 15:39 | "you now have 50 hours for all experiments, after which we will be done with this project" | Dhruv |
| 2026-11-21 12:32 | Project completed | Dhruv ("Remove them, and the project is completed.") |

CLAUDE.md records the deadline as 2026-11-22 (Dhruv, 2026-11-16), with about 2 days kept for final test runs.

### 1.7 Data storage and other rules
- Datasets live outside the repo under `<DATA_ROOT>` (default `/fsx/dhruv.savot/CS769_Datasets`) in `train/`, `validation/` and `test/`, never hard-coded.
- Training code never reads `test/`. The held-out set `heldout_ml_v1` lives under `test/` because it is evaluation-only.
- Hugging Face uploads need confirmation and a licence check.
  - On 2026-11-17 Dhruv asked to "push/upload every 5th model ... onto HuggingFace" to free space. It was not done: the account had no Hugging Face login, and the assistant asked for a token, account and deletion policy.
  - Instead, at Dhruv's request (2026-11-17 15:53 and 16:07), finished runs were copied to **`s3://bgen-posttraining/dhruv.savot/cs769_runs/`**: 89 folders, about 940 GB, including RL v1–v6, v2b and v7b, SFT v1, RFT v1, SFT v2, old validation and screening runs, and unused datasets.
- Rules Dhruv added on 2026-11-02:
  - 22:38: "never stop someone else's processes(NEVER), and always ask me before deleting something from a node".
  - 22:41: "We can create our own data if required, that doesnt need permission, but deleting someone else's does".
  - 2026-11-07: standing approval to delete Docker images and containers provably ours (by the `cs769.runner` label, our pull records, or a pull time inside one of our own jobs).
  - 2026-11-18 09:50: one exception. Dhruv explicitly approved deleting two other users' public images on ip-10-0-237-45 (`vllm/vllm-openai:kimi-k3`, `rednotehilab/dots.ocr:vllm-openai-v0.9.1`; "they can be pulled from Docker again"). They were deleted after checking no container used them, and their digests were logged.

---

## 2. Infrastructure and cluster

### 2.1 Cluster facts
- **Slurm `dev` partition of 8×H100 nodes, shared.** Slurm allocates whole nodes: a 1-GPU job still gets 8 GPUs and 192 CPUs (seen on jobs 52127, 52142, 52227). Memory is the one thing allocated as requested. Plans to combine partial nodes were dropped on 2026-11-01.
- **Slurm "idle" does not mean the GPUs are free.** From 2026-11-02 on, most idle nodes had all 8 GPUs held by processes outside any allocation, mostly root-owned vLLM servers (other users' gpt-oss-120b, gpt-oss-20b and similar).
  - Root's vLLM repeatedly took GPUs inside our own allocations whenever they were idle:
    - ip-10-0-233-1, 2026-11-18 ~17:29;
    - ip-10-0-137-212, 11-18 ~19:13;
    - ip-10-0-247-180, 11-19 ~12:43;
    - ip-10-0-150-127, 11-20 06:42;
    - GPU 0 of ip-10-0-232-187, throughout.
  - Other users' jobs also ran on GPUs inside our allocations: vansh.gupta's `train_midtrain.py` on ip-10-0-237-45 from 11-19 ~08:43, and viraj.thakur's container on ip-10-0-252-170 from 11-15 08:15.
  - Per the rules, none of these processes were touched.
- **Fresh nodes that could not run vLLM:** on ip-10-0-133-47 (2026-11-13), ip-10-0-136-253 and ip-10-0-141-74, every vLLM engine was SIGKILLed within seconds to a minute of starting.
  - This happened with FlashInfer and Triton GDN kernels alike; CUDA and NCCL tests passed.
  - The cause was never found. On 2026-11-14 two of these nodes passed a vLLM smoke test once vLLM's caches lived on local NVMe instead of the small root disk, which suggests the root disk was involved **(inferred)**.
- **Nodes with no `/fsx`** (ip-10-0-176-117, 2026-11-04) fail instantly with no log.
- **Reservations can take a node mid-job:** a new reservation cancelled our jobs on ip-10-0-245-222 (2026-11-02), and the 14-day reservation `anirudh_train` took ip-10-0-236-13 (2026-11-04).

### 2.2 Node limit over time
The limit was set by Dhruv each time; the assistant enforces it through the keeper's `scripts_tmp/node_limit` file.

| From | Limit | Dhruv's words or reason |
|---|---|---|
| 2026-11-02 01:06 | "At max 10 GPU's", then 2 nodes (07:55), then 4 nodes ("Add them", 16:39) | Finish the baseline within 6 h |
| 2026-11-04 to 11-05 | The assistant ran 5–6 nodes; Dhruv 11-05 05:41: "The limit is 3 nodes man...but dont kill the processes now...remember it for next time" | The assistant had exceeded its own 3-node estimate without approval, and apologised |
| 2026-11-07 03:24 | Up to 6 nodes for that session; 12:59: "You can take upto 6 nodes only. Do no let any node sit idle at all" | Maximise compute for a publishable result |
| 2026-11-08 01:34 | 1 node ("Drop down your usage to about 1 node only. I was going aggresive because i thought no one might be using the GPU's but someone is") | After two batches of our jobs were killed for `anirban-stu` jobs (§2.3) |
| 2026-11-09 12:27 | 2 nodes ("keep going on 2 nodes ... (2 nodes maximum)") | |
| 2026-11-11 19:54 | 4 nodes for 7 h, then 2 | |
| 2026-11-13 03:33 | 3 nodes ("You can take another node right now(max 3 nodes)") | Third node for RL v7b |
| 2026-11-14 15:10 / 20:30 | 3 nodes ("again 3 nodes maximum"); the assistant recorded "until 2026-11-21 23:00 UTC" | |
| 2026-11-15 06:52 | 1 node ("constrain yourself to only 1 node") | Root cancelled our extra jobs three times on 11-14/15 for viraj.thakur's 8-node job 81626 |
| 2026-11-15 08:29 | 2 jobs ("Find another node till then to continue training") | Node B was held but its GPUs were taken |
| 2026-11-16 02:50 | 2 ("Take another GPU node if you can find" one) | |
| 2026-11-17 ~15:55 | 3 (for ip-10-0-229-50, "Complete the screening as quickly as possible") | |
| 2026-11-18 02:22 | 2 ("Drop to 2 nodes now") | |
| 2026-11-18 15:49 | 3 ("Take up one more node which is free anf within our constraints") | |
| 2026-11-18 17:58 | 2 ("work on only two nodes") | |
| 2026-11-18 18:40 | 3 ("10-0-232-187 take this node, we can use the GPU's for faster rollouts"); 19:23: drop to 2 after 7 h, only at an update boundary | |
| 2026-11-19 11:16 | 3 ("Find another node, as it should speed up computations") | ip-10-0-237-45 unusable |
| 2026-11-20 11:21 | 2 jobs, but take a node if one is found ("Drop to 2 jobs, but yeah as soon as you find a node....take it") | |
| 2026-11-21 12:37 | 0 ("Release any nodes") | Project complete |

**Conflict:** CLAUDE.md's header says "Our limit is 1 node ... (Dhruv, 2026-11-15 ...; it was 3 from 2026-11-14, 2 from 2026-11-09)", while its Decisions list says "2026-11-05: the project's limit is 3 nodes". The memory note `three-node-limit.md` has the later history. The table above follows the transcripts.

### 2.3 Jobs killed or cancelled from outside
| When (UTC) | What was lost | By / why |
|---|---|---|
| 2026-11-02 ~4.3 h into the baseline | Second baseline node (ip-10-0-245-222) | New cluster reservation |
| 2026-11-04 14:42–18:40 | SFT mixed (SIGKILL); RL learner on ip-10-0-236-13 | External SIGKILL; reservation `anirudh_train` |
| 2026-11-07 23:57:55 | RL v2 coordinator, learner and screening (3 jobs) | Killed together; the nodes went to `anirban-stu-midtrain-pool` 15 s later. Preemption is off, so they were presumably cancelled deliberately **(cause unverified)** |
| 2026-11-08 01:19:00 | RL v2b, validation, screening (3 jobs) | Same pattern, same user's job. This led to Dhruv's 1-node limit |
| 2026-11-12 21:12 | Teacher scorer job 62067 (ip-10-0-192-124) | SIGKILL after 15 h with no time limit reached; the node went to another user |
| 2026-11-14 13:54 | Job 61502 (ip-10-0-215-33) | Root. The node drained: "SlurmdSpoolDir is full [root@2026-11-14T01:48:07]". Most likely our own doing: our vLLM compile cache in /tmp filled the root disk overnight |
| 2026-11-15 05:58 / 06:13 | Jobs 86482, 86483, then 88234, 88236 | Root, for viraj.thakur's job 81626. Its 8 nodes were then blocked in `keeper.tried` until 11-22 |
| 2026-11-15 18:53 | Job 66861 (ip-10-0-252-170) | Root; the node had been idle since viraj.thakur's container took its GPUs |
| 2026-11-16 05:38 | Job 94717 (ip-10-0-252-170) | Root, for viraj.thakur's job 95492 |
| 2026-11-18 05:43 | Job on ip-10-0-229-50 (stage-2 screening) | Root; dhrumil.shah's job took the node |
| 2026-11-20 05:17 (10:47:37 cluster clock) | Jobs 101815 (ip-10-0-237-45), 106378 (ip-10-0-232-187), 106768 (ip-10-0-247-180), cancelled in the same second | Root (`CANCELLED by 0`). Only our jobs were hit in that window and no reason was recorded. Two of the three nodes had root's vLLM or another user's job on our GPUs. The assistant's guess, unconfirmed: an admin reclaimed nodes seen as held but unused |

### 2.4 Storage
- **`/fsx` (Lustre) cannot hold checkpoints.** On 2026-11-04 every storage target had about 1–4 GB free, while `df` showed about 90–107 GB overall.
  - Real model weights failed with `No space left on device` in every layout tried.
  - The first fix (striping) was wrongly declared successful because the test wrote zeros, which compress away. Testing with random data showed the failure.
  - This cost about 8 hours of SFT progress, with two restarts from step 0.
  - Since then checkpoints, policies and run directories go to **`/home/cs769_dhruv`** (NFS; 512 TB, ~465–470 TB free; visible from compute nodes). `/home/dhruv.savot` is a symlink to `/fsx`, so it does not help.
- **Docker disk is per node, at `/opt/sagemaker/docker/data-root`** on a 500 GB volume shared with other users. Some nodes keep Docker on the small root disk. Other users' images often held 250–450 GB, which caused repeated stalls:
  - RL v2/v3 screening stalled at 40 GB free on ip-10-0-215-33 (11-12).
  - RL v7 node A dropped below the 60 GB rollout preflight and sat out update 8 (11-14).
  - ip-10-0-136-253 sat out RL v7 update 25: 53 GB free, with ~400 GB held by others.
  - RL v9 and RL v8 ran on ip-10-0-237-45 with 28–70 GB.
  - The held-out runs (11-20/21) were repeatedly throttled or stopped by disk.
  - Mitigations:
    - `scheduler_by_node` per-node thresholds;
    - `keep_images` off on small nodes;
    - `scripts_tmp/docker_trim.py`, which removes our own labelled images every 30 min below 100 GB free;
    - pruning our own build-cache entries by ID (allowed from 2026-11-02);
    - logged removals in `/home/cs769_dhruv/runs/removed_images_*.log`.
- **SWE-bench images don't all fit:** about 2 GB per Multilingual image, about 600 GB for the full set, and Verified images are larger. They are pulled in a sliding window of about 150 GB.
- **Docker Hub limit:** account `dhruvsavot`, 200 pulls/hour (anonymous: 100/hour per IP); check with `scripts/docker_hub_login.sh --check`. It paced test run #5 to about 150–200 tasks/hour (2026-11-20 10:37), held the first 600-task screening back (2026-11-04), and halved per-run pull budgets when two held-out runs pulled together (11-21).
- **Root disk:** vLLM compile and autotune caches under `/tmp/cs769-vllm-cache-<uid>` filled ip-10-0-215-33's 97 GB root disk on 2026-11-13/14. That stalled RL v7 for about 11 h and probably caused the node drain. Fix: caches moved to local NVMe (`/opt/dlami/nvme/cs769-<uid>/vllm-cache`, `evals/baseline.py: vllm_cache_base`).

### 2.5 Software stack
| Component | Version or pin |
|---|---|
| Model | Qwen3.5-4B @ `851bf6e` |
| Serving | vLLM 0.30.0 (`/fsx/dhruv.savot/envs/vllm`); one replica per GPU behind `evals/lb_proxy.py`; per-replica compile cache (from 2026-11-09) |
| Harness | evalscope 1.14.1, swebench 4.1.0, datasets 4.8.4 (manifest of baseline node `ip-10-0-158-61`, git `d3f9584`) |
| OpenHands | benchmarks `542cb71c`, SDK `43376f18`, extensions `21c88f56` |
| Teacher (OPD) | Qwen3.6-27B @ `8f33b989` (`/home/cs769_dhruv/models/Qwen3.6-27B`), served by vLLM with prompt log-probs |
| Trainer | Own PyTorch FSDP-style trainer (`training/trainer.py`); AdamW-style optimizer with full-precision state; `fla-core==0.6.0` kernels from 2026-11-16 (§7.0.4) |
| Lockfile | `pyproject.toml` + `uv.lock` |

**Serving load test** (`results/load_test.md`; job 53836, 2026-11-02): replaying real SWE-Gym conversations, one replica per GPU reached 213.7 requests/min and 1,823 output tokens/s at 32 agents per GPU, with p95 latency 5.1 s and KV cache peaking at 13.2%. Two replicas per GPU were about 25% slower, and `--max-num-batched-tokens 32768` made no difference. **Chosen:** the default, one replica per GPU.

### 2.6 The scheduler and the work queue
- **`evals/baseline.py`** is the scheduler for every evaluation, validation, screening and rollout run. It is configured by JSON (`configs/*.json`) and writes `progress.txt`, `metrics.tsv` and per-task records.
  - It adapts concurrency (`slots_start/min/max`) to KV cache, CPU (`cpu_high` 0.7), memory and Docker space.
  - It pre-pulls images in a sliding window, retries infrastructure crashes (`max_infra_tries`), and stops early if too many jobs crash (`early_stop_after`, `early_stop_infra_fraction`) or no model requests arrive (`stall_stop_minutes`).
  - It enforces a 2 h job limit (`job_timeout_s` 7200) and a 30-minute per-command limit (`command_timeout_s` 1800, via `evals/command_timeout.sh`).
  - Flags: `--retry-crashed` reruns only crashed records (kept in `<run>/crashed`, no graded result ever rerun); `--model-url` uses another node's servers; `ALLOW_BUSY_GPUS` lets a job start with a GPU held by someone else.
  - `evals/summarize.py` scores over full denominators.
- **Work queue** (`evals/node_worker.py`, from 2026-11-07): JSON items in `/home/cs769_dhruv/runs/workqueue/pending`, run in name order on nodes we hold, with `argv`, `env`, `after`, `min_docker_gb`, `retries`, `needs_gpus` and `node` pinning.
  - `scripts/holders.sh` submits holder jobs.
  - `keeper2.sh` (in `scripts_tmp`) keeps up to `node_limit` nodes. It queues a 15-minute hold item when the queue is empty, so nodes never idle out, and a successor job pinned to the same node before the 96 h Slurm limit.
  - Lessons built into it:
    - The keeper and helper scripts die with the Claude session, so they must be restarted detached (`nohup setsid`).
    - `$USER` is empty in the agent shell, which made `squeue` count 0 jobs.
    - `pgrep -f` patterns matched their own shell several times and killed it.
    - Killing a process group ended holder job 94604.
    - vLLM `EngineCore` children keep the GPUs after their parent dies (`scripts_tmp/reclaim_orphans.sbatch` kills only our uid-2111 leftovers).
    - From 2026-11-20, `scripts/when_gpus_free.sh` lets an item wait for all 8 GPUs (or GPUs 1–7) on whichever node runs it, instead of pinning items to a node.
    - From 2026-11-18, RL workers hold their GPUs with placeholder processes between updates (`hold_gpus`/`release_gpus`), so root's vLLM cannot take them.

### 2.7 Sandboxes, scrubbing and grading
- **Future-history scrub** (`evals/scrub_git.sh`, `evals/prepare_image.sh`; `scrub_git_future: true` from 2026-11-05): training, validation, screening, ProMax and held-out sandboxes, **but not the SWE-bench Verified/Multilingual test runs** (§1.5), are rebuilt on top of each task image with no git history past the task's base commit.
  - The first version broke containers: RL v1 update 3 resolved 12/126 because containers exited at startup. It was caught before the learner step.
  - The second version deleted all tags, which broke pandas versioning. It now keeps the tags on the checkout's own history.
  - Arctic-SWE reports reward hacking through git history (5% → 99% without countermeasures), so this was treated as essential.
  - On 2026-11-21 `scrub_git.sh` gained a fix for old git (Ubuntu 16.04 ponyc images), where a dangling `refs/remotes/origin/HEAD` made `git gc` fail.
- **Grading outside the agent's control:** the patch is applied to a fresh copy of the original image, the hidden test patch's files are checked out from the original image, overwriting any agent edits to those files, and the hidden tests are added there. Test files *outside* the hidden test patch are **not** restored (`evals/grade_image_task.py` ~lines 260–262), so an agent edit to another test file survives into grading. Grader code and expected outputs never enter the sandbox.
  | Source | Grader |
  |---|---|
  | SWE-Gym, SWE-smith | EvalScope's grader with `swebench` 4.1.0 or SWE-smith's harness; resolved = every fail-to-pass passes and no pass-to-pass breaks |
  | SWE-rebench-V2 | Its own log parsers (`evals/rebench_parsers.py`, copied and reviewed) and test-name normalizer |
  | MEnvData-SWE | Its self-contained eval script, exit code only |
  | R2E-Gym | Hidden-test statuses must exactly match `expected_output_json`, 300 s limit, R2E-Gym's layout (`grade_image_task.py`) |
  | ProMax | `grade_promax`, official `src/evaluation/test_run.py` rules |
  | Multi-SWE-bench | `grade_msb`: its own harness on one patch, with OpenHands' adapter settings |
  | SWE-bench Pro | `grade_swebench_pro`: as `swe_bench_pro_eval.py` |
- **Grader checks:** each source's reference fix must resolve and the empty patch or no fix must not (`check_tasks.py`, `check_smith.py`, `check_image_tasks.py`). Results are in `/home/cs769_dhruv/runs/{task,smith,image,r2e}_checks_*.jsonl`. Three R2E grader bugs were fixed on the way: hidden-test layout, environment edits being reset, and a stale git index.
- **Reward-hacking monitoring:**
  - Per-update counts of `patch_touches_tests` are kept in RL history.
  - RFT and SFT builds drop runs that read repo history or touch tests.
  - High-reward trajectories were audited (RL v9 research: "No test-editing or reward hacking found").
  - **Broken graders found:** `unidata__netcdf-c-2075` was "resolved" by a patch that only edited a test script, because its only fail-to-pass "test" was a configure line. Same for `netcdf-c-2064`, `linuxwacom__libwacom-120` and `bfgroup__b2-259/-297`, plus `pandas-dev__pandas-47780` from the grader check. All are in `rl_task_blocklist.txt`.
  - **Open issue:** sandboxes have internet access. Agents reached api.github.com in 2–6 runs per run directory. This was flagged as a contamination path on 2026-11-13 and never blocked.

### 2.8 Lost time from unattended failures
| When | Duration | Cause | Fix |
|---|---|---|---|
| 2026-11-04 14:42–18:40 | ~5 h (plus ~3 h more) | Jobs died (SIGKILL, /fsx full, reservation); the watcher only watched one job | Watch every job; checkpoints to /home |
| 2026-11-05 to 11-07 | ~39 h of SFT checkpoints unscored | Session ended (billing message 11-05 09:37) and nothing was queued to score them | Work queue |
| 2026-11-08 06:06 to 11-09 12:22 | ~30 h | RL v2 update 12: vLLM compile-cache race; orphaned engines held 71 GB per GPU; retries failed | Per-replica cache; kill the whole process group; wait for GPUs; queue retries |
| 2026-11-10 23:50 to 11-11 ~11:00 | ~11 h | Serving stack stopped on both nodes (cause not found); queue retries ran out | Requeue |
| 2026-11-12 00:23 | 4-node window unused | Idle node gave itself back (only items needing 100 GB of disk were left) | Lower disk requirement; never idle out |
| 2026-11-13 ~15:00 to 11-14 ~02:00 | ~11 h | Root disk full (vLLM cache in /tmp) | Caches on NVMe |
| 2026-11-15 08:15–17:30 | ~9 h | Node B's GPUs taken by another user's container; no other node | Moved RL v7 to ip-10-0-130-183 |
| 2026-11-16/17 night | ~19 h on 2 nodes | Test run #2's scheduler crashed and the keeper died with the session | Restart keeper detached at every session start |

---

### 2.9 Compute and reproducibility records
- **Compute: an estimate only.** Slurm accounting was not queried for this report, because the brief forbids touching Slurm.
  - The final model's training: RL v7 updates 0–25 took about 48 h wall-clock (2026-11-13 ~03:30 → 11-15 ~04:00), mostly on 1–3 nodes (8–24 H100s), including an ~11 h stall. RL v8 updates 0–5 took ~12 h on 1–2 nodes.
  - That is very roughly **~600–900 H100-hours held** for the final model, plus a teacher on 2 GPUs during RL v7.
  - Over the whole project (2026-11-02 → 11-21), we usually held 1–3 nodes (at times 4–6). That is on the order of **~1,000 node-hours (~8,000 H100-hours held)**, much of it idle, blocked by other users' processes, or spent on evaluation **(order-of-magnitude estimate, unverified)**.
- **Run manifests.** `evals/baseline.py` writes `nodes/<host>/manifest.json` with git SHA, dirty flag, host, Slurm job, start time, OpenHands pins, eval package versions and vLLM version. It records **no checkpoint hash, no config copy, no seed and no dataset revision**, contrary to CLAUDE.md.
  - Each node directory has a `config.json` copy and `dataset_sources.json`, which partly cover the config.
  - Every RL update directory holds the exact config used (`update_N/config_<host>.json`) and `plan.json`.
  - The final checkpoint's hash was computed for this report (§10).
- **Configs edited in place.**
  - `configs/rl_v8_stage2.json` now reads `reward: partial, partial_cap: 0.1` (edited for RL v8b at update 11) and has no teacher. RL v8 update 5 actually trained with binary reward and the (timed-out) teacher at 0.25, per `rl-v8/update_5/config_ip-10-0-237-45.json`.
  - `configs/rl_v10.json` reads T 1.0, although its `_comment` records that updates 0–2 ran at 0.6.
  - **For reproduction, the per-update config copies in the run directories are authoritative, not `configs/`.** All RL configs from v3 on, the test configs and many builders are untracked in git (last commit `8d5f910`, 2026-11-09).
- **Seeds.**
  - RL task sampling: `random.Random(769 + update)` (`training/rl_loop.py`).
  - Validation subsets and the held-out set: seed 769. SFT data builds: `--seed 1` (v2) and `--seed 3` (v3). Trainer `--seed 0` (SFT batch order).
  - **vLLM sampling was not seeded**, and rollouts are asynchronous across GPUs, so runs are not bit-reproducible.
- **Optimizer.** `OffloadedAdamW` in `training/trainer.py` is plain Adam with bias correction: **β1 0.9**, β2 0.999 (SFT) or 0.98 (RL), ε 1e-8 (SFT) or 1e-15 (RL), and **no weight decay** despite the name.

## 3. The base-model baseline (test run #1, `baseline-v1`)

### 3.1 Request and settings
- Dhruv, 2026-11-02 01:06: "run a script taking into account all the resources at hand(At max 10 GPU's). Run the both of these datasets using Both the harnesses. This will create a baseline for us to work on". At 07:55: "hold OpenHands to 250 steps ... you can launch 2 nodes ... make sure that this baseline gets done in the next 6 hours".
- Fixed limits (Decision 2026-11-02; trained models must use the same):
  - **250 steps** in both harnesses.
  - **2 h per job.**
  - **30-minute per-command limit** in EvalScope.
  - **Sandbox 16 GB memory, 4 CPUs** (`ms_enclave` defaults of 4 GB / 2 CPUs were raised and recorded, because heavy tasks would otherwise be killed).
  - **Sampling T 0.6, top-p 0.95, top-k 20**, presence penalty 0.
  - Request timeout 1,800 s; max new tokens 32,768 per turn.
- Stock EvalScope, without the behaviour patches from earlier work in `/fsx/dhruv.savot/swebench_evals/`.

### 3.2 Run history
Started at commit `61a4b28`. It took ~20.7 h instead of 6, which the assistant attributed largely to its own bugs and restarts. Every change is logged in `results/test_runs.md`:
- ~45 min: OpenHands step-limit runs recorded as `max_steps` failures instead of crashes.
- ~2 h: restart with `task_disk_growth_gb` 10 → 3, a disk-fitting speed setting.
- ~2.6 h: concurrent OpenHands image builds were colliding in a shared folder. Fixed with the `evals/shims/uv` prebuilt source, and crashed jobs were rerun.
- ~3.4 h: too many containers made health checks fail. Fixed with staggered OpenHands starts and lower concurrency; a lost 30 min came from the serving node's disk check, whose threshold was lowered to 80 GB.
- ~4.3–4.8 h: ip-10-0-245-222 lost to a reservation and moved to ip-10-0-228-213.
- ~7.5 h: Dhruv approved two more nodes ("Add them"): ip-10-0-176-51 with its own servers and ip-10-0-224-46 as a sandbox-only node.
- A crash sweep followed with gentler settings (`configs/baseline_sweep.json`). The 30-minute command watchdog was stopped during the sweep because it could reach containers it did not start (`863e6a7` then limited it to images the run pulled), so EvalScope jobs rerun after that had only the 2 h limit. A final pass ran with early stop off.
- In total, 231 crash records were kept in `crashed/`. No job with a real result was rerun.
- **Watchdog asymmetry.** After the 30-minute command watchdog was stopped mid-sweep, only EvalScope jobs rerun later lacked it. The assistant recorded at the time that this "affects at most the one EvalScope job left", so at most 1 of the 800 base EvalScope tasks ran without the per-command cap. Test runs #2 and #5 had the watchdog throughout.
- **Image digests across runs #1, #2 and #5 are identical.** All 800 test images have the same registry digest in every run's `nodes/*/images.tsv` (800 common, 0 mismatches; checked for this report). The models saw the same environments.

### 3.3 Results (`results/baseline.md`, per-task data `/fsx/dhruv.savot/CS769_Runs/baseline-v1/`)
| Suite | Harness | Resolved | Rate | 95% CI | Test failures | Empty patches | Stuck | Out of steps | Crashed |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| Verified | **EvalScope** | 164/500 | **32.8%** | 28.6–36.8 | 212 | 124 | n/a | n/a | 0 |
| Multilingual | **EvalScope** | 46/300 | **15.3%** | 11.3–19.7 | 174 | 80 | n/a | n/a | 0 |
| Verified | OpenHands | 151/500 | 30.2% | 26.0–34.2 | 241 | 3 | 85 | 20 | 0 |
| Multilingual | OpenHands | 62/300 | 20.7% | 16.0–25.3 | 153 | 2 | 37 | 5 | 41 |

- OpenHands' 41 Multilingual crashes: 39 are `cp_testbed_repo` copy errors on Rust tasks (tokio, bat, axum, ruff 7 each; nushell 4; coreutils, ripgrep 2 each), which repeat on rerun; 2 were not rerun.
- EvalScope is the reference for every later gain. The two harnesses differ in tools, prompts and condenser, so this is not a harness comparison.
- Aggregate failure facts used later (no trajectories read): on EvalScope Verified, 89 runs hit the 250-step limit and none of them resolved, and no resolved run took more than 199 steps. Step-limit runs account for 76 of the 124 empty patches (Multilingual: 48 of 80). Wrong patches (212 / 174) are the largest failure pool. Median run length was about 80 steps in EvalScope and about 100 in OpenHands.
- Per language, EvalScope base (assistant's repo-to-language mapping, 2026-11-03):

  | Language | Resolved |
  |---|---|
  | Python (Verified) | 164/500 |
  | Rust | 13/43 |
  | C++ | 3/12 |
  | JS+TS | 7/43 |
  | PHP | 6/43 |
  | Java | 6/43 |
  | Ruby | 5/44 |
  | Go | 4/42 |
  | C | 2/30 |

  The assistant noted that this is test data and must not steer the training mix. The mix was set in advance (about half Python) and per-language strength was measured on validation.

### 3.4 Difficulty buckets (reporting only, Dhruv 2026-11-16)
`results/test_difficulty_base_v1.csv` buckets test tasks by base's solve time in run 1:
- **Easy:** solved at or under the median solve time (Verified 6.8 min, Multilingual 8.1 min).
- **Medium:** solved, but slower than that.
- **Hard:** unsolved.

Counts: Verified 84 easy / 80 medium / 336 hard; Multilingual 24 / 22 / 254. They are used only to describe later test results, never for training or selection.

---

## 4. Validation sets and their noise

### 4.1 Validation repos and sets
- **Validation repos frozen 2026-11-04** (`configs/validation_repos.json`), chosen by repo size and few or no traces, without looking at any results. No training source may use them. TS was added on 2026-11-07, and C, PHP and Ruby repos (36 chosen at random) the same day.
  - **Freeze timing.** The TS repos and the 36 C/PHP/Ruby repos were added on 2026-11-07, after SFT v1's data (built 2026-11-04) and RL v1's pool. A re-check for this report against today's `validation_repos.json` found:
    - SFT v1 resolved arm: ~22 traces from later-frozen validation repos (asyncapi/modelina 4, auth0/node-auth0 5, bitcoin-core/secp256k1 4, laravel-shift/blueprint 2, phpbench/phpbench 2, gcanti/io-ts-types 2, doctrine/orm, getsentry/sentry-php, knuckleswtf/scribe, symfony/monolog-bundle, jbetancur/react-data-table-component, blacksmithgu/obsidian-dataview).
    - SFT v1 mixed arm: ~30 similar traces, some of them bare-name false matches (jg-rp/liquid vs shopify/liquid, echolabsdev/prism vs ruby/prism).
    - This slightly favours SFT v1 on non-Python validation, which was never scored, so it changes no conclusion.
    - RL v1's pool (pandas/dask) is unaffected. The final model's RL pools (`rl-v7`, `rl-v8` `pool*.txt`) re-checked clean against both the exclusion and validation lists.
- **Python validation** (`configs/tasks/swe_gym_selection_v1.txt`): 102 SWE-Gym tasks from 6 held-out SWE-Gym repos (moto, mypy, dvc, hydra, pydantic, conan). **Grader check: none on these tasks.** The often-quoted "43 of 44 checked" (`task_checks_v1–v3.jsonl`, 48 tasks) covers 29 pandas and 19 dask tasks, all RL v1 *training* tasks, none of them in `swe_gym_selection_v1.txt`. There, the reference fix passed and the empty patch failed on 43 of 44 checked; `pandas-47780` failed and was dropped from RL, and `dask-6911` was flaky. Those tasks share SWE-Gym's EvalScope `swe_gym_agentic` grader (`swebench` 4.1.0), so the grader code is checked, but **no Python validation task was gold/empty-checked**. The examiner's finding is correct.
- **Non-Python validation** (`configs/tasks/nonpython_validation_v1.txt`): 175 tasks.
  - Sources: SWE-smith (85; C++, Go, JS, Rust, Java; sandbox is a single commit with no history) plus SWE-rebench-V2 and MEnvData-SWE "image tasks" (90; real GitHub issues; C, PHP, Ruby, TS).
  - By language: C++ 24, Go 12, JS 22, Rust 15, Java 12, C 11, PHP 25, Ruby 23, TS 31.
  - Every task passed "own fix resolves, no fix doesn't".
  - Builders: `data/build_smith_validation.py`, `build_image_validation.py`, `build_ts_validation.py`.
  - Dhruv 2026-11-07 03:37: "Find tasks/validation tasks for C, PHP and Ruby online". Before that, non-Python validation had no C, PHP, Ruby or (until later) TS.
- **50-task subsets** (Dhruv 2026-11-10 10:52: "Only use 50 for Python Validation, and 50 for Multilingual as well"):
  - `configs/tasks/swe_gym_validation50_v1.txt` and `nonpython_validation50_v1.txt`, built by `data/build_validation_subsets.py`: random, seed 769, proportional to repo (Python) or language (non-Python: C++ 7, TS 9, PHP 7, Ruby 7, JS 6, Go 4, Rust 4, Java 3, C 3), with no model results used.
  - Each checkpoint gets 3 runs per task, about 1 h per set instead of 2–3. From then on these were the selection sets.
- **Test subsets** (fixed 2026-11-08 at Dhruv's request: "Use SWE-Bench verified(Only 50 problems...). And, for Multilingual, use about 100 problems"):
  - `test_verified_subset50_v1.txt` (base 18/50) and `test_multilingual_subset100_v1.txt` (base 16/100), drawn with fixed seeds before any trained model ran.
  - Only a checkpoint chosen in advance may run on them, once. They were **never used**: the project went straight to full test runs.

### 4.2 Base on validation
| Run | Set | Result |
|---|---|---|
| `val-base-scrubbed` (2026-11-05/07, scrubbed images) | Python 102 × 3 | 27, 31, 29 / 102 → **87/306 = 28.4%** |
| (earlier, unscrubbed images, not comparable) | Python 102 × 2 | 27.5%, 19.6%. Those images held each repo's future history |
| `val-base-nonpy-v1` | non-Python 175 × 3 | **194/525 = 37.0%**: C 10/33, C++ 43/72, Go 15/36, Java 26/36, JS 28/66, PHP 21/75, Rust 9/45, Ruby 27/69, TS 15/93 |
| base rescored on 50-task subsets (from the runs above) | Python 50 × 3 / non-Python 50 × 3 | 42/150 (28.0%) / 51/150 (34.0%) |
| `val50-base-rerun-20261113` (fresh, 6 serving GPUs) | Python 50 × 3 | 37/150 (24.7%), 37 step-limit hits |
| `val50-nonpy-base-rerun-20261113` | non-Python 50 × 3 | 50/150 (33.3%), 32 step-limit hits |
| **Pooled base (used from 2026-11-13)** | Python / non-Python 50 | **79/300 = 26.3% / 101/300 = 33.7%** |

The base rerun was ordered on 2026-11-13, after nearly every RL checkpoint scored 3–5 points below base, to rule out drift in the evaluation setup. It showed the first base draw was somewhat lucky, so gains are quoted against the pooled base from then on.

### 4.3 Noise (2026-11-19 ~12:20 analysis)
- A same-policy rerun simulation from per-task solve rates puts the SD of a 50 × 3 validation at about 4 solved runs of 150 (2.5–2.7 pts), with a **95% band of about ±7–8 runs (±5 pts)**.
- Only about 17–21% of validation tasks have mixed outcomes, so checkpoints differ on 2–6 tasks. Python has 27 never-solved, 14 always-solved and 9 mixed tasks; non-Python has 26, 17 and 7.
- z-scores against update 25:

  | Checkpoint | Python | non-Python |
  |---|---|---|
  | RL v8 u5 | +0.2 | +2.1 |
  | RL v8 u10 | −1.2 | −0.3 |
  | RL v9 u10 | −1.2 | −0.5 |
  | RL v7 u33 | −1.7 | +0.5 |
  | RL v7 u38 | −1.9 | −1.1 |
  | base | −4.1 | −2.9 |

- Earlier readings such as "update 10 lost the gain" were within noise.
- **Power.** On 2026-11-02 the assistant said one test run could detect only about 6 points on Verified. The power calculation itself first appears in `research_notes/avenues_2026-11-11.md` (2026-11-11) and was repeated on 11-13: detecting +3 points with ~85% power needs 3 trained-model runs and 3 base runs. Base already had one, so that means **2 more base runs and 3 trained runs**. This was never done:
  - the test-run budget needed sign-off;
  - the nodes were scarce;
  - in the last 30 hours Dhruv prioritised the held-out generality check (§9) over replicates.

  Only single test runs exist, with CIs from a bootstrap over instances.

### 4.4 Validation defects found late
- **chrono image bug** (2026-11-19): all 14 "patch did not apply" failures in update 25's full non-Python validation are `chronotope__chrono` tasks. Their fix is in files not tracked at the image's git HEAD, so `git diff HEAD` shows a new file that cannot apply. This lowers every checkpoint's score equally. It does not occur in training: 0 of 8,288 RL v7–v9 rollouts had an unapplied new-file diff.
- **Full Python validation of update 25** (`valfull-rl-v7-update_25`): 22 of 102 tasks never ran. `per_task.csv` has 237 graded runs (74 resolved, 156 failed, 7 empty patches) and 69 "crashed": 66 from the 22 never-run tasks and 3 real crashes. Exactly 80 tasks have at least one graded run. The 22 are conan 8, mypy 12, dvc 2, pydantic 1. Timeline:
  - Started 2026-11-19 03:52 on ip-10-0-237-45, after Dhruv's 03:50 "first run the full validation set".
  - Dhruv then asked "Why are you doing the full set validation step?" (04:27). The assistant had misread "that is what I wanted to test it on" as a request for update 25's full set. The run was stopped at ~04:30 with 134/306 runs done.
  - It was requeued under the 50-hour plan (~12:20) on ip-10-0-232-187 and finished there.
  - Cause of the gap **(inferred from the run directory)**: those tasks were still marked as claimed by the stopped ip-10-0-237-45 run (job 101815). The resumed run on 232-187 skipped claimed tasks, so they were never run. The same stale-claim problem was handled explicitly in the held-out run on 11-21.
  - At 18:36 the assistant first described the gap as "23 Python tasks crash in every run". It corrected itself at 19:35 ("22 of its 102 tasks never ran").
  - The headline 74/306 = 24.2% understates update 25. On the runs that were graded it is 74/237 = 31.2%. The 19:35 message said 74/240 = 30.8%, counting the 3 real crashes as failures.
  - Paired against base: the 11-19 message gave **+4.9 pts (+0.4 to +10.3) "on 81 tasks"**. Recomputed for this report on the **80** tasks with a graded run (per-task solve rate, the 3 real crashes counted as failures, 10,000 resamples, seed 0), it is **+5.0 pts (0.0 to +10.0)**. The lower bound sits at zero, so this Python full-set gain is borderline.
  - Full non-Python: **245/525 = 46.7% vs base 194/525 = 37.0%, +9.7 pts (+5.5 to +13.7)**.

---

## 5. Training data sources and screening

### 5.1 Sources
All sources are public, licence-checked, and filtered by `repo_filter.py` against `exclusions.json` and `validation_repos.json`. Builds fail on overlap.

| Source | Use | Licence | Notes |
|---|---|---|---|
| `SWE-Gym/SWE-Gym` (2,438 tasks, 11 Python repos) | RL v1–v4 pools; Python validation | MIT | No repo overlap with the test suites. 8–13 GB images, so dropped from RL from v5 on (too big next to R2E images; DeepSWE found it gave little) |
| `SWE-bench/SWE-smith` (59,136 synthetic tasks, 222 repos; `data/build_smith_train.py`, `train/swe_smith_rl_v1`) | RL pools (Go, Java, JS, Rust, TS, C++); non-Python validation | MIT | Some repos overlap test repos (e.g. caddy), so filtered |
| `nebius/SWE-rebench-V2` (`data/build_rebench_train.py`, `train/rebench_rl_v1`) | RL pools (real issues incl. PHP, C); validation | CC BY 4.0 | Own parsers copied into `evals/rebench_parsers.py` |
| `ernie-research/MEnvData-SWE` | Validation (Ruby, PHP, C) | Apache-2.0 | Exit-code grading |
| R2E-Gym-Subset @ `2e8108ff` (`data/build_r2e_train.py`, `train/r2e_rl_v1`; 398 tasks, 40 per repo, 10 repos) | RL v5–v10 pools | Apache-2.0 | Agent image: scrubbed, `/r2e_tests` and `run_tests.sh` deleted, environment edits committed. Gold 10/10, no-fix 0/10 per repo (`r2e_checks_v3.jsonl`) |
| `nvidia/Open-SWE-Traces` @ `4fa4c2a`, minisweagent splits (Qwen3.8-27B; later also Qwen3.8-Flash-Next) | SFT v1–v3 | CC BY 4.0 | One `bash` tool, thinking on, same submission command as EvalScope. Initial scan (2026-11-02 23:40): ~107,267 Qwen3.8-27B one-bash traces, 60,597 resolved, 1,203 removed for repo overlap; Python 65,597, Go 13,206, TS 9,160, JS 7,371, Rust 5,804, Java 3,149, PHP 2,674, C 220, C++ 86; no Ruby |

**Teacher choice.** Dhruv chose Qwen3.8-27B on 2026-11-02 23:36 ("because we know that this is a model that peforms really well in coding and Swe tasks. The thinking traces of this should also be good enough"). The assistant confirmed: Apache-2.0, a `bash` tool, reasoning in every sampled turn, the same opening system line as EvalScope, and the same submit command. Median trace length was about 27 steps against about 80 for our model.

**Other datasets considered and not used:**
- Xiaomi MiMo-V2.6-RL-oss (asked for by Dhruv on 11-03): RL environments with no traces; little C/C++.
- MindForge (C/C++ program reconstruction, not issue fixing).
- SWE-Hero and nebius SWE-rebench OpenHands trajectories (OpenHands tool format; proposed on 2026-11-16 but not used).
- SWE-Lego (licence unclear).
- Multi-SWE-RL.
- SWE-PolyBench (considered for the held-out set; §9).

### 5.2 Screening runs (base or update 25, pass@k to pick tasks with mixed outcomes)
| Run | Date | Policy, sampling | Tasks × runs | Outcome |
|---|---|---|---|---|
| (RL v1 screening, job 55417) | 11-04/05 | base, T 0.6 | 600 SWE-Gym × 4 (MONAI and modin failed on an image-name bug) | 388 fully screened: 90 mid-difficulty, 241 never solved |
| `screen-v2` | 11-07 | base, T 1.0, 100 steps | rest of SWE-Gym incl. MONAI, modin | RL v2 pool |
| `screen-smith-v1` | 11-07/08 | base, T 1.0, 100 steps | SWE-smith training repos | RL v2 pool |
| `screen-rebench-v1` | 11-07/08 | base, T 1.0, 100 steps | SWE-rebench-V2 | RL v2 pool |
| `screen-r2e-v1` (`configs/screen_r2e_v1.json`) | 11-12 | base, T 1.0, 250 steps | 398 × 2 | 374/796 resolved (47%), no crashes; per task 173 at 0/2, 76 at 1/2, 149 at 2/2 |
| `screen-stage2-u25` | 11-17/18 | update 25, T 0.6 | candidates × **5** (Dhruv 11-17 15:26: "Increase the screening run to 5 rollouts. Check pass@k") | TS 39/45, JS 32/45, Rust 28/45 tasks at 0/5 |
| `screen-stage2b-u25` | 11-18, finished 07:17 | update 25 | 160 × 4 | 30 mixed tasks. pass@1: Python 1-file 56.2%, SWE-smith JS 49.0%, SWE-smith Rust 43.8%, SWE-rebench Rust 10.0%, SWE-rebench Go 5.0% |
| `screen-mf-u25` (`screen_mf_v1.json`) | 11-18 | update 25 | 139 tasks whose fix touches 3+ files (median 5) × 4 | 19 with varying partial-credit reward joined RL v9's pool. Only 18 of the 512 eligible 3+-file tasks had ever been solved by base or RL |
| `screen-v10-u25` (`screen_v10.json`) | 11-19 | update 25 | ~400 planned × 4 | Parked for more RL time; essentially not run |

---

## 6. The SFT track (all negative)

### 6.1 SFT v1 (2026-11-04/05): two arms, from base
- **Why:** the 2026-11-02 research sweep (four research agents; `research_notes/Post training avenues for coding agents/*.md`) recommended a moderate SFT first, then RL gated on validation. The reasons were schedule (a checkpoint in about 2 days with no live environments) and language coverage. RL had the stronger same-model evidence (+11 to +15 on Qwen3.5-4B) but no pipeline yet.
- Dhruv asked: "if you do SFT on the same dataset's correct traces, doesnt that poison your model into overfitting?" The assistant answered that test repos are excluded and that survivorship bias is the real risk, so one arm adds unresolved traces.
- On 2026-11-04 12:13, after asking about the RL-only gain, Dhruv said: "Yeah sure run both parallely" (SFT and RL).
- **Data** (`data/build_sft.py`): Qwen3.8-27B Open-SWE-Traces re-rendered into EvalScope's exact prompt and tool format (`apply_chat_template(messages, tools=TOOLS)`, thinking kept in history).
  - Built: resolved arm 4,248 traces; mixed arm 3,725 traces, 2,359 of them resolved. Almost no C and no C++.
  - Trained after the 48k cut: resolved arm 3,165 examples (1,083 dropped as too long), 47.3M trained tokens; mixed arm 2,681 examples (1,044 dropped), 41.0M tokens.
  - About half of each arm was non-Python: resolved arm Go 695, TS+JS 880, Rust 216, Java 99, PHP 80, C 12.
- **Training:** from base, 1 epoch, LR 1e-5 constant, 20 warmup steps, 160k trained tokens per step, 48k-token window, grad clip 1.0, 8 GPUs; 295 and 256 steps. Loss about 0.73 → 0.44.
  - It restarted twice from step 0 (the /fsx checkpoint failures, §2.4).
  - Training finished 2026-11-05 ~10:20 and ~12:30, but scoring waited until 2026-11-07 (session ended).
- **Results** (Python validation 102 × 3; base 28.4%, step-limit 25%):

  | Checkpoint | Python val | Step-limit hits |
  |---|---|---|
  | Mixed, final (`val-sft-v1-mixed-epoch_1`) | 48/306 = **15.7%** | 49% |
  | Mixed, halfway | 34/306 = 11.1% | ~50% |
  | Resolved only, final (`val-sft-v1-resolved-epoch_1`) | 56/306 = **18.3%** (18.6, 18.6, 17.6) | ~42% |
  | Resolved, halfway (`val-sft-v1-resolved-epoch_0.5`) | no valid result; the run directory shows 0/306 **(cause unverified)** | |

- **Diagnosis at the time:** SFT models loop. The median run repeats one command 45 times (base: 4) and submits less (125 of 306 vs 207). The training traces do not contain this: median 30 turns, almost no repeats, all submitted; 74% of turns make several tool calls, a habit the SFT model picked up. The leading hypothesis was "never saw a long run" (traces under 48k tokens).
- **Builder bug found later (2026-11-16):** `build_sft.py` counted `resolved = -1` (unknown outcome in Open-SWE-Traces) as resolved, because -1 is truthy. SFT v1's "resolved only" arm probably included unknown-outcome traces. Fixed.
- **Kernel bug found later (2026-11-16):** SFT v1 and every RL learner step until then used the slow PyTorch fallback for Qwen3.5's linear attention (§7.0.4).

### 6.2 RFT v1 (2026-11-11): rejection-sampling SFT on the base model's own successes
- **Why:** from the 2026-11-11 avenue sweep (`research_notes/avenues_2026-11-11.md`); low risk and estimated at 0 to +3.
- **Data** (`data/build_rft.py`, `/home/cs769_dhruv/runs/rft-v1/data`): base model resolved runs from screening and RL v2/v3 update 0.
  - Of 1,513 resolved runs, these were dropped: 179 that read git history, 132 that repeat one command 5+ times, 12 that touch test files, 2 on blocklisted tasks, and 250 over 40k tokens.
  - Kept: **592 runs on 336 tasks** (at most 2 per task), 5.1–5.4M trained tokens.
  - Rebuilt after one `netcdf-c-2064` run was found (`data.prev-netcdf`).
- **Training:** from base, 2 epochs, LR 3e-6 cosine, 40k window, 32 steps per epoch.
- **Result:** epoch 2 Python 50: **34/150 = 22.7%** vs base 42/150, −5.3 pts (−14.0 to +2.0), with 40 step-limit hits. Not pursued; non-Python scoring never finished.

### 6.3 SFT v2 (2026-11-16/17): large SFT from base, following the papers
- **Why:**
  - Dhruv, 2026-11-16 14:30: "It cant be GRPO directly ... Look at the papers which implemented RL as well as SFT and performed really well".
  - The survey (`research_notes/sft_then_rl_recipes_2026-11-16.md`) found that every strong small-model result (SWE-Master, SWE-TRACE, SWE-Lego, Klear, SWE-Protégé, SWE-Zero/Hero) starts from a large teacher SFT, with RL adding +1 to +6.
  - SFT v1 differed from those recipes on every axis: ~3k traces vs 14k–60k, 1 epoch vs 4–5, LR 1e-5 vs 5e-5–1e-4, a 48k cut vs whole 80k–128k trajectories.
  - Plan: "Train from base Qwen3.5-4B, since the papers all SFT the base first".
- Dhruv, 2026-11-16 15:19: "the main non-Python languages are Typescript/javascript, Java, C++, Rust and Go. These are the only languages that are important, and only include this in the SFT data". This was applied to SFT v2b and v3. SFT v2 itself had already been built with PHP and C included.
- **Why Open-SWE-Traces and not SWE-Hero/nebius?** The 2026-11-16 14:33 plan proposed SWE-Hero (34k) and nebius SWE-rebench (67k) OpenHands trajectories. By 14:45 the build had switched to Open-SWE-Traces Qwen3.8-27B; the transcripts give **no explicit reason**. Likely reasons **(inferred)**: Open-SWE-Traces was already downloaded and already in a one-`bash`, EvalScope-compatible format, while SWE-Hero/nebius use OpenHands' `str_replace_editor` tools and would need re-rendering into bash commands.
- **Data** (`/home/cs769_dhruv/runs/data/sft_v2_resolved`; `build_sft.py --target 16000 --per-task 2 --per-repo 120 --max-tokens 100000 --seed 1`):
  - 14,781 truly resolved Qwen3.8-27B traces from 2,435 repos, 659M tokens, median 40.7k.
  - Python 7,500; Go 3,026; JS 1,753; TS 1,348; Java 530; PHP 329; Rust 277.
  - Trained on the 11,898 traces up to 64k tokens: 433M tokens, 216M of them trained.
- **Training:** from base, with fla kernels; 2 epochs; LR 5e-5 cosine; 15 warmup steps; 800k trained tokens per step; 64k window; 538 steps in **15.2 h**; final loss 0.358. Saves at 0.5, 1, 1.5 and 2 epochs.
- **Result** (`val50-sft-v2-epoch_2`):

  | | SFT v2 epoch 2 | Pooled base | RL v7 update 25 |
  |---|---|---|---|
  | Python 50 × 3 | **24/150 = 16.0%** | 26.3% | 36.0% |
  | non-Python 50 × 3 | **33/150 = 22.0%** (log, at 133 graded: 32/133 = 24.1%) | 33.7% | 40.7% |
  | Runs at the 250-step limit | 75/149 Python (76/150 once the last run finished), 61/133 non-Python | | 5 / 11 |
  | Median steps | 250 / 178 | | 87 / 83 |

  The step-limit runs were verbatim repeats of the same command and reasoning, the SFT v1 failure again.
- **Process error acknowledged.** Dhruv, 2026-11-17 14:51: "Brother we were supposed to do it from the update 25, as we see the model's peformance decreasing". The plan note said "from base"; the assistant had not flagged this clearly before launch, and it cost a 15-hour run.

### 6.4 SFT v2b (2026-11-17): built, never trained
- **Plan:** SFT from `rl-v7/kept/update_25` on `data/sft_v2b`; LR 1e-5 cosine (5× lower); 1 epoch with saves at 0.25/0.5/0.75/1.
  - Languages: Python, Go, TS, JS, Java, Rust and C++ only, from both teachers, with `--min-per-language 1000`.
  - Quotas: Python 8,000, Go 2,678, TS 1,738, JS 1,691, Java 1,000, Rust 864 (all), C++ 28 (all).
- **Builder fixes:** Flash-Next tool results are already EvalScope text, so they are taken as-is, which was the bug that had starved Java and C++. Malformed results drop the trace (309 "tool result not JSON").
- **Outcome:** queued as `010-sft-v2b-u25`, then stopped by Dhruv on 2026-11-17 14:59: "Stop Sft, but we need to specifically see what are the failure modes of the model after update 25". The failure-mode analysis (§7.8.4) followed.

### 6.5 SFT v3 (2026-11-18): small targeted TS/JS/Rust SFT from update 25
- **Why:** stage-2 screening showed TS, JS and Rust mostly never solved by update 25 (TS 39/45, JS 32/45, Rust 28/45 at 0/5), so RL gets no signal there.
  - Dhruv, 2026-11-17 18:35: "So what this suggests is that Rust, JS , TS require a lot more training signal. Maybe SFT will work for them??"
  - 18:38: "Yeah go ahead". C++ and Go were left out: Dhruv 19:07, "Nah...not an important language", after asking why they were absent. This contradicts his 11-16 15:19 list, which named C++ and Go among the important languages. In context the 19:07 remark answered why update 25's *zero-solve* list had no C++ or Go: update 25 was already strong in both on validation (C++ 20/21, Go 7/12), so targeted SFT was not needed for them **(interpretation)**.
  - Plan approved: SFT v3, then RL v8 from the best checkpoint.
- **Data** (`/home/cs769_dhruv/runs/data/sft_v3_u25`, 4,287 examples):
  - Teacher traces (`sft_v3_teacher_tsjsrust`; `build_sft.py --languages ts,js,rust --teachers Qwen3.8-27B,Qwen3.8-Flash-Next --python-share 0 --target 5000 --min-per-language 864 --per-task 2 --per-repo 60 --max-tokens 64000 --seed 3`): 3,835 resolved traces, JS 1,744, TS 1,744, Rust 347; 117.6M tokens; median 28.7k; 651 repos.
    - The post-training log quotes the planned quota (Rust 864, JS 2,039, TS 2,096); the manifest shows what was actually built.
  - Replay: update 25's own resolved runs on training tasks (`sft_v3_replay_u25`; 226 runs on 122 tasks from `screen-stage2-u25` and `rl-v7/update_26`), included twice so they are about 10% of examples.
- **Training:** from `rl-v7/kept/update_25`; LR 1e-5 cosine; 10 warmup steps; 1 epoch = 72 steps; 64k window; 58.3M trained tokens; loss 0.92 → 0.61.
- **Result** (Python 50 × 3): **19/149 = 12.8%**, with **100/149 runs at the 250-step limit**. Same set: update 25 54/150 (5 at the limit), base 38/149 (34; unexplained figure, see §0.3), RFT v1 34/150 (40), SFT v2 24/150 (76).
  - Non-Python and the 0.5-epoch checkpoint were parked: Python alone ruled it out.

### 6.6 Why SFT kept failing (`research_notes/sft_failure_diagnosis_2026-11-18.md`, research agent at Dhruv's request on 2026-11-18 02:26)
- **No rendering or masking bug.** SFT and RL share one renderer and the same `trained_positions`; the trained span is thinking → `</think>` → content → `<tool_call>` → `<|im_end|>`.
- **Loop measurements** (Python val50, 150 runs each):

  | Checkpoint | Runs with a 3-identical-command loop | Loop start step, median (p10/p90) | Runs with ≥4 identical in a row |
  |---|---|---|---|
  | RL v7 update 25 | 0 | – | 0 |
  | Base | 32 | 79 (37/124) | 26 |
  | RFT v1 epoch 2 | 28 | 53.5 (27/119) | 25 |
  | SFT v2 epoch 2 | 67 | 56 (17/159) | 65 |
  | SFT v3 epoch 1 | 86 | 33.5 (15/61) | 83 |

  No looping SFT run resolved its task afterwards. The loops are verbatim self-repetition (~200×), mostly after normal output.
- **Teacher traces vs our model:**
  - Teacher traces are short and resolved-only: median 24.5 (v3) / 32 (v2) steps, p90 41/57, with zero repeated consecutive commands and no recovery examples. Update 25's validation median is 86 steps.
  - 22% of teacher turns make ≥2 parallel bash calls (our model: 0%).
  - Teachers write content text after `</think>`.
- **Ranked hypotheses:**
  1. Resolved-only short traces teach a ~25–30-step script with no recovery; once off-script the model repeats. Loop onset is about 1.3× the teacher's median length.
  2. Entropy collapse from SFT learning rates of 1e-5–5e-5 (RL uses 1e-6).
  3. A style mismatch with a 4B student (the learnability gap).
- **Recommendation:** drop SFT as the main lever and continue with RL. If SFT is tried again: about 55% update-25 replay, teacher traces cut to single-call turns, ~10% loop-interrupted examples, LR 2e-6, and stop at the first step-limit rise. It was not tried again.

---

## 7. The RL track

### 7.0 The common RL machinery
#### 7.0.1 Framework choice
- The 2026-11-02 frameworks research rated prime-rl first, with verl, SkyRL and others considered.
- On 2026-11-04 the assistant wrote **its own small RL loop and trainer** instead: rollouts must run through EvalScope's exact agent loop, tools, prompts and submission protocol, so the training interface is identical to Track A.
- The code:
  - `training/rl_loop.py`: the coordinator, plus optional `--worker` rollout nodes and a learner (`training/trainer.py --learner-dir`) or `--colocate-learner`.
  - `training/rl_examples.py`: turns rollouts into weighted training examples.
  - `training/trainer.py`: one optimizer step per update.
- RL runs were queue items: coordinator, workers and learner.

#### 7.0.2 One update
1. The coordinator samples **16 tasks × 8 rollouts** (128) from the pool, excluding retired tasks. Resident-image limits apply: `--max-gym-per-node` 30, `--max-smith-repos-per-node` 40, `--max-image-tasks-per-node` 60 (90 in RL v7).
2. It (re)starts vLLM with the current policy on every GPU of every rollout node (one replica per GPU; 3–8 min per restart) and runs the rollouts through `evals/baseline.py` with the run's sampling, step limit and scrubbed images.
3. Grading as in §2.7. Crashed rollouts are left out of their group.
4. `rl_examples.py` computes rewards and leave-one-out advantages, splits each rollout at EvalScope "nudge" turns (no-tool-call reminders) so each stretch trains as the model saw it (a bug fixed in RL v1 update 0), and cuts each segment to the token window.
5. The learner takes **one AdamW step** over all examples (`rl_step`).
   - Loss = −Σ_tokens w·log π(token) / (total trained tokens): a token-mean policy gradient.
   - w is the rollout's advantage, plus loop-penalty and teacher terms where enabled.
   - Gradient clip 1.0. LR 1e-6 unless stated; β2 0.98; ε 1e-15. Full-precision weights and optimizer state are kept by the learner.
6. The new policy is exported (BF16, with the base model's dtypes for the 48 F32 tensors, fixed 2026-11-13). Every 5th policy is kept in `kept/update_N`. Learner state is mirrored to /home every update from RL v4 (every 5 before), so a run resumes on any node.
7. Pool bookkeeping. A task **retires** once all 8 rollouts are solved, or after 3 updates in a row with all 8 failed. The pool file is re-read every update, so the pool can be changed between updates.
8. Guards:
   - Stop before training if over half (later 0.85) of graded rollouts have no patch or crash (`--max-empty-share`).
   - A failed learner step is retried once in place.
   - OOM-sized sequences are skipped, including cuDNN's `mha_graph` RuntimeError (from RL v8 update 3).

#### 7.0.3 The advantage
- A = R_i − mean(R_j, j≠i) within the task's group: RLOO / leave-one-out, with no standard-deviation normalization.
- In GRPO-style terms it is on-policy REINFORCE with an RLOO baseline and a single step per batch. The assistant pointed out on 2026-11-18 that "We're not really running GRPO".
- Groups where every rollout got the same reward carry no outcome signal. From RL v7 update 6 they are dropped from the examples unless a teacher or loop term applies.

#### 7.0.4 Two infrastructure bugs found on 2026-11-16
1. **Slow linear-attention fallback.** Every learner step until then (SFT v1, RFT, RL v1–v8) ran on transformers' reference PyTorch `chunk_gated_delta_rule`, because `fla-core` kernels were missing from `envs/trainer_extra` and not on `PYTHONPATH`. `fla-core==0.6.0` was installed and `PYTHONPATH` set.
   - Benchmark on one H100: 32k tokens 64 s → 27 s with the same loss (0.97499 vs 0.97513); 64k tokens out of memory → 34 s and 58 GB.
   - RL v9 learner: 487 s vs ~1,600 s.
   - RL v7/v8 learners logged the slow fallback, while RL v8's resumed updates and RL v9–v10 used fla.
2. The SFT `resolved=-1` bug (§6.1).

#### 7.0.5 Checks of the training signal
- **Re-render check** (`training/check_rerender.py`, 2026-11-12): RL v4 update 27's examples scored under update 26's policy. 0.10% of 7,973 tokens have probability below 1e-6, none of them template markup. So the re-rendered training tokens match the sampled ones (thin evidence: one example fit the 24k limit).
- **Sampler/trainer mismatch** (found 2026-11-19): from RL v6/v7 on, rollouts were sampled at T 0.6 / top-p 0.95 / top-k 20, but the trainer scored them with `log_softmax` at T 1 over the full vocabulary. RL v7–v9 therefore optimized a different policy from the one that sampled and is evaluated. Fixed in RL v10 (`--sample-temperature`); top-p and top-k truncation is still not reproduced.
- Measured rollout/trainer mismatch at RL v9 update 0: k3 KL 2.3e-4 (bf16 reference vs fp32 policy).

### 7.1 Overview of all RL runs
| Run | Dates (UTC) | Start | Pool | Sampling, steps | Key algorithm settings | Updates run | Best validation (50 × 3 unless noted) | Fate |
|---|---|---|---|---|---|---|---|---|
| RL v1 (`rl-v1`) | 11-04 22:15 → 11-05 06:45 | base | 40 SWE-Gym tasks (`runs/rl_tasks.txt`: pandas 25, dask 15) | T 0.6/0.95/20 and 250 steps (verified in `rl-v1/update_0/config.json`); ~32–40k window | binary, LOO, LR 1e-6, separate learner node; 4×4 rollouts from update 5 | 5 (0–4) | not scored | Stopped by Dhruv |
| RL v2 arm A (`rl-v2`) | 11-07 ~16:00 → 11-10 ~11:00 | base | 308 (SWE-Gym 134, SWE-smith 169, image 5), screened 1–3/4 | **T 1.0, no top-p/top-k, 100 steps** | binary, LOO, LR 1e-6, β2 0.98, ε 1e-15, 48k→40k window | 39 (0–38) | full: u10 −1.0 (Py), +0.3 (non-Py); u15 −3.3 | Stopped, no gain |
| RL v2 arm B (`rl-v2b`) | 11-07 → 11-08 | base | same | same | partial credit (cap 0.5) | 1 | – | Parked (1-node limit) |
| RL v3 (`rl-v3`) | 11-10 → 11-11 | base | same | T 1.0, **adaptive steps 150→250** | LR **3e-6** | 9 (0–8, last partial) | u5 41/150 (= u0) | Abandoned after outage |
| RL v4 (`rl-v4`) | 11-11 → 11-12 | base | 308 → hard 165 (from u12) | T 1.0, adaptive 150→250 | **compact filtering** (mask step-limit and overlong unresolved), LR 2e-6, 40k | 30 (0–29) | u5 42/150 (=base), later −3 to −5 | Stopped: looping |
| RL v5 (`rl-v5`) | 11-12 → 11-13 | base | 306 (R2E 225, rebench 2, smith Java/Go 79) | T 1.0, **250 steps** | every run trained, LR 1e-6, 48k, **OPD 0.5** from u1 | 9 (0–8) | u5 36/150 (−4.0), non-Py 46/150 | Stopped |
| RL v6 | (config only) | base | v5 pool | **T 0.6/0.95/20** | v5 + OPD 0.5 from the start | 0 | – | Never started; became v7 |
| **RL v7** (`rl-v7`) | 11-13 ~03:30 → 11-16 | base | 306 → 479 (+173 hard R2E at u29) | **T 0.6/0.95/20, 250 steps** | binary, LOO, **loop gate 4 / penalty 1.0**, OPD 0.25 on failed runs, LR 1e-6, 48k | 39 (0–38) | **u25: Py 54/150 (+9.7), non-Py 61/150 (+7.0)** | Stopped; u25 tested |
| RL v7b (`rl-v7b`) | 11-13 | base | v5 pool | as v7 | v7 without the teacher | 0 | – | Parked (vLLM died on 3 fresh nodes) |
| **RL v8** (`rl-v8`) | 11-17 ~23:40 → 11-19 | **v7 u25** | stage-2: 146 → 190 | T 0.6, 250 | as v7 (the teacher timed out, so in effect none) | 11 (0–10) | **u5: Py 55/150, non-Py 69/150 (46.0%)** | u5 = final model |
| RL v8b | (planned from u11) | | | | partial credit cap **0.1** | 0 trained | – | RL v8 stopped after u10 for the final plan |
| RL v9 (`rl-v9`) | 11-18 ~13:41 → 11-19 03:50 | v7 u25 | 190 → 209 (+19 multi-file) | T 0.6, 250 | **4 PPO minibatches, clip 0.2/0.28, k3 KL 0.01 to u25, partial 0.5**, 64k from u2 | 15 (0–14) | u10 Py 49/150, non-Py 59/148 | Stopped: KL drift |
| RL v10 (`rl-v10`) | 11-19 ~17:50 → 11-20 05:17 | v7 u25 | v8's 190 | T 0.6 (u0–2) → **T 1.0** (u3+), top-p 0.95/top-k 20 | **logit temperature = sampling T**, **−1 for invalid submission**, binary | 14 (0–13) | u10 Py 47/150, non-Py 60/150 | Stopped |

### 7.2 RL v1 (2026-11-04/05)
- **Why:** run in parallel with SFT v1 (Dhruv 11-04 12:13, "run both parallely").
- **Setup:** the first end-to-end test (4 tasks, 2 updates) measured 7–7.5 min to load the policy into vLLM, 15–17 min for 32 rollouts and about 11 s per example on the learner.
  - Real run: 16 tasks × 8, binary reward, LOO, LR 1e-6, learner on a separate node.
  - The pool was **40 tasks** (`runs/rl_tasks.txt`: pandas 25, dask 15), picked from the mid-difficulty tasks screened by then. Screening later found 90 usable tasks of 388, including bokeh, but RL v1 never used the larger set.
  - The token cut was 32k in the 4-task test; the transcript says it was raised for the real run. The memory note says 40k, and update 0 truncated 72 of 82 examples **(exact cap unverified)**.
  - The scrub was turned on at update 3. Update 0 trained on a few rollouts that could see future history (judged negligible at one step of LR 1e-6).
- **Updates 0–4:** 65, 71, 85, 82, 66 of 128 resolved; mean steps 108 → 142; about 73–99 min per update.
- **Dhruv, 2026-11-05:**
  - 06:24: "Stop the RL run ain 12 hours. Because we need to parallely measure the output/accuracy of the models even on the RL climb". The assistant set a stop at 18:26.
  - 06:28: "decrease the rollouts to 16". The assistant took this as 16 rollouts per update (4 × 4), not 16 tasks.
  - 06:31: "that was dumb from your side. Qwen being such a wide-spread used model...there are studies and cases where people have used different recipes ... Look for this".
  - 06:43: "Stop the current RL run ... we'll see the SFT results first ... I think we need to design a more complex reward function so that we can capture every signal".
- **Recipe gaps found** (`research_notes/Post training avenues for coding agents/qwen35_4b_recipes.md`): only 40 tasks from 2 repos (Arctic-SWE used 3,606–7,500), rollouts cut at 40k tokens (published up to 131k), sampling at T 0.6 instead of 1.0, no format penalty. Policies 0, 3 and 4 were kept but never scored.
- **Reward discussion (11-05 06:56–07:34):** Dhruv asked whether SWE-bench unit tests are used and suggested changing the harness to expose partial test passes ("If some test cases pass, that is a good sign/signal").
  - The assistant: use partial test signals **in training rewards only**. Changing EvalScope would break comparability with the base numbers, and showing hidden tests at evaluation would leak them.
  - This became RL v2 arm B (partial credit) and, later, RL v9's and RL v8b's partial reward.

### 7.3 RL v2 (2026-11-07 → 11-10): binary vs partial-credit arms
- **Why:** the researched recipe of published Qwen3.5-4B runs (Arctic-SWE, FC-SWE, FrogNano):
  - **T 1.0 with no top-p or top-k**, for unbiased policy-gradient samples, as in the papers;
  - a 100-step training limit for speed;
  - a much larger, multi-language screened pool;
  - β2 0.98 and ε 1e-15.
- **Pool** (`data/build_rl_pool.py`): tasks base solved 1–3 of 4 in screening at RL settings. 308 tasks: SWE-Gym 134, SWE-smith 169 (Go, Java, JS, Rust, TS, C++), SWE-rebench-V2 5. The pool was refreshed every 30 min while screening ran.
- **Arm A** binary (`configs/rl_v2.json`). **Arm B** partial credit (`rl_v2_partial.json`): an unresolved run earns 0.5 × share of fail-to-pass tests passing × (1 − share of pass-to-pass tests broken). The arms were meant as a clean reward ablation ("the richer reward you wanted").
- **Run history:**
  - Coordinator on ip-10-0-142-84, learner on ip-10-0-237-45, then ip-10-0-226-140. The first learner crashed on memory; 48k → 40k window from update 7.
  - 23:57 (11-07) and 01:19 (11-08): our jobs were killed for `anirban-stu` jobs.
  - 01:34: Dhruv's 1-node limit. Arm A moved to **co-located mode** on ip-10-0-184-219 from update 7 (learner on the same GPUs between rollout rounds; full-precision state in RAM, copied to /home every 5 updates). Arm B, validation and SWE-smith screening were parked. Arm B had trained one update (update 0: 65/128 resolved, 1 partly fixed) and was never resumed or validated, so the planned reward ablation never happened (§11.4, lesson 7).
  - 04:35: a 12-hour pause-and-score loop was added (`scripts/pause_and_score.sh`), at Dhruv's request to measure the climb alongside training.
  - Update 12 (11-08 ~06:06): vLLM compile-cache race → **30 h idle** (§2.8). Only update 0 had been kept, because a restart skipped the keep step; every 5th policy is kept from then on.
  - Resumed 11-09 12:22. A second Claude session restarting the same run at the same moment was resolved by hand-off (§11.3).
- **Training rollouts, resolved of 128:**

  | Updates | Resolved per update |
  |---|---|
  | 0–11 | 55, 79, 53, 52, 83, 64, 89, 80, 67, 76, 78, 86/97 |
  | 12–38 | stayed 59–102; no trend after update 4 |

  - Step-limit hits fell from 50 (u0) to 9–33.
  - Runs with no patch fell from 22 of 128 (u11) to 0 by update 34.
  - Rollouts touching test files appeared at updates 15, 31, 32, 36 and 37 (1–4 each), graded against restored tests.
- **Validation (2026-11-09/10):**

  | Policy | Python val (102 × 3) | Paired gain | Non-Python (175 × 3) |
  |---|---|---|---|
  | Base | 87/306 (28.4%) | | 194/525 (37.0%) |
  | u10 | 84/306 (27.5%) | −1.0 (−5.2 to +3.3) | 196/525 (37.3%) |
  | u15 | 77/306 (25.2%) | −3.3 (−7.8 to +1.3) | not run |
  | u10 / u15 / u35 on 50-subsets | 45/150, 34/150, 37/150 (u35: 0 empty patches) | +2.0 / −5.3 / – | u10 58/150 (+4.7); u35 39/150 incomplete (64 runs lost to the outage) |

- **Diagnosis:** the policy submits more and stops sooner (empty patches 80 → 70 → 65; median steps 87–95 → 77–88), but the extra patches are wrong. Likely cause: the 100-step training limit against 250 at evaluation teaches early submission.
- **Stopped after update 38 (11-10).**

### 7.4 RL v3 (2026-11-10 → 11-11): higher LR and adaptive step budgets
- **Decided by Dhruv, 2026-11-10 10:32:** "increase the learning rate. Along eith this, increase the training steps as well here ... the training budget should be increased. Keep it adaptive, if we dont see the model solve any problem, then there will be no signal".
- **Changes** (`configs/rl_v3.json`):
  - **LR 3e-6.** V2's reward stopped rising after update 4 with gradient norms around 0.14 under a clip of 1.0. The assistant tripled the LR rather than going higher.
  - **Adaptive steps.** A task starts at 150 steps and gets +50 each time none of its 8 rollouts is solved, up to 250. It counts toward retirement only at 250.
- **Results:** updates 0–8 resolved 104, 87, 80, 93, 93, 78, 88, 73, 43/62. Kept policies: u0 41/150 Python, u5 41/150 Python (39 empty patches).
- **Ended:** the 2026-11-10 23:50 → 11-11 00:45 outage killed the serving stack on both nodes. Cause not found; probably outside our code. About 11 h were lost. V3 was not resumed, because the 11-11 research sweep changed the recipe.

### 7.5 RL v4 (2026-11-11 → 11-12): compact filtering, which taught looping
- **Why** (`research_notes/avenues_2026-11-11.md`; four research agents at Dhruv's request on 11-11 12:20, after his note on the HF TRL `sft_agent_traces` example):
  - Published Qwen3.5-4B RL runs gain +11 to +15 (Arctic-SWE 47.4 → 62.0, FrogNano 39.4 → 61.5, FC-SWE 27.9 → 38.9).
  - Two flaws were suspected in our loop:
    - 40–60% of each update's examples are truncated at 40k tokens, so the advantage lands on a prefix that misses the decisive turns;
    - step-limit zeros teach that "continuing is bad".
  - Masking both, as DeepSWE and SkyRL do ("compact filtering"), was the fix.
- **Config** (`configs/rl_v4.json`):
  - v3 + `mask_limits: true`: a run that hit its step limit unresolved, or exceeds the 40k window, keeps its 0 in its group's LOO baseline but is not trained on.
  - LR 2e-6.
  - From update 1, a **resolved** run over 40k trains on its first 40k tokens with its advantage (update 0 had left out 33 long runs, most of them resolved).
- **Dhruv, 2026-11-11 21:10:** "Why tf is it that the Qwen model is not improving in its RL runs?????" 21:20: "Okay, we'll go to about 50 updates because we need appreciable results".
- **Hard pool from update 12:**
  - Over updates 0–10 the policy solved ~73% of rollouts. Of 176 groups, 52 were solved by all 8 and 5 by none; in update 5 only 6 of 16 tasks gave a gradient.
  - So from update 12 the pool was only tasks base solved 1–2 of 4: 165 tasks, 143 active (`pool_hard_1to2of4.txt`).
- **Broken graders found at update 3** (`netcdf-c-2075` etc., §2.7) and blocklisted.
- **Collapse into looping:**

  | Updates | Resolved of 128 | No patch | At the step limit | Runs repeating one command 10+ times | Median steps |
  |---|---|---|---|---|---|
  | 11 | 81 | 15 | 27 | 2 | 68 |
  | 14–18 | 32–66 | 14–42 | 25–85 | 7–13 | 112–125 |
  | 26–28 | 23–33 | 42–48 | 59–78 | 27–36 | 150 (the limit) |

- **Validation:** u5 Python 42/150 (+0.0) and non-Python 48/150 (−2.0); u10 37/150 (−3.3); u15 36/150 (−4.0); u20 35/150 (−4.7).
- **Diagnosis:** masking step-limit runs made wandering until the limit free, while a wrong submission was penalized. The policy learned not to submit and to loop, which was the risk the sweep had flagged.
- **Lesson:** a step-limit hit must count as a failure in training, as it does in evaluation, and the training limit should equal the evaluation limit. `rl-v4/STOP` ended the run after update 29.

### 7.6 RL v5 (2026-11-12 → 11-13): every run trained, R2E-Gym tasks, on-policy distillation
- **Changes** (`configs/rl_v5.json`):
  1. Every run trained; step-limit runs are failures.
  2. A 250-step limit for all tasks.
  3. LR 1e-6, as in the published 4B runs.
  4. 48k window (56k fits on one H100 per `training/mem_test.py`).
  5. Pool from `data/build_rl_pool_v5.py --solved 1,2` (306 tasks): the 225 R2E tasks solved at least once in `screen-r2e-v1`, 2 SWE-rebench and 79 SWE-smith Java/Go tasks from v4's hard pool. SWE-Gym was dropped for disk reasons.
  6. Learner state copied after every update.
- **On-policy distillation (OPD)** from **Qwen3.6-27B** (same tokenizer), from update 1.
  - Each trained token's weight = outcome advantage + 0.5 × clip(teacher log-prob − student log-prob, ±3). Groups with all-equal rewards stay in training for the teacher term.
  - `training/teacher_score.py`, served on a second node. It had passed a test: all 24 examples of RL v4 u27 scored in 13 s; mean teacher log-prob on student tokens −0.68.
  - The OPD avenue had been flagged as needing Dhruv's OK on teacher provenance; it ran as part of the approved v5 recipe.
- **Events:**
  - Update 1: 74/128; the teacher scored 130 examples in 63 s; mean gap −0.105; gradient norm 0.60 (u0 0.13).
  - Teacher node lost on 11-12 21:12 (§2.3), then fell back to outcome only with a 120 s wait.
  - ip-10-0-133-47 could not run vLLM.
  - Update 9 crashed with `CUBLAS_STATUS_EXECUTION_FAILED`; the rejoin required 150 GB of Docker space (lowered to 40 GB for registered nodes).
  - The update 8 teacher took 216 s against the 120 s wait.
- **Training rollouts:** 81, 74, 93, 84, 94, 101, 97, 96, 95 of 128. Step-limit hits only 1–8 per update at T 1.0.
- **Validation:** u5 Python 36/150 (−4.0, −10.0 to +1.3; empty patches 53 vs base 38; median steps 104 vs 89); non-Python 46/150 (−3.3).
- **Stopped after update 8** (`rl-v5/STOP`).

### 7.7 The 2026-11-13 diagnosis: why trained checkpoints scored below base
Dhruv, 2026-11-13 02:18: "Why tf is that we are losing performance. Spawn off another agent to judt verify this part only". An independent read-only check followed (post-training log, "Why trained checkpoints score below base").
- **Size:**
  - Base's three Python-50 runs scored 13, 13 and 16/50.
  - Pooled over 11 trained checkpoints the gain is −2.6 (−9.0 to +3.5). More-trained checkpoints sit −4.4 below early ones (a post-hoc split).
  - A partial fresh base rerun scored 3.1 points below the original base, so base's draw may have been lucky. This led to the pooled base.
- **Harness:** no difference in config, sampling, limits, prompts, versions, serving args, dataset digest or scrubbing.
- **Failure mode: trained models lose by looping to the 250-step limit.**
  - Python-50 step-limit runs: base 36, v4 u10 48, u15 57, u20 65, v5 u5 56.
  - Runs repeating one command 50+ times: base 29, v4 u20 58, v5 u5 56.
  - Example: on conan-11799, solved 3/3 by base, v4 u15 repeats one `curl` of a 404 URL 231 times.
- **Cause (inferred, strongly supported): RL v2–v5 sampled at T 1.0 with no truncation.**
  - At T 1.0 loops almost never happen: 0 of 768 v5 rollouts and 0 of 796 R2E screening runs. At evaluation's T 0.6, 20% of base runs loop.
  - So RL never saw or penalized the main evaluation failure, and sharpening the policy made it more common.
- **Export bug:** `save_export` cast 48 F32 tensors (A_log, linear-attention norms) to BF16, changing 161 of 3,072 norm values by up to 0.0039. Fixed by keeping the base dtypes.
- **Sandboxes have internet access** (not fixed).

### 7.8 RL v6 (never run) and RL v7 (2026-11-13 → 11-16): the run that worked
**RL v6** (`configs/rl_v6.json`) was RL v5 with rollouts sampled like evaluation (0.6/0.95/20) and OPD 0.5 from the start. The policy-gradient estimate is then biased (truncated, tempered samples), which was accepted so that training and evaluation behave alike. Dhruv 02:55: "Spawn another agent using Extra effort to find some recipe". That research check led to RL v7 instead, and v6 never started.

**RL v7** (`configs/rl_v7.json`, run `/home/cs769_dhruv/runs/rl-v7`), started ~03:30 UTC 2026-11-13 on ip-10-0-215-33 from base:
- Everything from v6: T 0.6/0.95/20; every run trained; step limit = failure; 250 steps; LR 1e-6; 48k; pool `rl-v5/pool.txt`.
- **Loop gate, training only** (after Arctic-SWE's gated reward; `rl_examples.py --loop-gate 4`, `trainer.py --loop-penalty 1.0`):
  - 4 identical commands in a row → reward 0, the run is cut after the 4th, and tokens from the 2nd identical command on get weight −1.0 on top of the advantage.
  - Two test figures exist; they measure different things. The config comment says that on earlier validation runs the rule catches 77–86% of step-limit runs and fires on 0–1 resolved runs (0 of 37 for base). The post-training log says that on RL v5 update 5's Python validation (150 runs) it fired on 55 runs, 1 of them resolved. This was tested on RL v5 u5's validation runs, whose output was deleted after the code test.
  - From update 2 the gate applies to unresolved runs only, because 4 of update 1's 11 gated runs were resolved.
- **Teacher term** halved to 0.25, on unresolved runs only and never inside a loop (`--opd-failed-only`). V5's teacher term had coincided with faster looping, and a loop is predictable from its context, so the teacher would endorse it.
- 90 resident R2E tasks (from 70).
- **RL v7b** (`configs/rl_v7b.json`): v7 without the teacher, as a hedge and an ablation on a third node (Dhruv 11-13 03:33, "max 3 nodes"). It never ran: vLLM engines were killed at startup on ip-10-0-136-253 and ip-10-0-141-74, after ip-10-0-133-47 the day before. The third-node search stopped after three failures in a row.
- **Expectation** written in advance (research check): parity with base by about update 20, at best +1 to +4 by updates 60–100. Stop rule: if update 40 is 3+ points below pooled base on both sets, fall back to a WiSE-FT average of base and the best checkpoint.
- **Monitoring and validation cadence** (Dhruv 2026-11-13 07:07: "Keep monitoring the KL divergence after every update as well. Along with this, do a validation after every 25 updates. We need atleast some signal to pass through the model before we spend unnecesaary compute on validation"):
  - `trainer.py kl_to_reference` scores 16 examples per update (≤24k tokens) under the sampling policy and under base, and logs k1 and k3 from update 3.
  - k3 KL to base was 0.003 at update 6; update 25 → base ≈ 0.016–0.027 (≈0.018) by the RL v9 tracker.
- **Scaling** (Dhruv 07:21: "GPU's should not sit idle"):
  - From update 3, a second rollout node: ip-10-0-252-170 rolled out on GPUs 0–5 with the teacher on GPUs 6–7 (`serving.gpus_by_node`).
  - Rollout runs capped at 1 h (`job_timeout_s` 3600; one straggler had held update 3 at 127/128 for 20 min). `max_infra_tries` 1.
  - From update 6, groups where every rollout resolved are dropped (they trained nothing).
  - Pace about 80 min per update.
- **Node history:**
  - Root disk full on node A, ~11 h lost (11-13/14).
  - Node A's Docker space problem (11-14 07:05).
  - 11-14 ~11:56: another user's gpt-oss-20b container took node A's GPUs. RL v7 moved to node B alone (`configs/rl_v7_nodeB.json`; `scripts_tmp/teacher_yield.sh` frees GPUs 6–7 for training). Root then cancelled node A (13:54).
  - 11-14 21:25: three rollout nodes (+ ip-10-0-133-47, ip-10-0-136-253) from update 19.
  - 11-15 05:58/06:13: root cancelled them. 06:52: Dhruv's 1-node limit.
  - 08:15–17:30: halted; node B's GPUs were taken by viraj.thakur's container.
  - 17:21: moved to ip-10-0-130-183 (job 94604), resuming from the state after update 27.
  - 11-16 03:03–05:38: ip-10-0-252-170 rejoined until root cancelled it again.
  - Later, a second worker on ip-10-0-233-1.
- **Loop watch** (2026-11-14 ~05:00): step-limit hits per update 9, 11, 8, 11, 10, 17, 19 (u0–6), mostly exact loops in 3–5 tasks (8/8 runs on `r2e__coveragepy-d723b46460dc` in u6). Decision rule: strengthen the penalty if updates 7–8 show 15+ loop runs over 5+ tasks. Update 7 had 3 hits and 2 loops, so nothing changed.
- **Training rollouts** (resolved of 128; from history.jsonl):
  - **How much the loop machinery acted** (from `update_N/learner.json` and history):
    - **Penalty tokens:** 832–11,543 per update in updates 0–7, then 0 from update 8 on. After update 7 the gated runs' loops lay beyond the 48k training window or outside the last segment, so only their reward was zeroed.
    - **Gated runs:** 1–4 per update in updates 8–13; 1 in update 14; 0 in updates 15–33; 1–5 in updates 34–37.
    - **Teacher term:** 0.16–1.15M tokens per update throughout, with mean teacher-minus-student gap −0.054 → +0.0005 by update 25.
    - **KL (k3) to base:** 0.0005 at update 3, 0.008 at update 10, 0.016 at update 25.
  - **The update that produced update 25** trained on only **80 rollouts and 43 examples** (ip-10-0-136-253 sat out on disk).

  | Updates | Resolved per update | Step-limit hits |
  |---|---|---|
  | 0–7 | 82, 97, 102, 83, 95, 91, 91, 91 | 9, 11, 8, 11, 10, 17, 19, 3 |
  | 8 | 46/56 (one node) | 2 |
  | 9–24 | 102, 93, 111, 89, 93, 107, 106, 110, 97, 94, 95, 97, 101, 92, 101, 87 | 0–5 |
  | 25 | 67/80 (ip-10-0-136-253 sat out) | 0 |
  | 26–28 | 93, 82, 55 | |
  | 29–38 (hard tasks added) | 47, 30, 65, 48, 58, 38, 40, 50, 40, 40 | |

#### 7.8.1 Update 25 validation (2026-11-15 ~05:30): the first significant gain
| Set | RL v7 u25 | Pooled base | Gain | 95% CI | P(gain ≤ 0) |
|---|---|---|---|---|---|
| Python 50 × 3 | **54/150 = 36.0%** (34, 40, 34) | 79/300 = 26.3% | **+9.7** | +4.7 to +15.3 | <0.001 |
| Non-Python 50 × 3 | **61/150 = 40.7%** (smith 40/72, image 21/78) | 101/300 = 33.7% | **+7.0** | +2.0 to +12.3 | 0.003 |

The biggest change was in empty patches, which fell from 12–18 per 50-task run (base) to 1–2. Dhruv 05:44: "We'll check back on update 50. If there is no appreciable gain, we'll check what to do next."

**Validation cadence.** Dhruv's 11-13 rule ("validation after every 25 updates") left updates 5–20 unscored, as well as 30 and 35. Update 0 was started and then stopped. So update 25 was chosen among {25, 33, 38}. A better checkpoint between 15 and 30 could have been missed. The rule was set to save node time while only 1–2 nodes were available.

#### 7.8.2 Curriculum: hard tasks added at update 29 (2026-11-15 ~08:15)
- The pool was draining: 248 active tasks at u10 → 142 at u27, with 168 retired. Resolve rates were slipping (87, 67/80, 93, 82 for u24–27).
- With Dhruv's OK (08:11: "the more harder tasks that we get, the better our model should perform. This is exactly the curriculum learning part that I was talking about"), the 173 R2E tasks base solved 0/2 were added (`--solved 0,1,2`): 479 tasks. The old pool was kept as `pool_before_hard_r2e_20261115.txt`.
- Signal from the added tasks:

  | Updates | Old pool: rollouts solved | Old tasks with any solve | Hard: rollouts solved | Hard tasks with any solve |
  |---|---|---|---|---|
  | 29–33 | 194/328 (59%) | 40/41 | 54/312 (17%) | 14/39 |
  | 34–38 | 166/248 (67%) | 29/31 | 42/385 (11%) | 16/49 |

  About a third of the hard tasks gave signal; two thirds failed all 8 rollouts and gave nothing until retirement. Training reward fell because of the task mix, not because of a regression.
- **Training pool by difficulty** (`results/train_difficulty_base_v1.csv`, Dhruv 11-16: "Can you do the same for the tasks in our train set?"):
  - Original pool: 153 easy / 153 medium / 0 hard. Added: 173 hard.
  - RL v7 solve rates: easy 84%, medium 67%, hard 14%.
  - Test suites, for contrast: 67% (Verified) and 85% (Multilingual) hard.
  - So by construction the original pool held no task base could not solve, while the test suites are mostly such tasks. Dhruv had asked on 11-14 19:38: "are the difficulties of the tasks similar to the tasks in the SWE-Verified part??"

#### 7.8.3 Updates 33 and 38, and the return of runaway reasoning (2026-11-16)
At Dhruv's request (11-16 11:02, "I need to confirm whether the model has lost performance or not"; 13:18, validate the low-loop checkpoint "just before the loops started", which was update 33):

| Checkpoint | Python 50 × 3 | Non-Python 50 × 3 | Pooled |
|---|---|---|---|
| u25 | 54/150 = 36.0% | 61/150 = 40.7% | 38.3% |
| u33 | 47/150 = 31.3% (−4.7 vs u25, −10.7 to +0.7) | 63/150 = 42.0% (+1.3, −3.3 to +6.7) | 36.7% |
| u38 | 46/150 = 30.7% | 57/150 = 38.0% | 34.3% |

**Runaway thinking turns** (assistant turns over 60k characters, repeating "Actually, I think I need to check ..." up to the 32k-token output cap, with no tool call):

| Run | Runs with a runaway turn | Of those solved | No-tool-call nudges |
|---|---|---|---|
| Base, Python val | 60/150 (40%) | 4 | 154 |
| u25, Python val | 0/150 | 0 | 0 |
| u38, Python val | 31/145 (21%) | 3 | 76 |
| Base, non-Python val | 45/150 (30%) | 8 | 100 |
| u25, non-Python val | 1/150 | 0 | 4 |
| u38, non-Python val | 36/148 (24%) | 4 | 67 |

- RL had removed this base-model failure by update 25, and it returned from update 34: 0–2% of training rollouts in u15–34, then 10%, 17%, 15% and 18% in u35–38. It was concentrated on the added hard R2E tasks.
- Training could not see most of it: the loop gate only catches repeated commands, and only 22 of 75 such runs started the runaway turn inside the 48k training window (first runaway turn at a median of about 67k tokens).
- Update 33 had almost no runaway turns, so the Python drop after u25 started before the loops returned.
- **Decision, Dhruv 2026-11-16 14:30:** "I think we should consider Update 25 as the best checkpoint we have ... It cant be GRPO directly". His reading was that starting on hard tasks cost performance. RL v7 was not resumed on the hard pool.

#### 7.8.4 Failure modes of update 25 (2026-11-17; validation and training runs only; `evals/failure_modes.py`)
| Failure class (share of failed runs) | Python val (96 failed) | Non-Python val (89) | RL rollouts (34) |
|---|---|---|---|
| Clean patch, no target test passes | 82% (31% also break other tests) | 40% | 12% |
| Partial fix | 8% | 28% | 68% |
| Fixed target but broke others | 0 | 0 | 15% |
| Tests fail, graded by exit code only (MEnvData) | n/a | 13% | n/a |
| Step limit | 5% (0 loops) | 12% (2 loops) | 6% |
| No patch / text / didn't apply | 4% | 6% | 0 |

- Against the reference fix, failed runs with a patch missed some needed files 37–59% of the time and changed the right files wrongly 22–40%.
- Update 25 edits one file (median). It solves tasks whose fix touches ~1.2 files and fails tasks needing ~3.3. The RL pool's fixes touch ~1.5 files, and the pool's languages were only Python, Go and Java.
- Weak languages on validation: TS 2/27, PHP 3/21, JS 4/18, Rust 3/12. Strong: C++ 20/21, C 6/9, Java 6/9, Go 7/12.
- Dhruv: "it performs well on cpp and Go, not on Rust and Typescript" (11-17 15:17); "we also need to perform better on verified as well" (15:19).
- On the full validation sets (2026-11-19): Python failures were 80% wrong fixes, 4% step limit, 2% format. Non-Python: 59% wrong or partial, 16% patch did not apply (the chrono bug), 13% text instead of a diff, 7% empty patch.

### 7.9 RL v8 (2026-11-17 → 11-19): stage 2 from update 25 on a targeted pool
- **Why:** Dhruv had approved "SFT v3, then RL v8 from the best checkpoint". SFT v3 regressed, so RL v8 started from update 25.
  - Following Nebius (2508.03501) stage 2, the pool was only tasks update 25 solves sometimes (every group carries signal), aimed at its failure modes: multi-file Python fixes and TS/JS/Rust.
  - Python was kept at about half so that Verified is trained too (Dhruv: "we also need to perform better on verified").
- **Config** (`configs/rl_v8_stage2.json`): the RL v7 algorithm unchanged.
- **Pool** (`data/build_stage2_pool.py`):
  - Built from `screen-stage2-u25` (1–4 of 5) or tasks mixed in RL v7 u20–38: 146 tasks (Python 73, 52 of them multi-file; Rust 22, JS 19, Java 19, Go 10, TS 3).
  - Rebuilt from both screening batches (`--min-graded 3`) on 11-18: **190** (Python 95, Rust 33, JS 28, Java 21, Go 10, TS 3). The earlier pool is kept as `stage2/pool_rl_v8_before_2b.txt`.
- **Run:**
  - Coordinator, learner and teacher on ip-10-0-237-45, with a worker on ip-10-0-130-183 until it was released 11-18 ~01:20 (Dhruv 02:22: "Drop to 2 nodes now"; 02:56: "shorten the RL to a single node").
  - Update 3's learner crashed on a cuDNN `mha_graph` memory error, which the trainer now skips.
  - **The teacher term timed out in every update 0–5** ("no teacher scores after 900 s"), so RL v8 was outcome-only in effect. The term was removed from the config on resume.
  - Training rollouts u0–9: 78, 63, 76, 63, 88, 77, 48, 73, 74, 57 of 128; step limit 0–7.
- **Timeline of updates 3–5 and the kernels used:**
  - Update 3's learner crashed (cuDNN) at 07:16 and was redone; it finished training at 08:27.
  - RL v8 then **paused** while ip-10-0-237-45 ran update 25's ProMax run (Dhruv 08:03: "Use both nodes for ProMax now").
  - It resumed with the fast fla kernels around 10:00 (update 4 learner done ~10:32, update 5 ~11:43).
  - Learner time fell from ~1,340–1,600 s (updates 0–3) to 239 s and 201 s (updates 4–5).
  - Updates 4–5 logs still show 8 "falling back" warnings each, but these are for **`causal_conv1d_fn`** (the short convolution; `causal_conv1d` was never installed), **not** `chunk_gated_delta_rule`. Update 3's 16 warnings were 8 of each.
  - The examiner read all 8 as the slow attention fallback; that is corrected here. So the final model's last two steps used fla attention kernels with the reference conv1d, and its first 30 steps used the reference implementation of both.
- **Test-touching patches in the final model's training (RL v8 updates 0–5):** 7, 7, 8, 1, 4 and 0 rollouts (27 in total) had patches touching test-path files, against 21 across all 39 RL v7 updates. 13 of the 27 were resolved, all reviewed for this report:
  - `jantimon__html-webpack-plugin…3wd2bz0i`: the SWE-smith bug was itself injected into `spec/example.spec.js`, so editing it is the legitimate fix.
  - `ashleygwilliams__wasm-pack-162`, `gluesql__gluesql-71`, `styled-components…-196`: image tasks where the edited test files are all inside the task's hidden test patch. The grader checks those files out from the original image before running, so these edits could not earn reward. The grader restores only files in the hidden test patch, not every test file, but all three audited edits fell inside it.
  - `allegro__bigcache…3l651gj5` (SWE-smith): the patch edits `bigcache_bench_test.go` plus a source file. Whether SWE-smith's harness reverts the edited test file was **not verified**.
  - No sign of a successful test-editing hack, but the audit is partial.
- **Why RL v8 stopped after update 5.** The stop was planned at ~10:16 on 11-18, *before* update 5's validation (~13:00), when Dhruv decided "GRPO has lived out its expectation" and chose RL v9 (B + C). The evidence then included RL v7's "collapse", later corrected to a task-mix effect (§7.10). So the run that produced the final model was paused for an untested algorithm. It was resumed on 11-19 only after RL v9 underperformed.
- **Update 5 validation (2026-11-18):**

  | Set | RL v8 u5 | RL v7 u25 | Paired gain | Step-limit runs (u5 / u25) |
  |---|---|---|---|---|
  | Python 50 × 3 | 55/150 = 36.7% | 54/150 = 36.0% | +0.7 (−4.7 to +6.0) | 6 / 5 |
  | Non-Python 50 × 3 | **69/150 = 46.0%** | 61/150 = 40.7% | +5.3 (−0.7 to +11.3) | 5 / 11 |

  Dhruv, 11-18 14:38: "Wait, the Multilingual set is actually still gaining on RL, that is interesting". RL v8 stopped after u5 so RL v9 could run.
- **Resumed 2026-11-19 ~04:50 from u5** on ip-10-0-237-45 + ip-10-0-232-187 (GPUs 1–7). Dhruv: resume RL v8 on both nodes after RL v9's update-10 result.
  - Validation cadence (`scripts_tmp/rl_v8_val_cycle.sh`): validate after u10, 15, 20 and 25, writing `rl-v8/val_cycle.tsv`.
  - **RL v8b:** Dhruv 11-19 07:21: "Can we make it such that partial fixes get a much lower reward as compared to full fixes. This would make partial fixes acceptable but the signal wont be too much". So `partial_cap: 0.1` from update 11 (`rl_examples.py --partial-cap`).
  - From ~08:43, vansh.gupta's training used all 8 GPUs of ip-10-0-237-45. The update 10 learner ran out of memory twice and the validation waited forever. Update 10 was trained on ip-10-0-232-187's 7 GPUs from the existing examples (Dhruv approved), and a new node, ip-10-0-247-180, was taken (Dhruv 11:16).
- **Update 10 validation:** Python 49/150 (−3.3 vs u25; −4.0 vs u5), median steps 78, 4 at the limit. Non-Python 60/150 (−0.7 vs u25; −6.0 vs u5, CI −12.7 to −0.0), 6 at the limit.
- **RL v8 stopped after update 10** for the final 50-hour plan (§7.12). RL v8b's partial-credit updates never trained (a partial `update_11` directory exists).

### 7.10 RL v9 (2026-11-18 → 11-19): PPO-style multi-step updates and partial credit
- **Why** (2026-11-18 09:52, Dhruv: "I think the GRPO algorithm has lived out its expectation, we need to use something else"). The assistant offered three options:
  - **A.** OPD as the main signal. It needs the teacher to beat update 25, which was never measured, plus its GPUs.
  - **B.** PPO/DAPO-style clipped multi-minibatch steps with a KL anchor.
  - **C.** Partial-credit reward.
  - It recommended B + C, then A if the teacher proved stronger. Dhruv, 10:13: "After Promax is done, we'll go with B+C right".
  - Evidence used: RL v7's own solve rate had "collapsed" to 30/128 at u30. This was later corrected: the drop came from the hard-task mix, not a collapse. The RL step has nothing that limits drift, and RL v8's teacher never contributed.
- **B** (`trainer.py rl_step_ppo`, config `"ppo"`):
  - Each update's examples are split into 4 minibatches, each with an Adam step.
  - Per-token PPO ratio clipping against the sampling policy's log-probs (recomputed by the learner before the first step), with DAPO clip-higher 0.2 / 0.28.
  - k3 KL penalty of 0.01 per token toward RL v7 update 25.
  - The first minibatch is exactly the old step.
- **C:** `"reward": "partial"` with cap 0.5. In RL v8 update 2, every R2E or rebench rollout and 30 of 32 SWE-smith rollouts reported per-test results.
- **Other settings:** from u25, the 190-task pool, LOO, loop gate, LR 1e-6, 250 steps, no teacher, fla kernels.
  - From update 2, a **64k window** (`--max-tokens 64000`). RL v8 cut 43–69 examples per update at 48k, mostly long multi-file runs. Dhruv asked for the reference behind 64k (14:47).
  - **Multi-file push** (Dhruv 11-18 14:41: "we need multi-file capability inside the model which should be through RLv9"): `screen-mf-u25` added 19 tasks (pool 209).
  - **Continuous KL tracking** (Dhruv 14:44: "model the KL-divergence continously"): `scripts_tmp/kl_track.py` → `rl-v9/kl_track.tsv` every 10 min, alerting above KL 0.05 or clip fraction 0.2.
  - "Let rl v9 go upto 25 updates ... keep every 5th one only" (16:13–16:16).
- **Nodes:**
  - ip-10-0-237-45 (coordinator and learner) + ip-10-0-233-1, taken 11-18 15:54. At ~17:29, root's vLLM took 233-1's GPUs inside our job and update 4 stalled (~35 min lost).
  - Dhruv 17:58: two nodes only, and drop the planned update-12 validation.
  - ip-10-0-137-212 also lost its GPUs to root's vLLM (~19:13). Workers now hold their GPUs between updates.
  - ip-10-0-232-187 with 7 free GPUs from 18:40, then a hand-over job before its time limit.
- **KL and training trace** (`rl-v9/kl_track.tsv`):

  | Update | k3 KL to u25 | k3 KL to base | Resolved/128 | Mean steps | Partly fixed | Truncated |
  |---|---|---|---|---|---|---|
  | 0 | 0.0002 | – | 54 | 87 | 26 | 47 |
  | 4 | 0.0022 | 0.016 | 53 | 94 | 37 | 39 |
  | 8 | 0.0176 | 0.040 | 70 | 102 | 30 | 46 |
  | 10 | 0.0331 | 0.039 | 81 | 109 | 24 | 45 |
  | 12 | **0.0584** | 0.068 | 58 | 90 | 54 | 39 |
  | 13 | 0.0902 | 0.068 | 36 | 124 | 51 | 66 |
  | 14 | 0.0836 | 0.049 | 32 | 99 | 40 | 56 |

  Clip fraction stayed at 1e-6 to 4e-3, so clipping never bound. Per-minibatch gradient norms were 0.16–0.96, and 2.34 at u14.
- **The KL alert was seen.** At 02:59 the assistant told Dhruv "KL tripped its alert" (update 12: 0.058). The alert was advisory with no automatic stop, update 13 was already training, and Dhruv was asleep ("I am going to sleep", 11-18 19:23). Dhruv stopped the run at 03:50, after update 14 had started.
- **Stopped after update 14** (Dhruv 2026-11-19 03:50: "Stop the RL update and first run the full validation set"). KL to u25 crossed 0.05 at u12 while the own solve rate fell 81 → 69 → 58.
- **Update 10 validation:**

  | 50 × 3 | RL v9 u10 | RL v7 u25 | RL v8 u5 | v9u10 − v7u25 | v9u10 − v8u5 |
  |---|---|---|---|---|---|
  | Python | 49/150 (7 at the limit) | 54/150 | 55/150 | −3.3 (−8.7 to +2.0) | −4.0 (−10.7 to +2.0) |
  | Non-Python | 59/148 (3) | 61/150 | 69/150 | −1.3 (−7.3 to +5.3) | **−6.7 (−13.3 to −0.7)** |

  The full-set validation of RL v9 u10 (`valfull-rl-v9-update_10`) never produced results: all 306 records crashed and it was dropped. Dhruv (04:24): "No run the Update 10 on the 50 Python and non-Python tasks".
- **Why RL v9 underperformed** (`research_notes/rl_v9_regression_2026-11-19.md`; research agent at Dhruv's request, 04:34: "why is that any drift from GRPO algorithm is hurting performance??"). Ranked causes:
  1. **4 full-size Adam steps on noisy quarter-batches.** Each minibatch is normalized by its own tokens, so RL v9 u10 = 44 Adam steps from u25 (11 updates × 4) against 6 for RL v8 u5 (the research note says "5", counting differently).
  2. **No effective anchor:** clipping never bound, and the KL penalty gradient was ~1% of the advantage signal at coef 0.01.
  3. **Drift to longer runs:** mean steps 87 → 125; truncations back to 66–69.
  4. **Partial-credit dilution** (~20% less push to full solves; 534 of 1,002 unresolved runs got partial reward, mean 0.39). No test-editing was found.
  5. Multi-file tasks (low). 6. The 64k window (low or neutral).
  - Recommendation: keep one full-batch Adam step at LR 1e-6, binary reward (or partial ≤0.25), and validate every 5 updates.
- **Reward vs validation metric** (added 2026-11-25): RL v9 was trained on partial credit but validated only on binary resolution, so validation could not see what its reward was optimizing. More partly fixed runs and fewer full solves: see §11.4, lessons 6–7.
- **Full vs partial fixes, with the task mix controlled** (added 2026-11-25; `evals/partial_credit_outcomes.py`; training rollouts only, no new runs).
  - **Why a control is needed:** each update samples a different 16 tasks, and RL v8 and RL v9 share only 1–5 of them at any update, so raw per-update counts mostly track which tasks were drawn. Each rollout on a task that update 25 was screened on (`screen-stage2-u25`, `-stage2b-`, `-mf-`; T 0.6, 4–5 runs per task; 32–104 of each update's 128 rollouts) is compared with update 25's own rate on that task.
  - **Definitions:** *full* = resolved; *partial* = unresolved, patch applied, at least one fail-to-pass test passing (what earns partial credit, before the pass-to-pass factor); the rest score zero.

  | Run, updates | Reward | Graded | Full | Partial | Partial / unresolved | Full − u25's rate, per 100 screened | Partial − u25's rate, per 100 screened |
  |---|---|---|---|---|---|---|---|
  | RL v8 u0–4 | binary | 628 | 368 (58.6%) | 143 (22.8%) | 55.0% | +2.5 | −0.5 |
  | RL v8 u5–10 | binary | 768 | 381 (49.6%) | 222 (28.9%) | 57.4% | −1.5 | +1.2 |
  | RL v9 u0–4 | partial, cap 0.5 | 640 | 326 (50.9%) | 140 (21.9%) | 44.6% | −9.2 | +0.6 |
  | RL v9 u5–9 | partial, cap 0.5 | 632 | 308 (48.7%) | 194 (30.7%) | 59.9% | +0.7 | +2.5 |
  | RL v9 u10–14 | partial, cap 0.5 | 640 | 276 (43.1%) | 200 (31.2%) | 54.9% | −8.5 | **+6.8** |
  | RL v10 u0–2 | binary, −1 invalid, T 0.6 | 384 | 201 (52.3%) | 110 (28.6%) | 60.1% | −6.6 | +4.4 |
  | RL v10 u3–8 | same, T 1.0 | 768 | 317 (41.3%) | 194 (25.3%) | 43.0% | −6.5 | +2.6 |
  | RL v10 u9–14 | same, T 1.0 | 692 | 252 (36.4%) | 254 (36.7%) | 57.7% | **−17.8** | **+11.2** |

  - **Noise:** RL v9 u0 and RL v10 u0 sampled the same 16 tasks from the same policy (update 25): 54 vs 59 full, 26 vs 30 partial. While the policy was still close to update 25 (the first rows of RL v8, RL v9 and RL v10), the full column ranged from −9.2 to +2.5 per 100 and the partial column from −0.5 to +4.4.
  - **Partial fixes rose under partial credit:** RL v9 went from +0.6 to +6.8 per 100 above update 25's rate on the same tasks, while binary RL v8 stayed within ±1.2 over 11 updates. That is about 7 more partly fixed runs per 100, just above the noise.
  - **Full solves did not fall beyond noise until the drift:** RL v9 was already −9.2 per 100 in updates 0–4, while still close to update 25, and was −8.5 in updates 10–14. Only updates 13 and 14 (−18.6 each, after KL passed 0.05) fall clearly below. Most of the raw 81 → 32 drop is task mix plus those two updates.
  - **Binary RL v10 shows a bigger version of the same shift** (+11.2 partial, −17.8 full per 100 in updates 9–14). Its expectation comes from T 0.6 screening while it sampled at T 1.0, so part of this is temperature. Either way, moving from full to partial fixes is not specific to partial credit.
  - RL v2 arm B's one update (base, T 1.0, 100 steps): 65 full, 1 partial, 62 zero (55 at the step limit), too early for the reward to act.

### 7.11 Why RL stopped improving after RL v7 update 25 (diagnosis, 2026-11-19)
Dhruv asked at 15:34: "where are we going wrong ... is it that the results for the validation are just noise". The analysis found:
1. **RL v7 mostly learned to stop looping.** Its own rollout solve rate barely moved (u0–4 72%, u10–14 77%, u20–25 76%), while step-limit runs fell 8% → 1% and mean steps 80 → 63–74. Base loops heavily on held-out tasks too (38 of 166 ProMax runs at the step limit vs 6 after RL), so removing loops produced the +19 / +21.
2. **After update 25, RL does not improve even its own training tasks.** Per task, the policy at update k minus update 25's screening solve rate:

   | Run | Updates | Change (pts) |
   |---|---|---|
   | RL v8 | 0–2 / 3–5 / 6–8 / 9–11 | +5.4 / −2.3 / −0.1 / −3.8 |
   | RL v9 | 0–2 / 3–5 / 6–8 / 9–11 / 12–14 | −11.3 / −3.5 / +1.7 / +2.2 / −17.5 |

   Updates 0–2 are essentially update 25 itself, so ±10 pts is this measure's noise; no trend shows above it.
3. **A tiny optimisation budget:** 26 single steps to update 25 (v7, updates 0–25), +6 to RL v8 update 5 (+11 to update 10), and 4 × 15 = 60 in RL v9 (which drifted; 44 by its update 10). Published 4B SWE-RL runs take ~250–1,000 steps: Arctic-SWE peaked at ~250 and FrogNano ran 5 × 200. At ~50 min per 128 rollouts, ~40–50 more steps were affordable in the last 50 h.
4. **How far each run moved** (k3 KL): base → u25 ≈ 0.018, and that distance is the whole test gain. RL v8's 11 steps (updates 0–10) moved roughly 5–10% of that distance. RL v9 moved as far by u8 and 5× by u13, but along the partial-credit reward: partly fixed runs 26 → 48–54, full solves 54–77 → 32–36. **RL v8 moved too little; RL v9 moved enough in the wrong direction.** RL v9's drift showed in training statistics at updates 4–5, about 8 updates before validation. Validation could not show the partial-credit side at all, because it scores only full solves (§11.4, lessons 6–7).
5. **Learning from saved trajectories is ruled out** by RFT v1 and SFT v3.
6. **Literature check** (`research_notes/small_qwen_swe_rl_survey_2026-11-19.md`; Dhruv 15:42 and 16:43: "Look at alleast 10-20 papers"): FrogNano, Arctic-SWE, Nebius and SWE-Master were read in full, 18 sources in all. Their algorithm resembles ours. The differences:
   - 10–40× more updates;
   - T 1.0 untruncated sampling, or log-probs recomputed to match the sampler (Nebius saw top-k/min-p mismatch degrade training after 5–10 iterations);
   - budget-cut runs handled (0.5× credit or a forced submit, not discarded);
   - difficulty filtering to mixed tasks;
   - asynchronous rollouts at 11.6 min/update (Arctic, 1 node of 8×B200) against our 45–60 min.
   - Expected RL gains on an already good small model: +2–6 on Verified.
   - Dhruv, 16:43: "Wait we used temp at 0.6?...why did we change from 1.0??" The answer was §7.7: at T 1.0 the evaluation loops never appeared in training.

### 7.12 The last 50 hours and RL v10 (2026-11-19 → 11-20)
- **Plan** (Dhruv 11-19 ~12:20 and 15:39: "Remeber you now have 50 hours for all experiments"):
  1. Full validation of RL v8 u5 and RL v7 u25.
  2. Screen ~400 fresh tasks with update 25 (later parked, in favour of RL time).
  3. RL v10.
  4. Full validation of RL v10's best checkpoints, then a final test run with sign-off.
- **How RL v10 departed from the written plan.** The plan (post_training_log.md) was: RL v10 = RL v7/v8 algorithm, **32 tasks × 8**, **partial cap 0.1**, a pool enlarged by ~400 freshly screened tasks, starting from the **better of u25 and v8u5 by full validation**, with automatic launch. What ran: **16 × 8, binary reward plus −1 for invalid submissions, the existing 190-task pool, from u25.**
  - **Partial credit dropped** (16:24 onwards). The RL v9 diagnosis showed even 0.5-capped partial credit steered the policy to half-fixes. The assistant asked Dhruv's OK to drop his 0.1 cap, and he approved RL v10 as proposed ("Yeah sure", 17:12).
  - **Pool screening parked and 32 × 8 dropped:** ip-10-0-247-180 was lost to root's vLLM at 12:43. One node remained, so screening ~400 tasks and doubling the batch would have cost most of the remaining time ("more RL time instead").
  - **Start from u25:** RL v8 u5's full validation failed at startup (next item), so "the better of the two by full validation" could not be decided. The assistant defaulted to the already-tested u25. The auto-launch script was stopped "pending a decision on its settings".
  - **v8u5's full validation was never rerun.** The one usable node went to u25's full validation (the yardstick) and then RL v10. Dhruv later chose v8u5 on the 50-task sets alone.
- **Node incident** (11-19 ~12:43): root's vLLM took ip-10-0-247-180 in the minute between stopping RL v8b and starting the full validation, so RL v8 u5's full validation (items 030/031) failed at startup. It was never rerun; `valfull-*-rl-v8-update_5` are empty.
- **Getting +5–6 points** (Dhruv 17:04: "how can we gain a +5-6 point gain here?"). The assistant's levers:
  - fix the temperature mismatch (0 to +2 alone);
  - penalize invalid submissions with −1, as in Arctic's gated reward (+1–3 on non-Python);
  - many more updates;
  - a 100-step training cap for speed.
  - Dhruv, 17:09: "4 will lead to the model submitting wrong patches instead of going out of context". 16–17% of update 25's validation solves take more than 100 steps, so the cap was dropped and training stays at 250 steps.
- **RL v10** (`configs/rl_v10.json`; "Yeah sure", 17:12; started on ip-10-0-232-187 alone, GPUs 1–7):
  - From RL v7 u25, RL v8's 190-task pool, the RL v7/v8 algorithm: one Adam step, 16 × 8, LR 1e-6, loop gate, 48k, 250 steps.
  - `logit_temperature` → `trainer.py --sample-temperature`: log-probs are softmax(logits / T_sample).
  - `invalid_reward: -1` (`rl_examples.py --invalid-reward -1`) for an unresolved run whose submission has no `@@` hunk. Dry run on RL v9 u13: 24 of 128 invalid; usable tasks 9 → 13.
  - Binary reward otherwise.
  - Update 0: 59/128, 1 invalid, 81 examples, gradient norm 0.15, learner 188 s.
- **Why T 1.0, given Lesson 1?** Dhruv asked at 16:43 "Wait we used temp at 0.6?...why did we change from 1.0??". The survey showed every strong 4B run (FrogNano, Arctic-SWE, Nebius) samples at T 1.0, and RL v10's logit-temperature fix made sampling and scoring consistent at any temperature. Dhruv chose 1.0 at 19:44. The assistant recorded the risk that RL v2–v5 at T 1.0 never saw the T 0.6 loops, and planned to watch validation step-limit counts. Changing temperature mid-run (0.6 for updates 0–2, 1.0 from update 3) confounds RL v10's result: the run can't separate the temperature change from the reward change.
- **Temperature 1.0 from update 3** (Dhruv 19:44: "a non-submitted diff will be -1, and then we'll see how it works...also increase the temp to 1.0"):
  - `sampling.temperature` 1.0 and `logit_temperature` 1.0; top-p 0.95 and top-k 20 unchanged. Validation and test stay at 0.6.
  - The risk noted at the time: RL v2–v5 trained at 1.0 and never saw the evaluation loops.
- **Context.** Dhruv, 11-19 19:39: "We tried multiple SFT runs, they failed. Next, tried multiple RL runs but in most of them, we didnt let the model update properly to get any good result. After update 25 of RLV7, we got a really good result and then after RLv8, a smaller bump was also observed here. Next, we tried trajectory based RL, that didnt seem to help as well....then what can we do next".
- **Training trace:**

  | Updates | Temperature | Solved of 128 | Mean steps | Invalid submissions |
  |---|---|---|---|---|
  | 0–2 | 0.6 | 59, 73, 69 | 84–89 | 1, 5, 0 |
  | 3–13 | 1.0 | 51, 53, 51, 53, 49, 60, 53, 49, 42, 46, 41 | 97–130 | 5–17 per update, not falling |

  Partly fixed runs rose from 24 to 62.
- **Root cancelled all three of our jobs at 05:17 on 11-20** during update 14. The learner state after update 13 was kept, along with kept policies 0, 5 and 10.
- **Update 10 validation** (T 0.6):
  - Python **47/150** (−4.7 vs u25, CI −10.0 to +0.7).
  - Non-Python **60/150** (−0.7 vs u25; −6.0 vs RL v8 u5, CI −12.7 to −0.7; 0.0 vs RL v8 u10).
  - The assistant recommended stopping RL v10. RL v10 was stopped and its coordinator item parked.

### 7.13 Full-validation yardsticks (2026-11-19)
| Checkpoint | Python full (102 × 3) | Non-Python full (175 × 3) |
|---|---|---|
| Base (`val-base-scrubbed`, `val-base-nonpy-v1`) | 87/306 = 28.4% | 194/525 = 37.0% |
| RL v7 u25 (`valfull-*-rl-v7-update_25`) | 74/306 = 24.2% (22 tasks never ran; **74/237 = 31.2%** on graded runs; +5.0 vs base on the 80 tasks with graded runs, 0.0 to +10.0; originally quoted as +4.9, +0.4 to +10.3 on "81" tasks) | **245/525 = 46.7%** (+9.7, +5.5 to +13.7) |
| RL v8 u5 | not completed (node incident) | not completed |
| RL v9 u10 | all crashed, dropped | – |

Base's full runs date from 2026-11-05/07, with the harness and images of that time.

---

## 8. Test-suite runs and checkpoint selection

All test runs are logged in `results/test_runs.md` and count toward the team-wide total. The harness and limits match run 1's EvalScope track:
- EvalScope 1.14.1, vLLM 0.30.0, 250 steps, 2 h per job, 30 min per command, 16 GB / 4 CPUs per container, sampling 0.6/0.95/20.
- `configs/test_v2_evalscope.json` = `baseline.json` with EvalScope only. Variants differ only in which GPUs serve (`_gpus1to7`) or the startup Docker-space minimum (`_lowdisk`); nothing the model sees changes.

### 8.1 Run #1: base (2026-11-02/03)
See §3.

### 8.2 Run #2: RL v7 update 25 (2026-11-16 → 11-18), `test-v2-rl-v7-update_25`
- **Selection:** update 25 was chosen on validation before this run. It was the best pooled checkpoint over u25, u33 and u38.
  - Dhruv, 11-16 11:31: "first we'll confirm whether this performance will sustain or not. Then we'll start the whole benchmark for SWE-Bench Verified and Multilingual to test whether the performance was a fluke or not".
  - 14:30: "consider Update 25 as the best checkpoint".
- **Execution:**
  - Started 11-16 ~15:10 on ip-10-0-233-1.
  - Overnight it stopped after 82 of 800 tasks when Docker hung. 431 Verified and all 300 Multilingual jobs were recorded as crashed, an infrastructure failure. Nobody noticed for ~19 h because the keeper died with the session.
  - Resumed 11-17 on ip-10-0-233-1. Lost again at 16:04 (Docker hung, job 95518 failed).
  - **Detailed failures from the queue logs** (`workqueue/logs/020-test-v2-*`):
    - 11-16 ~17:13: `docker info` timed out (60 s) on ip-10-0-233-1 and the scheduler crashed.
    - ~17:28: restart stopped on the early-stop rule (12 of the first 40 jobs crashed).
    - 11-17 ~15:03: an attempt on ip-10-0-130-183 was refused (67 GB of Docker space against the 80 GB minimum).
    - 11-17 ~16:03: another `docker info` timeout on 233-1.
  - Resumed on ip-10-0-229-50 at ~19:19 and stopped at 19:29 by the early-stop rule: 14 of the first 40 jobs crashed in ~10 s with Docker `ImageNotFound`. Cause: on Docker 29 with the containerd image store, the run's own removal of finished tasks' images raced EvalScope's `images.list()`.
  - Fix in `evals/run_evalscope_task.py` (`tolerate_vanishing_images`): the same listing, skipping an image that vanished in between. It changes nothing the agent sees or the grader does.
  - Requeued with `--retry-crashed` (a second stop at 24/40 had the same cause). Finished **2026-11-18 02:48**, all 800 graded, 0 crashed or missing.
  - The ip-10-0-229-50 log ends with a `KeyError: 'USER'` raised after the run finished. A post-run step read `$USER`, which is empty in the agent shell. Grading was unaffected.
- **Result:**

  | Suite | Base | RL v7 u25 | Gain (paired 95% CI) | Both / only u25 / only base | Empty patches (base → u25) |
  |---|---|---|---|---|---|
  | Verified | 164/500 = 32.8% | **259/500 = 51.8%** (CI 47.2–56.0) | **+19.0** (+14.4 to +23.4) | 137 / 122 / 27 | 124 → 8 |
  | Multilingual | 46/300 = 15.3% | **110/300 = 36.7%** (CI 31.3–42.3) | **+21.3** (+15.3 to +26.7)† | 33 / 76 / 13 (at 797/800) | 80 → 5 |

  †The scored-early table (797/800, 109/300) gave +21.0 (+15.3 to +26.7). The final count is 110/300 = +21.3.

### 8.3 Runs #3–#4: SWE-Bench ProMax (2026-11-18)
- **Why** (Dhruv 2026-11-18 02:56): "on the other node, run base and our best performing model on SWE bench Pro Max. I want to see whether the performance is general SWE performance or the model has learnt somr wierd behaviour". 08:03: "Use both nodes for ProMax now".
- **Benchmark** (arXiv:2608.09802; HF `swe-bench-promax/SWE-Bench-ProMax@014a411`; `data/build_promax.py`; `configs/test_promax_v1.json`):
  - 170 refactoring-style tasks from issues created 2025-01 to 2026-01: C 20, C++ 22, Go 23, Java 26, Python 29, Rust 22, TS 28.
  - The agent sees the problem statement only, not `hints_text`, which is written from the reference patch.
  - Sandboxes are the task images with future history removed. Grading uses the original image under the official `test_run.py` rules (`grade_promax`).
  - Images are 15–33 GB, so the scheduler was resized: 2 images ahead, 2 pull workers, 16–24 slots, 20 GB reserved per task.
  - 5 ProMax repos are SWE-bench test repos (ruff, caddy, django, hugo, gson; 16 tasks) and 6 appear in our training data (nacos, hbase, pandas, plantuml, cargo, anubis; 16 tasks).
- **Result** (finished 15:26; 168 graded and 2 crashed per model, counted as failures):

  | | Base (`promax-v1-base`) | RL v7 u25 (`promax-v1-rl-v7-update_25`) |
  |---|---|---|
  | Resolved / 170 | 25 (14.7%) | 28 (16.5%) |
  | Paired gain | | **+1.8** (−2.4 to +5.9); both 20, only u25 8, only base 5 |
  | Without the 16 training-repo tasks | 23/154 | 27/154 |
  | Runs at the 250-step limit | 38 | 6 |
  | Empty patches | 43 (summary: 41) | 7 (summary: 5) |
  | Turns without a tool call | 97 | 1 |
  | Median steps | 127 | 114 |
  | Wrong fixes (tests fail or patch didn't apply) | 102 | 135 |

  - By language (base / u25): C 7/8, C++ 6/8, Python 6/8, Java 0/1, Go 1/1, Rust 4/2, TS 1/0.
  - By files in the reference fix: 1–2 files 6/4 (27 tasks), 3–5 6/6 (43), 6–10 8/9 (45), 11+ 5/9 (55).
- **Reading:** RL's SWE-bench gains came largely from reliability (no loops, almost always submitting). That carries over to ProMax as behaviour but not as solved tasks, because ProMax needs capability the model lacks. Dhruv, 15:10: "We are able to get low hanging fruits for Multingual as well...but we still need better capability in the model". This motivated the multi-file screening and RL v9.
- **Gold/no-fix grader check** (`promax-gold/gold_v1.jsonl`). The 96 unchecked tasks failed at image level (`image_ok: false`), not in the grader. Errors were 23 × containerd "failed to copy: failed to send write" (disk full), ~50 × "failed to extract layer", and 3 git merge-base preparation errors. The check ran next to the base ProMax run on a shared, nearly full Docker disk with 15–33 GB images. The model runs pulled the same images one or two at a time with 20 GB reserved per task, and graded 168 of 170. Of the 74 checked, 70 tasks were OK; 2 C++ tasks pass with no fix and 2 reference fixes fail. The other 96 were never checked: the recheck was parked for RL v9 and never resumed. ProMax scores are therefore over all 170, with the grader validated on 74.

### 8.4 Run #5: RL v8 update 5, the final model (2026-11-20), `test-v3-rl-v8-update_5`
- **Selection:**
  - At 09:22 the assistant recommended stopping RL v10 and keeping **update 25** as the final model, since it was already tested and nothing had beaten it beyond noise.
  - **Dhruv, 09:25:** "Okay we'll keep RL v8 update 5 as the final model. now, all of our time should be spent on testing whether our model is performing really good or not. First RLv8 update 5 should be run on Both Multiligual and Verified."
  - Basis: 50-task validation, the only validation RL v8 u5 had (its full validation failed on the node incident). Python 55/150 vs u25 54/150; non-Python 69/150 vs 61/150; RL v10 u10 47 and 60.
  - The choice was made before RL v8 u5's test run.
  - **It broke the project's own selection rule.** The RL v10 plan (post_training_log.md, 11-19) said: "update 25 stays the final model unless a checkpoint beats it with a CI above zero". RL v8 u5's paired gains over u25 were +0.7 (−4.7 to +6.0) on Python and +5.3 (−0.7 to +11.3) on non-Python, so it did not meet the rule. Its full validation also never ran.
  - The assistant recommended u25 at 09:22. **Dhruv overrode this at 09:25.** The rule was written by the assistant in the RL v10 plan; Dhruv approved RL v10 but never discussed the rule itself. His choice was still made on validation and before v8u5's test run, so it is not test-set selection. It is a judgment call on a non-significant validation lead (non-Python +5.3, z ≈ +2.1).
  - Timestamps: Dhruv's message is at 09:25; `test_runs.md` says "~09:30".
- **Execution:**
  - Started 09:49 on ip-10-0-232-187 (GPUs 1–7; `test_v2_evalscope_gpus1to7.json`). The Docker Hub limit paced it to about 150–200 tasks/hour.
  - At ~13:05 it stopped itself on the 30-minute no-request rule after 453 Verified jobs: other users' root processes held the node's CPU above the scheduler's 70% throttle, so it ran no jobs.
  - Resumed 13:16 with `--retry-crashed` and `test_v2_evalscope_gpus1to7_lowdisk.json` (startup Docker minimum 80 → 40 GB). Only unfinished jobs were rerun.
  - **Further restarts, not in `test_runs.md`:**
    - Two start attempts at 13:16 were refused by the 80 GB startup Docker check (50 GB free), which led to the `_lowdisk` config.
    - At ~15:22 the scheduler crashed again when `docker info` timed out after 60 s (`090-test-v3-…failed1795188127.log`). It restarted immediately (manifest `started` 15:22:09Z), again with `--retry-crashed`.
    - No graded result was rerun at any point.
  - Finished ~16:40, all 800 graded, 0 crashed or missing.
  - Provisional readings along the way: at 292 Verified tasks, +5.5 over u25 (+0.7 to +10.6); at 453, +3.8 (−0.4 to +7.7). These shrank to the final +2.8.
- **Result:**

  | Suite | Base | RL v7 u25 | **RL v8 u5** | Gain over base (paired 95% CI) | Gain over u25 (paired 95% CI) |
  |---|---|---|---|---|---|
  | Verified | 164/500 = 32.8% | 259/500 = 51.8% | **273/500 = 54.6%** (CI 50.2–58.6) | **+21.8** (+17.4 to +26.2); both 145 / only v8u5 128 / only base 19 | +2.8 (−1.0 to +6.6); 219 / 54 / 40 |
  | Multilingual | 46/300 = 15.3% | 110/300 = 36.7% | **113/300 = 37.7%** (CI 32.3–43.3) | **+22.3** (+17.0 to +27.7); 38 / 75 / 8 | +1.0 (−3.7 to +5.7); 87 / 26 / 23 |

  Empty patches: Verified 124 (base) → 8 (u25) → 3 (v8u5); Multilingual 80 → 5 → 5. Median steps for v8u5: 81 / 99.

### 8.5 Test-run count and process notes
- The team-wide total is **5 logged test-suite runs**: #1 base on Verified + Multilingual in two harnesses; #2 u25; #3–#4 ProMax; #5 v8u5.
- The held-out `heldout_ml_v1` runs (§9) are evaluation-only like the test suites but are **not numbered in `results/test_runs.md`**; they are logged in `results/post_training_log.md`.
- The test subsets (§4.1) were never used.
- Two checkpoints were tested on the test suites (u25 and v8u5). The final choice was made on validation before v8u5's test run. Because update 25 had already been tested, reporting v8u5 as "the final model" still involves a mild sequential use of the test suites: the decision to keep training after u25 was taken knowing u25's test score. The v8u5-over-u25 difference (+2.8 / +1.0) is within noise anyway, and the gain over base is what is reported.

### 8.6 Test results by language and difficulty (reporting only)
These were computed from the three runs' `per_task.csv` files for this report. They are aggregates, and were never used for training or selection. The update 25 Multilingual language table was first shown to Dhruv on 11-18 08:31 with the same numbers.

| Group | Tasks | Base (run 1) | RL v7 u25 (run 2) | RL v8 u5 (run 5) |
|---|---|---|---|---|
| Python (Verified) | 500 | 164 | 259 | 273 |
| Ruby | 44 | 5 | 15 | 18 |
| PHP | 43 | 6 | 18 | 20 |
| Java | 43 | 6 | 18 | 17 |
| Rust | 43 | 13 | 20 | 22 |
| JS + TS | 43 | 7 | 14 | 13 |
| C + C++ | 42 | 5 | 14 | 14 |
| Go | 42 | 4 | 11 | 9 |

By the difficulty buckets of §3.4 (base solve time in run 1):

| Suite / bucket | Tasks | Base | u25 | v8u5 |
|---|---|---|---|---|
| Verified easy | 84 | 84 | 69 | 78 |
| Verified medium | 80 | 80 | 68 | 67 |
| Verified hard (base unsolved) | 336 | 0 | 122 | 128 |
| Multilingual easy | 24 | 24 | 17 | 21 |
| Multilingual medium | 22 | 22 | 17 | 17 |
| Multilingual hard | 254 | 0 | 76 | 75 |

**Reading:**
- Most of the gain comes from tasks base never solved: 128 of 500 on Verified and 75 of 254 on Multilingual.
- The trained models lose some base-solved tasks: 19 on Verified and 8 on Multilingual for v8u5. The buckets come from a single base run, so part of this is sampling noise.
- Languages with essentially no training tasks gained as much as trained ones: Ruby had one task in the RL v7 pool (`ruby__bigdecimal-243`), C++ one (`mavlink__mavsdk-2595`), and PHP and C none. That supports the view that the gain is mostly behavioural.

**Did test results steer training?** After the u25 language table was shown (11-18 08:31), the next designs were RL v9's multi-file push and partial credit. Those rested on:
- validation failure modes (§7.8.4: multi-file and partial fixes);
- stage-2 screening (TS/JS/Rust mostly at 0/5);
- the ProMax result (multi-file refactors).

RL v8's pool had been built on 11-17, before that table. Dhruv's 11-18 08:00 remark that "Java ... is a low-hanging fruit" referred to the stage-2 screening and validation languages, not to test results **(as far as the transcript shows)**. No pool, reward or checkpoint decision used test per-task data.

---

## 9. Held-out generalization check (`heldout_ml_v1`, 2026-11-20/21)

### 9.1 Why
Dhruv, 2026-11-20:
- 09:25: "look at some different datasets just to check whether the performance is something that really sustains".
- 10:07: "Not a new harness, but a new dataset, because I have a feeling that we have over-fitted on our current setup, and would like to try it out on something new. Lets try another harness, and another whole new dataset for all coding languages."

The risk being tested: RL tuned the model to the EvalScope bash loop and to repos near our training and validation distribution.

### 9.2 Dataset construction (`data/build_heldout_multilang.py`, `configs/tasks/heldout_ml_v1.txt`, `<DATA_ROOT>/test/heldout_ml_v1`)
- **Options considered** (assistant, 10:08):
  1. OpenHands on Verified + Multilingual: tests the harness only.
  2. Multi-SWE-bench mini (ByteDance, ~400 tasks; Java, TS, JS, Go, Rust, C, C++).
  3. SWE-PolyBench PB500 (Python, Java, JS, TS).
  4. Others.
  - Dhruv: "This doesnt contain Python??" (10:09), then "What if we combine these 2 to get an even-spread of languages??" (10:10).
- **Sources, pinned:**
  - `ByteDance-Seed/Multi-SWE-bench_mini` @ `d0fab3cc`;
  - `ByteDance-Seed/Multi-SWE-bench` @ `56ff018c`, for extra held-out repos;
  - `ScaleAI/SWE-bench_Pro` @ `2d52cb3d`, public test split.
- **Python came from SWE-bench Pro, not SWE-PolyBench.** Multi-SWE-bench's own Python tasks are SWE-bench Verified tasks, so none were usable. **Confirmed by the orchestrating session:** on 2026-11-20 ~10:15 UTC SWE-bench Pro replaced SWE-PolyBench for the Python share and half the Go and JS share. PolyBench had no prebuilt Docker images (a Docker Hub search found none) and no adapter in the pinned OpenHands. SWE-bench Pro had both, plus published images and zero repo overlap with our test and training repos. The assistant presented the change, and Dhruv approved the combined plan (10:17: "Yeah sure, after this works(we get v8 results), we'll check compare this newly made dataset on OpenHands on Qwen base and our model").
- **Exclusion:**
  - Removed: every SWE-bench test repo (`exclusions.json`), every repo in any training set used (`image_rl_v2`, `r2e_rl_v1`, `rebench_rl_v1`, `swe_smith_rl_v1`), and all SWE-Gym repos.
  - Dropped as test repos: fmt, nlohmann/json, ripgrep, tokio, nushell, bat, axios, vuejs.
  - Dropped as training repos: clap, svelte, dayjs, dubbo, zstd, simdjson, go-zero, vscode.
  - The overlap rule is asserted again on the output.
- **Plan:** about 40 tasks per language, seed 769. **C++ has only 13** held-out tasks (Catch2 12, cpp-httplib 1); the other C++ repos are test repos (fmt, nlohmann/json) or training (simdjson).

  | Language | Multi-SWE-bench | SWE-bench Pro | Total |
  |---|---|---|---|
  | Python | – | 40 | 40 |
  | Go | 20 | 20 | 40 |
  | JavaScript | 20 | 20 | 40 |
  | TypeScript | 40 | – | 40 |
  | Java | 40 | – | 40 |
  | C | 40 (ponyc) | – | 40 |
  | C++ | 13 | – | 13 |
  | Rust | 40 (tracing, fd, bytes, serde, ...) | – | 40 |
  | **Total** | **213** | **80** | **293** |

- **Frozen before any model ran, but not committed.** `configs/tasks/heldout_ml_v1.txt` was written 2026-11-20 10:20 UTC, before the OpenHands smoke test, which never reached the model. It, both held-out builders, `evals/paired_bootstrap.py` and the 50-task validation lists are **untracked in git**; the last commit is `8d5f910`, 2026-11-09. The earlier wording "committed" was wrong.

### 9.3 The OpenHands attempt (abandoned)
- **Harness:** stock OpenHands at the run-1 pins, through its own `multiswebench` and `swebenchpro` adapters, driven by `evals/openhands_heldout.py` / `scripts/heldout_openhands.sh`.
- **Serving:** both models on ip-10-0-232-187 (`scripts/serve_two_models.sh`: base on 4 GPUs, RL v8 u5 on 3, same vLLM and sampling).
- **Sandboxes:** on ip-10-0-150-127, whose GPUs were held by root's vLLM, so only its CPUs and Docker were used.
- Dhruv: run it after test run #5 ("complet test run, but start benhmark aftrwards", 10:25).
- **Adapter and environment bugs found and fixed in a smoke test.** None changes what the model sees.
  1. Multi-SWE-bench tasks must use the per-task `:pr-<number>` image: the adapter's repo-level `:base` image is never checked out to the task's base commit. Checked afterwards: patch sizes were normal (cli__cli-4676 patch 1,286 characters).
  2. `SDK_SHA` shortened so SWE-bench Pro image tags stay under Docker's 128-character limit (~116).
  3. Multi-SWE-bench condenser settings passed explicitly as the SDK's documented defaults (240 / 2); its command otherwise passed them empty.
  4. Dataset files renamed so OpenHands' error-log path does not break.
  5. **One OpenHands process per task** (~36 in parallel), as run 1 did. Several tasks building sandbox images inside one process collided and all failed.
  - Concurrency was raised from 16 to 36 (an estimated 7–9 h instead of 15).
- **Run:** clean start 17:14. By 19:38 about 60 of ~120 task runs had failed before the agent started:
  - the 500 GB Docker disk filled (other users held ~250 GB);
  - some OpenHands images fail an `apt` step, for both models alike.
  - Graded so far: Go base 0/9 vs v8u5 0/10; Java base 2/8 vs v8u5 1/13. Too few to mean anything.
- **Dhruv, 20:04:** "I'd go with B as an option". The OpenHands run was stopped. The 41 leftover OpenHands sandbox images were deleted with Dhruv's OK (20:33 "Yeah go ahead"), taking free space from 28 to 89 GB.

### 9.4 Option B: the same 293 tasks in EvalScope
- **New data, same harness as the test runs.** The question changes from "new harness and new data" to "new data and new repos in our harness".
- **Code:**
  - `data/build_heldout_evalscope.py` writes `swe_image` rows (problem statement only).
  - `evals/grade_image_task.py` gains:
    - **`grade_msb`:** Multi-SWE-bench's own harness (`multi_swe_bench.harness.run_evaluation`) on one patch, with OpenHands' adapter settings (its `patch --batch --fuzz=5` apply command) and the published per-task image.
    - **`grade_swebench_pro`:** as SWE-bench Pro's `swe_bench_pro_eval.py`: Dockerfile ENVs, `before_repo_set_cmd`, `run_script.sh`, `parser.py`; resolved = all FAIL_TO_PASS and PASS_TO_PASS PASSED. The pinned dataset's command applies `/tests/test_patch.patch`, which the images lack, so the task's test patch is put there.
- **Grader validation is thin.** Of the three graders, `grade_msb` and `grade_swebench_pro` were new code, each checked on one task. SWE-bench Pro scored 0/80 for both models. A floor and a grader fault would look the same, and **all 40 Python tasks come from Pro**, so the held-out Python result (0 vs 0) carries no information. The Multi-SWE-bench result (+9.4) is supported by real, non-zero solves in 7 languages.
- **Gold/no-fix check** (`heldout-evalscope-check/`): Multi-SWE-bench `cli__cli-5671` and SWE-bench Pro `ansible-106909` both resolve with the reference fix and not without it. That is one task per grader, not a full check.
- **Config:** `configs/heldout_ml_v1_evalscope.json`, with `test_promax_v1.json`'s agent settings: bash only, 250 steps, 0.6/0.95/20, 2 h per task. The `_fast`, `_fast150`, `_fast232`, `_fast232b` and `_fast232c` variants change only scheduler and disk thresholds. Models served on ip-10-0-232-187 (`--model-url`); sandboxes on ip-10-0-150-127, later also on 232-187.
- **Incidents (2026-11-20 20:15 → 11-21 12:35):**
  - **~20:15:** moving a running queue item's file crashed the node worker on ip-10-0-150-127 and ended job 106939. Retaken as job 114156 (`node_worker.sbatch` now takes `MIN_DOCKER_GB`).
  - **Disk throughout:** images up to ~10 GB (Material-UI, teleport, flipt); build cache from sandbox preparation (about 140 GB of the base run's own cache pruned on 232-187 at 05:23); Multi-SWE-bench's ponyc grading containers (each compiles ponyc for 30–60 min and takes 2.5–7 GB).
  - **The deadline:** 2026-11-21 ~14:20 UTC, 50 hours after Dhruv's 11-19 ~12:20 "50 hours for all experiments". It drove the trade-offs below.
  - **11-21 02:57:** throughput was ~9 tasks/hour, so the run was cut to a balanced 153-task subset (20 per language + 13 C++), with base started in parallel on 232-187. **Dhruv, 03:00: "No go back to 293 images"**, so both went back to all 293 with graded results kept. Dhruv, 02:57: "check continusly in 5 mins for progress, i want this done as soon as possible".
  - **Duplicate scheduler:** the stale 153-task scheduler survived in base's run folder, and the two overwrote each other's status. Base looked frozen at 64 until it was stopped (04:18).
  - **ponyc preparation failure:** old git on Ubuntu 16.04 left a dangling `refs/remotes/origin/HEAD` after the remote was removed, so `git gc` failed. Fixed in `evals/scrub_git.sh` (04:39), with the failed ponyc tasks rerun for both models.
  - **Orphaned ponyc graders:** restarts orphaned ~43 grading containers on ip-10-0-150-127 (~90 GB) and more on 232-187. The grader starts them without our `cs769.runner` label, so the safety check blocked their removal without Dhruv's explicit OK. The RL run's remaining ~139 tasks were moved to 232-187 at 06:00 instead.
  - **Deletions, as confirmed by the orchestrating session:**
    - 2026-11-20 20:35: 41 leftover OpenHands sandbox images on ip-10-0-150-127 (Dhruv: "Yeah go ahead...").
    - 2026-11-21 02:57, after Dhruv's "No, delete Docker imahes...who is taking up the space here?": a further ~43 leftover **OpenHands agent-server containers** and their images on ip-10-0-150-127. These are **not** the ponyc grading containers, although the counts are similar.
    - Build cache created by our held-out runs, and images of fully graded tasks, were removed as the runs went.
    - The ~170–200 GB of our own old RL rollout images on ip-10-0-232-187 were **never deleted**: the tool's safety classifier blocked the attempt.
    - Orphaned Multi-SWE-bench ponyc grading containers on both nodes were removed only at the end (~12:40 UTC), after Dhruv's "Remove them, and the project is completed". Exited ponyc containers had already been cleaned by a cleaner loop.
    - The examiner's point is right: Dhruv's 02:57 message was an approval. The earlier draft wrongly said approval was "not given".
  - At 12:32 Dhruv said "Remove them, and the project is completed". All ponyc grading containers on both nodes were removed, every held-out process stopped, and both model servers shut down. Every stop along the way was resumed with `--retry-crashed`; no graded result was rerun.
- **Timeline of results:**

  | When | RL v8 u5 graded | Base graded | Paired result |
  |---|---|---|---|
  | 05:24 | 144 | 79 | 14 vs 7 (+8.9, +2.5 to +16.5) |
  | 09:50 | 284 | 279 | 274 paired: 38 vs 19, +6.9 (+3.3 to +10.9) |
  | 11:28 | 288 | 293 | 38 vs 19 over 293 (+6.5, +3.1 to +10.2) |
  | ~12:30 | 292 | 293 | final as logged, below |

### 9.5 Final held-out result (logged 2026-11-21 ~12:30)
Base: 293/293 graded. RL v8 u5: 292/293 graded at logging time (ponylang__ponyc-3293 still grading after repeated orphaned gradings, counted as a failure).

| | RL v8 update 5 | Base | Paired gain (95% CI) |
|---|---|---|---|
| **All 293** | **39 (13.3%)** | **19 (6.5%)** | **+6.8 pts (+3.1 to +10.6)**; only v8u5 26, only base 6, both 13 |
| Multi-SWE-bench (213) | 39 (18.3%) | 19 (8.9%) | **+9.4** (+4.2 to +14.6) |
| SWE-bench Pro (80) | 0 | 0 | 0 (floor: too hard for a 4B model) |

| Language | Tasks | RL v8 u5 | Base |
|---|---|---|---|
| Rust | 40 | **11** | 1 |
| Java | 40 | 10 | 9 |
| TypeScript | 40 | 7 | 5 |
| C | 40 | 4 | 1 |
| JavaScript | 40 | 4 | 1 |
| Go | 40 | 2 | 1 |
| C++ | 13 | 1 | 1 |
| Python (SWE-bench Pro) | 40 | 0 | 0 |

Behaviour: base 143 empty patches, median 65 steps and 141 turns with no tool call; RL v8 u5 32 empty patches and a median of 81 steps.

**State of the run directory now (checked for this report):**
- The raw per-task records (`tasks/swe_image/*/evalscope/result.json`) show **all 293 graded with 39 resolved** for RL v8 u5. ponyc-4288 is resolved, and ponyc-3293, the last ungraded task, finished grading (unresolved) after the log line. The orchestrating session confirms 39/293 as the final count. Base shows 293 graded with 19 resolved.
- `heldout-ml-v1-evalscope-rl-v8-u5/summary.md` and `per_task.csv` (regenerated 2026-11-21 14:09) show **38/293 with 9 "crashed"** (four protonmail/NodeBB/element-web Pro tasks and five ponyc tasks). Those 9 have graded `result.json` files, including one resolved (`ponylang__ponyc-4288`), so the summarizer appears to have used crash records kept in `crashed/` from earlier attempts. **The logged 39/293 matches the raw results; the regenerated summary.md is inconsistent and should not be quoted.** Either way the conclusion holds: +6.5 to +6.8 with a CI above zero.

**Reading:**
- The gain over base holds on new repos and languages in the same harness, roughly doubling base's solve rate.
- It is smaller in absolute terms than on SWE-bench (+22) because these tasks are harder (base 6.5% here vs 32.8% on Verified).
- It comes entirely from Multi-SWE-bench; SWE-bench Pro is at the floor for both models.
- The largest gain is in Rust (11 vs 1).
- What this check does not cover: **harness** overfitting. The OpenHands version was abandoned, so it was tested on new data only.

---

## 10. Final results

**Headline: each model at its best sampling setting** (§12.3). Base works best at T 1.0 and the final model at T 0.6, on validation and on the test suites. This is the gain to report.

| Benchmark | Base, T 1.0 (run #6) | **RL v8 u5 (final), T 0.6 (run #5)** | **Final − base T 1.0 (paired 95% CI)** | RL v7 u25 − base T 1.0 | Final at T 1.0 (run #7) | Run IDs (base T 1.0 / final T 0.6 / final T 1.0) |
|---|---|---|---|---|---|---|
| SWE-bench Verified (500) | 50.2% | **54.6%** | **+4.4** (+0.6 to +8.4) | +1.6 (−2.4 to +5.6) | 48.4% | `test-v4-base-t10` / `test-v3-rl-v8-update_5` / `test-v5-rl-v8-update_5-t10` |
| SWE-bench Multilingual (300) | 34.3% | **37.7%** | **+3.3** (−2.0 to +8.7) | +2.3 (−3.0 to +7.7) | 29.0% | same |

Runs #6 and #7 differ from runs #1, #2 and #5 only in temperature (1.0) and scheduler pacing, with the same image digests. The held-out and ProMax comparisons were never run with base at T 1.0 (the held-out T 1.0 run was stopped at 22 of 293 tasks, §12.6), so they carry the T 0.6 caveat.

**Against base at T 0.6** (the model card's coding setting, and the comparison fixed before the post-course checks):

| Benchmark | Base Qwen3.5-4B | RL v7 u25 | **RL v8 u5 (final)** | Final − base (paired 95% CI) | Final − u25 | Run IDs (base / u25 / final) |
|---|---|---|---|---|---|---|
| SWE-bench Verified (500) | 32.8% | 51.8% | **54.6%** | **+21.8** (+17.4 to +26.2) | +2.8 (−1.0 to +6.6) | `baseline-v1` / `test-v2-rl-v7-update_25` / `test-v3-rl-v8-update_5` |
| SWE-bench Multilingual (300) | 15.3% | 36.7% | **37.7%** | **+22.3** (+17.0 to +27.7) | +1.0 (−3.7 to +5.7) | same |
| heldout_ml_v1 (293) | 6.5% | – | **13.3%** | **+6.8** (+3.1 to +10.6) | – | `heldout-ml-v1-evalscope-base` / – / `heldout-ml-v1-evalscope-rl-v8-u5` |
| SWE-Bench ProMax (170) | 14.7% | 16.5% (+1.8, −2.4 to +5.9) | – | – | – | `promax-v1-base` / `promax-v1-rl-v7-update_25` / – |
| Python validation 50 × 3 | 26.3% (pooled) | 36.0% | 36.7% | +10.4 vs pooled base (computed, unpaired) | +0.7 (−4.7 to +6.0) | `val50-base-rerun-20261113` + rescored `val-base-scrubbed` / `val50-rl-v7-update_25` / `val50-rl-v8-update_5` |
| Non-Python validation 50 × 3 | 33.7% (pooled) | 40.7% | 46.0% | +12.3 vs pooled base (computed, unpaired) | +5.3 (−0.7 to +11.3) | `val50-nonpy-*` equivalents |

**Fixed limits for every reported number:** EvalScope 1.14.1 `swe_bench_toolcall`, one `bash` tool, 250 steps, 2 h per task, 30 min per command, 16 GB / 4 CPUs per container, T 0.6 / top-p 0.95 / top-k 20 (T 1.0 in runs #6 and #7), max 32,768 new tokens per turn, vLLM 0.30.0, Qwen3.5-4B @ `851bf6e`.

**Uncertainty:** single runs per model per suite, so the CIs are paired bootstrap over instances. No seed replicates were run on the test suites (the 3+3-run plan of §4.3 was never carried out).

**Checkpoint artefacts:** `/home/cs769_dhruv/runs/rl-v8/kept/update_5` (final), `rl-v7/kept/update_25`. **Final checkpoint hash** (computed 2026-11-21 for this report): SHA-256 of the 37 `model-*.safetensors` shards of `rl-v8/kept/update_5`, concatenated in name order = `34cf6515d12c446d7bae643d47d4ed3557235389ac3b5709b6c955fc588f8584`. No hash was recorded at the time. Nothing was uploaded to Hugging Face; finished older runs are in S3 (§1.7).

---

## 11. Conclusions, limitations and lessons

### 11.1 Conclusions
1. **A small gain over base at its best setting, in a fixed minimal harness:** +4.4 on Verified (+0.6 to +8.4, just above zero) and +3.3 on Multilingual (−2.0 to +8.7, inside noise), final model at T 0.6 against base at T 1.0 (§12.3, test run #6).
   - Against base at T 0.6, the comparison planned in advance, the gain is +21.8 and +22.3, and +6.8 (+3.1 to +10.6) on 293 held-out tasks from new repos and languages. About 80% of that is a sampling effect: base stops looping at T 1.0 and recovers +17.4 / +19.0 on its own.
   - The final model does not gain from T 1.0 (test run #7: 48.4% / 29.0%), so the two models have different best settings.
   - The held-out gain was never measured against base at T 1.0 (§12.6).
2. **Most of the gain is behavioural reliability.**
   - Base Qwen3.5-4B, at evaluation sampling, loops to the 250-step limit, writes runaway thinking turns without tool calls, and often never submits.
   - Empty patches fell from 124 to 3 on Verified and from 80 to 5 on Multilingual; no-tool-call turns on ProMax from 97 to 1; runaway turns on validation from 30–40% of runs to ~0.
   - RL v7 learned this in 26 single-step updates (0–25), once training rollouts were sampled like evaluation, step-limit runs counted as failures, and loops were penalized (with a teacher term also on; no ablation).
   - Base at T 1.0 gets most of the same reliability from sampling alone (empty patches 124 → 26 on Verified, 80 → 30 on Multilingual). RL goes further (3 and 5) and works at T 0.6, where base fails.
3. **Capability gains beyond that were not achieved.**
   - ProMax (refactoring, multi-file) and SWE-bench Pro stayed at or near the floor.
   - Update 25's remaining failures are wrong or incomplete fixes, mostly on multi-file tasks.
   - Every attempt after update 25 (RL v8–v10, SFT v2/v3) was within noise or worse on validation. RL v8 u5's +2.8 / +1.0 over u25 on the test suites is not significant.
4. **Diagnosis of the plateau (hypotheses, not proven):** too few optimizer steps (32 to the final model, 60 in RL v9, against 250–1,000 in published 4B runs). Counter-evidence: RL v7 updates 26–38 got *worse* with more steps, though that coincided with the hard-task pool change. Also: synchronous 45–60-minute updates, no capability-targeted signal (binary reward on tasks the policy solves sometimes), and changes that moved the policy in the wrong direction (partial credit plus multi-step updates in RL v9). Validation, which scored only full solves, could not see what RL v9's partial-credit reward was optimizing (§11.4, lessons 6–7).

### 11.2 Limitations
- **Single test runs per model,** with bootstrap CIs over instances rather than across seeds.
- **Official-grader equivalence:** not checked before the deadline. Checked afterwards in §12.2.
- **The test-suite images were not scrubbed of future git history** (§1.5), unlike every training, validation, ProMax and held-out sandbox. **Whether any model read future history on the test suites was not measured before the deadline; §12.4 measures it afterwards and finds it does not explain the gain.** Measuring it would mean reading test-suite trajectories, and the project's held-out rule forbids that: test suites are used only to score a pre-chosen checkpoint, and test trajectories are not read. This was a deliberate choice, not an oversight. Base and trained models ran on identical images (same digests, §3.2), so both were equally exposed. The direction of any bias on the gain is unknown.
- **The Python validation set was never gold/empty-checked** (§4.1). Only its grader code was checked, on RL v1 training tasks.
- **The held-out set and much of the evaluation code are uncommitted** (§9.2): the task list, builders, `paired_bootstrap.py`, the 50-task lists and most configs after 11-09.
- **Two test-suite checkpoints were evaluated** (u25, then v8u5). The final choice was made on validation before v8u5's test, but after u25's test was known (§8.5).
- **Validation measured only binary resolution,** including for runs trained on partial credit (RL v2 arm B, RL v9). Whether partial credit did what it was designed to do was visible only in training rollouts, not on held-out validation tasks (§11.4, lessons 6–7).
- **Validation is noisy:** ±5 pts at 50 × 3, with only 17–21% mixed-outcome tasks.
  - The full sets have defects: the chrono image bug, and 22 Python tasks that never ran in u25's full validation.
  - RL v8 u5 never got a full-set validation.
- **Python validation comes from SWE-Gym repos** and non-Python validation partly from SWE-smith synthetic bugs, so neither matches the test suites' difficulty. The RL pools held almost no tasks base could not solve, while the test suites are 67–85% such tasks.
- **Harness generality was not tested:** the OpenHands held-out run was abandoned, and only new data in the same harness was evaluated.
- **The ProMax grader was checked on 74 of 170 tasks.** The held-out graders were checked on one task each.
- **Sandboxes had internet access** (api.github.com reached in a few runs per directory). This contamination path was never closed, although future git history was scrubbed.
- **The sampler/trainer mismatch** (T 0.6 sampling, T 1 scoring) affected RL v6–v9, including the run that produced the final model. Top-p and top-k truncation were never reproduced in the trainer.
- **Slow kernels:** RL v7 and most of RL v8 trained on the slow linear-attention fallback (numerically equivalent, slower).
- **The OPD teacher's contribution is unmeasured:** RL v7b, the planned ablation, never ran, and in RL v8 the teacher timed out every update.
- **Reproducibility gaps:**
  - Many run-time scripts live in `/home/cs769_dhruv/runs/scripts_tmp/` (keeper, val cycles, KL tracker, reshape scripts), not in the repo.
  - The repo's working tree on branch `baseline` has substantial uncommitted changes and untracked configs/builders. The last commit is `8d5f910` (2026-11-09).
  - Run manifests exist per node (`nodes/*/manifest.json`, git SHA and dirty flag) but runs after 11-09 come from a dirty tree.
- **Deadline-driven omissions:** no seed replicates, no WiSE-FT or checkpoint averaging (planned as RL v7's fallback, never needed or tried), no 400-task fresh screening, no RL v8b partial-credit updates, no Hugging Face release.

### 11.3 Process and infrastructure notes
- **Unattended failures cost the most time:** ~30 h (RL v2), ~11 h twice (outage; root disk), ~19 h (test run #2), ~9 h (node B), ~39 h of unscored SFT checkpoints.
  - Common causes: background helpers (keeper, watchers) died with the Claude session, check-ins paused without user messages, and the queue requeued only items whose job vanished.
  - Fixes accumulated: queue retries, the keeper with hold items and successor jobs, detached restarts, `when_gpus_free.sh`, GPU placeholders, `--retry-crashed`.
- **Shared-cluster behaviour shaped the design:** whole-node allocation, GPUs taken by root's vLLM inside our jobs, root cancelling jobs, shared Docker disks full of other users' images, and Docker Hub pull limits.
- **Two concurrent Claude sessions** restarted RL v2 at the same time on 2026-11-09 12:15–12:24. They coordinated by message, and one handed the run to the other. Both patches (per-replica compile cache, process-group kill, GPU-free waits, queue `retries`, keep-policy scan) were kept; update 11 was redone deliberately from update 10's /home state.
- **Mistakes the assistant acknowledged:**
  - exceeding the node limit (11-05);
  - declaring the /fsx checkpoint problem fixed after zero-filled writes;
  - not pinging when the first RL v2 score landed;
  - training SFT v2 from base instead of update 25;
  - `pkill`/`pgrep` patterns that killed their own shell;
  - moving a running queue item's file, which lost a node for minutes;
  - a duplicate scheduler in the held-out run;
  - reading the 11-18 RL v7 solve-rate drop as a "collapse" (it was the task mix).

### 11.4 Lessons
1. **Train under the evaluation distribution of behaviour.** If evaluation samples at T 0.6, training rollouts must reveal the failures that occur at T 0.6, either by sampling the same way and scoring consistently, or another way. RL at T 1.0 (v2–v5) never saw the loops that dominated evaluation.
2. **Never make a failure free.** Masking step-limit runs (v4) taught looping. A 100-step training budget against 250 at evaluation (v2) taught early wrong submission. The training budget should equal the evaluation budget.
3. **Penalize the specific failure.** A training-only loop gate (cut + negative weight on loop tokens) removed exact loops. Runaway thinking turns were a second loop form the gate could not see, and they returned when hard tasks pushed contexts past the 48k training window.
4. **SFT on short, resolved-only teacher traces repeatedly made this 4B model loop.** Four teacher-SFT variants (from base and from the RL checkpoint; LR 1e-5 to 5e-5; 2.7k–11.9k teacher traces, plus SFT v3's 4,287 examples including 452 replay copies) all brought back verbatim looping. That loop onset falls at about 1.3× the teacher's median length is a **hypothesis** from the diagnosis note. RFT v1 on base's own successes also lost to base (34 vs 42 of 150), but **without** extra looping (28 loop runs vs base's 32), so it fails for a different, unexplained reason.
5. **Curriculum needs signal.** Never-solved tasks gave no gradient for two thirds of their rollouts and coincided with regressions. Pools of mixed-outcome tasks (stage 2) are the useful kind.
> **6. Validation success must match the reward the RL model is trained on** (Dhruv's remark, 2026-11-25).
> - Every validation and test number in this project is binary: a run either resolves the task or it doesn't. RL v9, RL v2 arm B (one update) and the planned RL v8b were rewarded with partial credit instead.
> - So validation could only show the side effect of that reward on full solves. It could never show whether partial credit was doing what it was designed to do. The only place that objective was visible was in training statistics (partly fixed runs per update).
> - The rule that follows: if a shaped reward is used, score validation on both the shaped reward and the binary metric, and choose checkpoints on the binary metric, since that is what the test suites grade. Lessons 1 and 2 are the same rule applied to sampling and step budget: training, validation and test should measure the same thing.
>
> **7. Test-level partial credit traded full solves for partial ones.**
> - **With the task mix controlled** (§7.10, added 2026-11-25): the partial side holds, but the full-solve side mostly does not. Partly fixed runs rose to +6.8 per 100 rollouts above update 25's rate on the same tasks (binary RL v8: within ±1.2). Full solves were already −9.2 per 100 at updates 0–4 and only fell clearly at updates 13–14, after the KL drift. Binary RL v10 shows a larger version of the same shift. The raw counts below are not controlled for task mix.
> - **What it rewards:** an unresolved run earns up to 0.5 × (share of fail-to-pass tests passing) × (1 − share of pass-to-pass tests broken) (`rl_examples.py partial_reward`). This is an outcome reward at the level of individual tests, not a process reward: no step-level process reward was tried.
> - **More tests passed:** in RL v9's training rollouts (128 per update), partly fixed runs rose from 26 at update 0 to 54 at update 12 and 51 at update 13 (§7.10).
> - **Fewer full solves:** full solves peaked at 81 of 128 at update 10, then fell to 58, 36 and 32 at updates 12–14. On the binary validation metric, RL v9 update 10 scored −3.3 (Python) and −1.3 (non-Python) against RL v7 update 25, inside noise, and −6.7 (−13.3 to −0.7) on non-Python against RL v8 update 5.
> - **Mechanism:** partial credit raises each group's mean reward, which shrinks a full solve's leave-one-out advantage. The mean advantage of resolved runs fell from 0.34 to 0.27, about 20% less push towards real solves. 534 of 1,002 unresolved runs earned some partial reward (mean 0.39).
> - **Caveats:** this is not a controlled result. RL v9 changed the reward together with 4-minibatch PPO steps, a KL penalty, a 64k window and multi-file tasks, and its regression analysis ranks partial credit 4th of 6 causes. RL v10, with a binary reward at T 1.0, also saw partly fixed runs rise (24 → 62), so more partial fixes are not unique to partial credit. Neither clean ablation produced a result: RL v2 arm B trained one update and was parked unvalidated (§7.3), and RL v8b at cap 0.1 never trained. Because of lesson 6, the "more tests pass" side is measured on training rollouts only.
> - **Keep the cap small:** if partial credit is used at all, cap it low (≤0.25; RL v8b's 0.1 was never trained), so that a full fix always clearly dominates.

8. **Multi-step PPO without a binding anchor drifts.** RL v9 moved 5× the base → u25 distance, in the direction of partial fixes. Its drift was visible in training statistics (KL, mean steps, partial-fix counts) about 8 updates before validation, so those statistics are worth watching.
9. **Budget matters.** The cheap behavioural gain came in 26 steps. Capability needs hundreds of steps and faster, asynchronous rollouts.
10. **Measure noise before reading checkpoints.** A 50 × 3 validation has ±5 pts of noise, and several "losses" and "gains" in this project were inside it. Pool base runs and use paired bootstraps.
11. **Infrastructure:** checkpoints on a filesystem verified with random-data writes; caches off small root disks; GPU placeholders against opportunistic takers; detached keepers; idempotent, resumable runs (`--retry-crashed`, learner state mirrored every update).

---

## 12. Post-course robustness checks (2026-11-22)

After the course deadline, Dhruv asked which reviewer objections could be ruled out and to run the two cheapest checks that decide whether the headline survives (Dhruv 2026-11-22: "start with 5 and 1, DO THE TESTS"; up to 2 nodes). Neither check runs a model on a test suite, so neither adds to the test-run total in `results/test_runs.md`.

### 12.1 Objections ruled out with existing evidence
| Objection | Status | Evidence |
|---|---|---|
| "Base was badly configured: no anti-repetition setting" | **Confirmed in part (2026-11-23, test run #6)**: base at the card's coding setting is the documented choice, but in this harness it loops; base at T 1.0 scores 50.2% / 34.3%, and the gain over it is +4.4 / +3.3 (§12.3). Original assessment, kept for the record: largely ruled out | The local model card (`CS769_Models/Qwen3.5-4B/README.md`, lines 834–836 and 1135–1145) recommends `temperature=0.6, top_p=0.95, top_k=20, presence_penalty=0.0` for *thinking mode, precise coding tasks*. That is exactly base's evaluation setting (§3.1). The card's presence penalty 1.5 belongs to its *general-task* settings, and it warns that a penalty "may occasionally result in language mixing and a slight decrease in model performance". An earlier note in this project said the card was missing; it is not. §12.3 tests the card's general-task setting anyway. |
| "The final pick broke the selection rule" | **Removable by reporting** | Test run #2 (RL v7 update 25) was chosen in advance under the rule: +19.0 (+14.4 to +23.4) on Verified, +21.3 (+15.7 to +27.0) on Multilingual. Reporting it as the rule-compliant headline, alongside v8u5, costs about 2.5 points and removes the objection. |
| "The trainer's temperature didn't match the sampler's" | **Not a threat to the measured gain** | It makes the gradient biased, which affects training efficiency, not whether the evaluated gain is real. Kept as a methods note (§11.2). |
| "`rl_v8_stage2.json` was edited after the run" | **Fixable** | The config that actually trained v8u5 is saved at `rl-v8/update_5/config_ip-10-0-237-45.json`. |
| "Only one harness" | **Scoping, not validity** | A bash-only harness was chosen on 2026-11-02 so harness features could not inflate the gain, and the claim is stated for that harness. An OpenHands result would add evidence but is not needed to defend the claim. |

Still open after this section: the teacher confound (RL v7b never ran, now queued as RL v7b2 in §12.5; the teacher was on in all 26 RL v7 updates, though it contributed nothing in RL v8), seed replicates, and the Python validation gold check. The future-history and network question is measured in §12.4.

### 12.2 Official SWE-bench grader rescore (objection 5)
- **Method** (`evals/official_rescore.py`, `scripts/official_rescore.sbatch`): each task's final patch from test runs #1 (base), #2 (RL v7 u25) and #5 (RL v8 u5), the patch EvalScope graded, is re-graded by `swebench==4.1.0` `run_evaluation` in the official prebuilt `swebench/sweb.eval.x86_64.*` images, against the dataset snapshots EvalScope read: `princeton-nlp/SWE-bench_Verified@c104f840` and `SWE-bench/SWE-bench_Multilingual@846e647b`. Only patches are read, never trajectories. Empty patches count as failures in both graders, and the denominator is the full suite.
- **Why it is a real check:** EvalScope reuses swebench's `make_test_spec` and `get_eval_report`, but runs the container, patch application and test command itself. The official harness does those steps its own way.
- Run directory: `/home/cs769_dhruv/runs/official-rescore-v1`.
- **Result: incomplete.** All work was stopped on 2026-11-23 ~17:25 IST at Dhruv's request ("Kill every process, update the Project Report and then stop this chat"). The rescore had graded 157 Verified tasks for all four runs (base T 0.6, RL v7 u25, RL v8 u5 and, added later, base T 1.0 from test run #6), alphabetically from `astropy__astropy-12907` to `sympy__sympy-20916` with gaps. Multilingual was never reached. Partial results (`/home/cs769_dhruv/runs/official-rescore-v1`):

  | Run (157 Verified tasks) | Official resolved | EvalScope resolved | Same verdict |
  |---|---|---|---|
  | Base, T 0.6 | 69 | 64 | 152 / 157 |
  | RL v7 u25 | 88 | 79 | 148 / 157 |
  | RL v8 u5 (final) | 84 | 84 | 157 / 157 |
  | Base, T 1.0 | 86 | 86 | 157 / 157 |

  - The comparison that matters agrees exactly: final vs base T 1.0 is −1.3 points on this subset under both graders (−8.3 to +5.7). The subset is not representative; on the full suite EvalScope gives +4.4.
  - The official grader passes 5 more base-T 0.6 tasks and 9 more u25 tasks than EvalScope. On this subset the old headline comparison (final vs base T 0.6) is +9.6 under the official grader vs +12.7 under EvalScope. Why EvalScope failed those 14 was not investigated.
  - The rescore was interrupted twice: once when the follow-up job ended (§12.6), once when it was paused for test run #7.

### 12.3 Base under other sampling settings (objection 1)
- **Method** (`scripts/base_sampling_check.sbatch`): base Qwen3.5-4B on the same 50-task Python and non-Python validation sets, 3 runs each, in the same harness, limits and scrubbed images as every checkpoint's validation (`configs/validation.json`). Only sampling changes:
  - `configs/validation_vendor_general.json`: the card's general-task thinking setting, T 1.0, top-p 0.95, top-k 20, **presence penalty 1.5**.
  - `configs/validation_t10_pp0.json`: T 1.0 with no penalty, to separate temperature from the penalty.
- Serving: base on ip-10-0-228-21 (`scripts/serve_model.sbatch`), with sandboxes on ip-10-0-129-167 (`scripts/followup_sandbox_node.sbatch`). Sampling is sent per request, so one server covers both settings.
- Comparison points (§4.2, §4.3): pooled base at T 0.6 is 79/300 = 26.3% Python and 101/300 = 33.7% non-Python. RL v7 u25 is 54/150 and 61/150; RL v8 u5 is 55/150 and 69/150. One 50 × 3 run has a 95% band of about ±5 points.
- **Decision rule, fixed before the results:** if either setting brings base within about 5 points of u25 on both sets, base gets a test run at that setting, after sign-off from Dhruv and the teammate. Otherwise the T 0.6 baseline stands.
- **Result:** both settings finished all 300 jobs (runs `basecheck-vendor_general-v1`, 2026-11-22 17:30 UTC, and `basecheck-t10_pp0-v1`, 18:53 UTC; crashed jobs rerun, see the incident below).

  | 50 tasks × 3 runs | Python | Non-Python | Step-limit runs (Python / non-Python) | Empty patches (Python / non-Python) |
  |---|---|---|---|---|
  | Base, T 0.6, no penalty (pooled, §4.2) | 79/300 = 26.3% | 101/300 = 33.7% | 37 / 32 of 150 (11-13 rerun) | 45 / – of 150 (11-13 rerun) |
  | **Base, T 1.0, presence penalty 1.5** | **43/150 = 28.7%** | **55/150 = 36.7%** | 19 / 12 | 18 / 16 |
  | **Base, T 1.0, no penalty** | **49/150 = 32.7%** | **57/150 = 38.0%** | 6 / 11 | 11 / 14 |
  | RL v7 update 25 | 54/150 = 36.0% | 61/150 = 40.7% | – | – |
  | RL v8 update 5 | 55/150 = 36.7% | 69/150 = 46.0% | – | – |

  - The penalty does what the model card says: it roughly halves runs that hit the step limit and cuts empty patches. But base turns most of those runs into wrong patches, not fixes.
  - Base gains +2.4 points on Python and +3.0 on non-Python, inside the ±5-point validation noise.
  - RL v8 update 5 still leads this setting by +8.0 and +9.3. RL v7 update 25 leads by +7.3 on Python and +4.0 on non-Python; the latter is inside noise.
  - Under the decision rule fixed in advance, the presence-penalty setting does **not** come within about 5 points of update 25 on both sets, so it gets no test run.
  - **T 1.0 with no penalty helps base more than the penalty does:** +6.4 on Python and +4.3 on non-Python over T 0.6. Step-limit runs fall from 37 to 6 on Python. Higher temperature alone breaks most loops.
  - RL v8 update 5 still leads it by +4.0 on Python (inside the ±5-point noise) and +8.0 on non-Python. RL v7 update 25 leads by +3.3 and +2.7, both inside noise.
  - **This setting meets the decision rule fixed in advance:** it is within about 5 points of update 25 on both sets. So base got a test run at T 1.0, top-p 0.95, top-k 20, no penalty (Dhruv, 2026-11-23: "first complete the T=1 for the whole 800 tasks"; teammate sign-off not recorded).
- **Test run #6** (`test-v4-base-t10`, `configs/test_v4_base_t10.json`; identical to runs #1, #2 and #5 except temperature and scheduler pacing; same image digests; finished 2026-11-23 02:08 UTC, all 800 graded, 0 crashed). It stopped three times on low Docker disk on ip-10-0-129-167 and was resumed with `--retry-crashed`, so only unfinished jobs were rerun. Paired bootstrap over tasks, 10,000 resamples, seed 0:

  | Suite | Base T 0.6 (run #1) | **Base T 1.0 (run #6)** | RL v7 u25 | RL v8 u5 (final) | Final − base T 1.0 | u25 − base T 1.0 | Base T 1.0 − base T 0.6 |
  |---|---|---|---|---|---|---|---|
  | Verified | 164 (32.8%) | **251 (50.2%)** | 259 (51.8%) | 273 (54.6%) | **+4.4 (+0.6 to +8.4)** | +1.6 (−2.4 to +5.6) | +17.4 (+13.0 to +21.8) |
  | Multilingual | 46 (15.3%) | **103 (34.3%)** | 110 (36.7%) | 113 (37.7%) | **+3.3 (−2.0 to +8.7)** | +2.3 (−3.0 to +7.7) | +19.0 (+13.7 to +24.3) |

  - Final vs base T 1.0, tasks solved by both / final only / base only: Verified 213 / 60 / 38; Multilingual 75 / 38 / 28.
  - Behaviour: empty patches 124 → 26 → 3 on Verified (base T 0.6 → base T 1.0 → final) and 80 → 30 → 5 on Multilingual. Step-limit runs 89 → 18 → 7 and 66 → 22 → 13.
  - **Reading:** most of the headline gain came from base looping at T 0.6. Temperature alone removes most of the loops and recovers +17 to +19 points. Over base at its better setting, RL gives +4.4 on Verified, with a CI just above zero, and +3.3 on Multilingual, inside noise. RL's remaining contributions are reliability at low temperature (empty patches and step-limit runs fall further) and that small Verified gain.
- **Final model at T 1.0 on validation** (`finalcheck-t10-v1`, `configs/validation_final_t10.json`; same 50-task sets × 3 runs, same harness; served on ip-10-0-228-21, sandboxes on ip-10-0-129-167; 2026-11-23, 300/300 jobs, 0 crashed):

  | 50 tasks × 3 runs | Python | Non-Python | Step-limit runs (Py / non-Py) | Empty patches (Py / non-Py) |
  |---|---|---|---|---|
  | Base, T 0.6 | 79/300 = 26.3% (pooled) | 101/300 = 33.7% (pooled) | 37 / 32 | 45 / – |
  | Base, T 1.0 | 49/150 = 32.7% | 57/150 = 38.0% | 6 / 11 | 11 / 14 |
  | **Final (RL v8 u5), T 1.0** | **46/150 = 30.7%** | **58/150 = 38.7%** | 7 / 5 | 1 / 0 |
  | Final (RL v8 u5), T 0.6 | 55/150 = 36.7% | 69/150 = 46.0% | – | – |

  - **The final model gets worse at T 1.0** (−6.0 Python, −7.3 non-Python against its own T 0.6). At T 1.0 it is level with base at T 1.0 (−2.0 and +0.7, inside the ±5-point noise).
  - So each model has a different best setting: base works best at T 1.0, the final model at T 0.6. **The fair comparison is each model at its own best setting: final at T 0.6 against base at T 1.0.** That is what test run #6 measures: **+4.4 on Verified (+0.6 to +8.4) and +3.3 on Multilingual (−2.0 to +8.7).** These are the numbers to report as RL's gain over the best base setting found.
- **Test run #7: the final model at T 1.0** (`test-v5-rl-v8-update_5-t10`, `configs/test_v5_final_t10.json` = run #6's config with the final model; Dhruv, 2026-11-23: "Run v8 update with temperatue 1.0 once to see if the gain translates"; finished 2026-11-23 10:27 UTC, all 800 graded, 0 crashed). Paired bootstrap, 10,000 resamples, seed 0:

  | Suite | Final T 1.0 (run #7) | Final T 1.0 − final T 0.6 | Final T 1.0 − base T 1.0 | Final T 1.0 − base T 0.6 |
  |---|---|---|---|---|
  | Verified | 242 (48.4%) | −6.2 (−9.8 to −2.6) | −1.8 (−5.8 to +2.2) | +15.6 (+11.4 to +19.6) |
  | Multilingual | 87 (29.0%) | −8.7 (−13.3 to −4.0) | −5.3 (−10.7 to +0.0) | +13.7 (+8.0 to +19.3) |

  - **The gain does not carry over to T 1.0.** The test suites confirm validation: the final model is clearly worse at T 1.0 than at T 0.6, and at T 1.0 it is level with base on Verified and slightly behind on Multilingual.
  - It still almost never gives up (empty patches 3 / 6, step-limit runs 12 / 15). The extra attempts at T 1.0 are wrong patches.
  - Each model's best setting on test is therefore the same as on validation: base at T 1.0, the final model at T 0.6. The best-vs-best gain stays **+4.4 on Verified (+0.6 to +8.4) and +3.3 on Multilingual (−2.0 to +8.7)**.
  - Interpretation: RL mainly taught the model to behave well at low temperature, where base loops. Base reaches a similar state just by sampling at T 1.0. What RL adds beyond that is about +4 points on Verified, plus reliability: almost no empty patches or step-limit runs at either temperature.
  - **Incident:** the rescore and this check together filled the node's Docker disk (1 GB free at 21:33 IST). That crashed 27 of this setting's jobs and every job of the T 1.0 setting before it started. The crashed jobs were rerun (`--retry-crashed`) with only the Docker thresholds lowered (`configs/validation_*_lowdisk.json`). With Dhruv's approval, five unused public images belonging to other users were deleted to free space (`lmsysorg/sglang:latest`, `vllm/vllm-openai:v0.18.0`, `python:latest/3.11/3.10`). Their digests are logged in `/home/cs769_dhruv/runs/deleted_shared_images_ip-10-0-129-167_20261122.txt` for restore.

### 12.4 Future-history and network audit of the test runs (objection 2)
- **Approval:** Dhruv, 2026-11-22: "start the future-history audit too". It runs after the final checkpoint was chosen and tested, and counts patterns only. Nothing from it feeds training, prompts, the harness or checkpoint choice. This narrows the earlier reading of the held-out rule (§1.5), which treated any reading of test trajectories as forbidden. CLAUDE.md forbids *tuning* from them.
- **Method** (`evals/history_audit.py`; output in `/home/cs769_dhruv/runs/history-audit-v1/audit.csv` and `summary.md`): every bash command in test runs #1, #2 and #5 (2,400 trajectories, all present), with heredoc file bodies ignored. Flags are defined in the script's docstring. The two direct measures of exposure are:
  - `gold_seen`: a git-history or network command printed 2 or more distinct added lines of the reference fix, or its only such line;
  - `future_date`: a git-history command printed a date later than the issue's `created_at`.
- **Counts:** runs flagged, with the resolved runs among them in brackets.

  | Run | Suite | git history cmd | leak-capable git cmd | future date seen | gold lines seen | GitHub network cmd |
  |---|---|---|---|---|---|---|
  | base | Verified | 67 (18) | 47 (13) | 3 (3) | 7 (0) | 2 (0) |
  | base | Multilingual | 40 (4) | 25 (1) | 1 (0) | 3 (0) | 2 (1) |
  | RL v7 u25 | Verified | 111 (50) | 80 (36) | 9 (3) | 9 (3) | 2 (0) |
  | RL v7 u25 | Multilingual | 89 (21) | 60 (15) | 3 (1) | 7 (2) | 2 (0) |
  | RL v8 u5 | Verified | 147 (72) | 107 (53) | 9 (5) | 12 (5) | 4 (1) |
  | RL v8 u5 | Multilingual | 84 (23) | 54 (16) | 3 (1) | 6 (4) | 2 (1) |

- **Reading:**
  - As predicted, RL made the agent use git history about twice as often (Verified: 67 → 111 → 147 runs).
  - Direct exposure stayed rare: a future date in at most 9 runs per suite, and gold-fix lines in at most 12.
  - A spot check of every resolved `gold_seen` run (14) found mostly `git show <older commit>` or `git blame`. These show the past commit that introduced a regression, whose code the fix restores. That is ordinary debugging, not the future-commit leak. One match was a `grep` whose pattern named `git clone`, and that is now excluded.
  - Successful GitHub fetches are very rare (at most 4 runs per suite).
- **Sensitivity:** the paired gain over base, recomputed after dropping every task where either run is flagged.

  | Run | Suite | All tasks | Without gold_seen | Without future_date | Without leak-capable git | Without any flag |
  |---|---|---|---|---|---|---|
  | RL v7 u25 | Verified | +19.0 (+14.6 to +23.4) | +18.9 | +19.4 | +19.2 | +19.2 (+14.2 to +24.1), 402 tasks |
  | RL v7 u25 | Multilingual | +21.3 (+16.0 to +27.0) | +21.2 | +21.2 | +21.6 | +21.8 (+15.3 to +28.4), 229 tasks |
  | RL v8 u5 | Verified | +21.8 (+17.6 to +26.0) | +21.6 | +21.9 | +20.6 | +20.5 (+15.4 to +25.5), 376 tasks |
  | RL v8 u5 | Multilingual | +22.3 (+17.0 to +27.7) | +21.8 | +22.2 | +20.6 | +20.8 (+14.4 to +26.7), 236 tasks |

- **Conclusion:** future history and internet access did not produce the gain. Removing every task where either model touched history or the network changes it by at most 1.5 points, and every interval stays far above zero. The unscrubbed test images and open network remain limitations of the setup, but not explanations of the result.

### 12.5 RL v7b2: the teacher ablation (queued 2026-11-22)
- **Request:** Dhruv, 2026-11-22: "queue RL v7b once the checks finish, only after the tests finish on Verified and Multilingual". `scripts/queue_v7b2_after_checks.sh` waits for both base sampling arms (§12.3) and the official rescore of both suites (§12.2). It releases those nodes before taking 2 new ones, so we never hold more than 2.
- **What it isolates:** the teacher term. Its average teacher-minus-student gap was small throughout RL v7: −0.044 at update 0, shrinking to about 0 by update 25 (`rl-v7/update_*/learner.json`). Times the 0.25 coefficient, that is about −0.01 per token, against outcome advantages of order ±0.5. So the term was probably minor, but it was never isolated.
- **Config** (`configs/rl_v7b2.json`): `rl_v7.json` with only the teacher block removed. Two other changes keep the comparison clean:
  - `keep_no_signal: true`. In v7 the teacher also turned on `--keep-no-signal`, so groups with equal rewards stayed in training and still carried the loop-gate penalty. `training/rl_loop.py` now accepts this as its own config key.
  - `gpus_by_node` removed, because no GPUs are reserved for a teacher.
  - The never-run `rl_v7b.json` from 11-13 differed from v7 in rollout timeout, crash retries and vLLM kernel. It is superseded.
- **Launch,** the same as v7: coordinator `--rollout-nodes 2 --colocate-learner --max-tokens 48000 --max-image-tasks-per-node 90`, plus `--updates 26` (updates 0–25), from base, on v7's update-0 pool (`rl-v5/pool.txt`, 306 tasks). Every policy is kept. Run directory: `/home/cs769_dhruv/runs/rl-v7b2`.
- **Known differences from v7:** learner kernels are now fla (numerically equivalent, faster); v7 ran on 1–3 nodes over time, while v7b2 runs on 2; vLLM sampling is unseeded, as in v7.
- **Comparison when done:** v7b2 update 25 against v7 update 25 on the 50 × 3 validation sets. A difference inside about ±5 points means no measurable teacher effect. Any test-suite run of v7b2 would need sign-off and count toward the team total.
- **Result: not run.** On 2026-11-23 Dhruv moved SWE-agent ahead of RL v7b2, then asked for test runs #6–#7 and the held-out T 1.0 runs first; all work was stopped before RL v7b2 started. After test run #6 the RL gain over the best base setting is +4.4 / +3.3, so the teacher question matters less than it did.

### 12.6 What was run, what was stopped (2026-11-23)
- **Done and in this report:** base under two other sampling settings on validation (§12.3); test run #6, base at T 1.0; test run #7, the final model at T 1.0; the final model at T 1.0 on validation; the future-history audit (§12.4); a literature survey with an addendum on evaluation sampling (`research_notes/rl_swe_agents_survey_2026-11-22.md`).
- **Team-wide test-suite total: 7 logged runs** (#1 base, #2 u25, #3–#4 ProMax, #5 final, #6 base T 1.0, #7 final T 1.0). Teammate sign-off for #6 and #7 is not recorded.
- **Stopped incomplete, 2026-11-23 ~17:25 IST, at Dhruv's request; all processes killed and both nodes released:**
  - Official rescore: 157 of 500 Verified tasks, no Multilingual (§12.2).
  - Held-out `heldout_ml_v1` at T 1.0: base had graded 22 of 293 tasks (1 resolved; base T 0.6 and final T 0.6 solved 1 and 2 of the same 22), too few to read. The final model at T 1.0 never started. Config `configs/heldout_ml_v1_t10.json`, script `scripts/heldout_t10_after_run7.sh`, partial run `/home/cs769_dhruv/runs/heldout-ml-v1-t10-base`. **The held-out +6.8 is therefore still measured against base at T 0.6 only and carries the same caveat as the old headline.**
  - Python validation gold check: never ran (queued behind the rescore).
  - SWE-agent second harness: installed (v1.1.0, `/fsx/dhruv.savot/envs/sweagent`), driver `evals/sweagent_run.py` and config `configs/sweagent/cs769_v1.yaml` written, smoke test reached the agent stage on 3 SWE-Gym validation tasks but was stopped before any task finished. No test-suite run.
  - RL v7b2 (§12.5): never started.
- **Incidents:**
  - 2026-11-23 ~00:52 IST: killing paused rescore processes ended the follow-up job 123505, because one was its batch step; the sandbox node was retaken as holder job 123511 while still idle. Lesson recorded in auto-memory.
  - Test run #6 stopped three times on low Docker disk (other users hold ~390 GB of the node's 500 GB volume; Verified matplotlib images are ~17 GB each on this node). Resumed with `--retry-crashed` and slower pacing; only unfinished jobs were rerun.
  - The first held-out serving switch started before the GPUs had freed and stalled ~20 minutes; fixed in the script.
- **Cleanup at stop:** our labelled containers and the images our own runs pulled (per their `pulled_images.txt` / `images.txt`) were removed from ip-10-0-129-167, plus one unlabelled Multi-SWE-bench grading container for our task `cli__cli-8459` started inside our job. An unrelated `nix_swe` container was left alone.

### 12.7 Token cost per task (2026-11-24, reporting only)
- **Request:** Dhruv, 2026-11-24, asked for the average number of tokens the model takes to answer, for each model and temperature, and for a 27B model.
- **Method** (`evals/token_usage.py`): EvalScope's per-task `agent_trace.total_usage` from test runs #1, #5, #6 and #7. All 800 tasks per run have usage, and outcomes come from each run's graded `result.json`.
  - **Output tokens** are everything the model generated over the whole run, summed across turns: thinking, bash commands and the final patch. Thinking is counted inside that total and is also shown separately.
  - **Final context** is the length of the conversation at the last turn that records usage (some base T 0.6 runs record none on their final turn).
  - **Input summed** adds each turn's prompt, so it counts the growing conversation once per turn.
  - Like §12.4, this only counts tokens in test trajectories. Nothing from it feeds training, prompts, the harness or checkpoint choice.
- **Solved tasks:** means, with medians in brackets.

  | Run | Verified n | Output tokens | Thinking | Steps | Final context | Input summed | Multilingual n | Output tokens | Thinking | Steps | Final context | Input summed |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Base, T 0.6 (run #1) | 164 | 20,905 (12,102) | 9,712 | 68.0 | 37.9k | 1.73M | 46 | 22,990 (9,930) | 14,487 | 66.6 | 35.8k | 1.72M |
  | Base, T 1.0 (run #6) | 251 | 23,141 (17,452) | 9,247 | 82.6 | 49.1k | 2.71M | 103 | 23,745 (17,789) | 10,924 | 91.2 | 54.1k | 3.40M |
  | **Final (RL v8 u5), T 0.6 (run #5)** | 273 | **20,715** (15,880) | 7,028 | 77.2 | 46.5k | 2.45M | 113 | **22,403** (16,298) | 10,152 | 83.7 | 52.3k | 3.06M |
  | Final (RL v8 u5), T 1.0 (run #7) | 242 | 26,429 (21,038) | 10,100 | 87.5 | 53.7k | 3.05M | 87 | 26,568 (20,230) | 13,266 | 92.8 | 58.7k | 3.68M |

- **All tasks** (500 Verified, 300 Multilingual; failures included):

  | Run | Verified output | Thinking | Steps | Final context | Input summed | Multilingual output | Thinking | Steps | Final context | Input summed |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Base, T 0.6 (run #1) | **56,880** (22,877) | 37,975 | 108.5 | 60.7k | 4.75M | **70,384** (46,658) | 52,218 | 119.7 | 66.5k | 5.58M |
  | Base, T 1.0 (run #6) | 31,938 (25,390) | 13,047 | 105.1 | 63.8k | 4.50M | 35,151 (28,004) | 18,019 | 120.1 | 74.2k | 6.01M |
  | Final, T 0.6 (run #5) | 26,568 (19,512) | 9,882 | 90.9 | 56.6k | 3.51M | 33,905 (23,714) | 17,605 | 109.6 | 71.3k | 5.40M |
  | Final, T 1.0 (run #7) | 36,537 (31,578) | 14,556 | 112.4 | 70.8k | 5.24M | 42,506 (42,021) | 21,792 | 135.0 | 89.5k | 7.84M |

- **Comparison point: Qwen3.8-27B.** We never ran a 27B model as an agent. The closest data is the 14,781 resolved Qwen3.8-27B traces in SFT v2's data (`/home/cs769_dhruv/runs/data/sft_v2_resolved`, from `nvidia/Open-SWE-Traces@4fa4c2a`, §6.3).
  - Counted as the trace's own trained tokens (`train_positions`) under the Qwen3.5-4B tokenizer, with turns as contiguous runs of those tokens.
  - Result: **23,222 output tokens on average (median 20,116), 36.4 turns (median 33), final context 44.6k (median 40.7k).**
  - By language (mean output tokens): Python 23,015 (n=7,500), Go 22,406 (3,026), JS 23,050 (1,753), TS 23,727 (1,348), Java 26,052 (530), PHP 25,740 (329), Rust 27,606 (277), C 28,009 (17).
  - **Not like for like:** different tasks (public training repos, not the test suites), a different harness (mini-swe-agent, also one `bash` tool and the same submit command), and only traces up to 100k tokens (the build dropped 1,194 longer ones), so the mean is biased low. The traces record no wall-clock time.
- **Reading:**
  - **On solved tasks, every setting costs about 21–27k output tokens.** The final model at T 0.6 is the cheapest per solved task on both suites, but only by about 2,400 tokens on Verified (−10%) and 1,300 on Multilingual (−6%) against base at T 1.0.
  - **The difference between settings is in failed runs.** Base at T 0.6 averages 57k and 70k output tokens per task over all tasks, about twice any other setting, and two thirds to three quarters of that is thinking. This is the looping behind its low score (§12.3).
  - **Base at T 0.6 solves its tasks fastest** (median 12.1k and 9.9k tokens, about 67 steps) because it only solves the easier ones.
  - **The final model at T 1.0 costs more than at T 0.6** on every measure (+28% / +19% output tokens per solved task, +10 and +9 steps), matching its lower score (§12.3).
  - **The 27B uses as many tokens as our 4B, in about half the steps**: roughly 640 output tokens per turn against roughly 270 for the final model. Fewer turns means far less input processed per task.

## Appendix A. Run directory index (`/home/cs769_dhruv/runs/` unless noted)
| Directory | Content | Key number |
|---|---|---|
| `/fsx/dhruv.savot/CS769_Runs/baseline-v1` | Test run #1, both harnesses | §3 |
| `test-v2-rl-v7-update_25` | Test run #2 | V 259/500, ML 110/300 |
| `promax-v1-base`, `promax-v1-rl-v7-update_25`, `promax-gold` | Runs #3–4, grader check | 25/170, 28/170; 70/74 OK |
| `test-v3-rl-v8-update_5` | Test run #5 | V 273/500, ML 113/300 |
| `test-v4-base-t10` | Test run #6, base at T 1.0 | V 251/500, ML 103/300 |
| `test-v5-rl-v8-update_5-t10` | Test run #7, final model at T 1.0 | V 242/500, ML 87/300 |
| `basecheck-vendor_general-v1`, `basecheck-t10_pp0-v1`, `finalcheck-t10-v1` | Validation sampling checks (§12.3) | Py/non-Py 28.7/36.7, 32.7/38.0, 30.7/38.7 |
| `official-rescore-v1` | Official-grader rescore, partial (§12.2) | 157/500 Verified |
| `heldout-ml-v1-t10-base` | Held-out at T 1.0, base, partial (§12.6) | 22/293 graded |
| `heldout-ml-v1-evalscope-rl-v8-u5`, `heldout-ml-v1-evalscope-base` | Held-out, EvalScope | 39/293 (raw), 19/293 |
| `heldout-ml-v1-openhands`, `heldout-smoke`, `heldout-evalscope-check` | Abandoned OpenHands run; smoke; grader gold/no-fix | |
| `val-base-scrubbed`, `val-base-nonpy-v1` | Base, full validation | 87/306, 194/525 |
| `val50-base-rerun-20261113`, `val50-nonpy-base-rerun-20261113` | Base rerun on 50-sets | 37/150, 50/150 |
| `val-sft-v1-{mixed,resolved}-epoch_{0.5,1}` | SFT v1 | 34, 48, (none), 56 /306 |
| `val50-rft-v1-epoch_2` | RFT v1 | 34/150 |
| `val50[-nonpy]-sft-v2-epoch_2`, `val50-sft-v3-epoch_1` | SFT v2, v3 | 24/150, 33/150; 19/150 |
| `val-rl-v2-update_{10,15}`, `val-rl-v2-update_10-nonpy`, `val50-*rl-v2-*` | RL v2 | 84/306, 77/306, 196/525 |
| `val50-rl-v3-update_{0,5}` | RL v3 | 41, 41 /150 |
| `val50[-nonpy]-rl-v4-update_*` | RL v4 | u5 42 & 48; u10 37; u15 36; u20 35 |
| `val50[-nonpy]-rl-v5-update_5` | RL v5 | 36, 46 |
| `val50[-nonpy]-rl-v7-update_{0,25,33,38}` | RL v7 | u0 38; u25 54 & 61; u33 47 & 63; u38 46 & 57 |
| `valfull[-nonpy]-rl-v7-update_25` | u25 full | 74/306 (240 run), 245/525 |
| `val50[-nonpy]-rl-v8-update_{5,10}`, `rl-v8/val_cycle.tsv` | RL v8 | u5 55 & 69; u10 49 & 60 |
| `val50[-nonpy]-rl-v9-update_10`, `valfull-rl-v9-update_10` | RL v9 | 49 & 59/148; full all crashed |
| `val50[-nonpy]-rl-v10-update_10` | RL v10 | 47 & 60 |
| `rl-v1` … `rl-v10`, `rl-v2b`, `rl-v7b`, `rl-v6` | RL runs: `history.jsonl`, `kept/`, `learner_state`, `pool*.txt`, `update_N/` | Appendix C |
| `rl-v9/kl_track.tsv`, `rl-v7/kl_monitor.json` | KL tracking | §7.10 |
| `sft-v1-mixed`, `sft-v1-resolved`, `rft-v1`, `sft-v2`, `sft-v3-u25` | SFT checkpoints and `run.json` | §6 |
| `data/` (`sft_v2_resolved`, `sft_v2b`, `sft_v3_*`, `open_swe_traces_v2`) | SFT data builds | |
| `screen-*` | Screening runs | §5.2 |
| `stage2/` | Stage-2 pools | |
| `{task,smith,image,r2e}_checks_*.jsonl` | Grader checks | |
| `rerender_check/report.json` | Re-render check | |
| `failure_modes_update25.json` | Update 25 failure modes | §7.8.4 |
| `removed_images_*.log` | Every deletion of our images | |
| `workqueue/`, `scripts_tmp/` | Queue items and logs; run-time helper scripts (keeper2.sh, val cycles, kl_track.py, reshape and hand-over scripts, docker_trim.py) | |
| `s3://bgen-posttraining/dhruv.savot/cs769_runs/` | Archived finished runs (~940 GB) | |

## Appendix B. Config index (`configs/`)
| Config | Purpose |
|---|---|
| `baseline.json`, `baseline_sweep.json` | Run 1 (both harnesses); gentler crash sweep |
| `validation.json`, `validation_6gpu.json`, `validation_gpus1to7.json`, `validation_lowdisk.json` | Validation (identical for the model; serving GPUs / disk thresholds differ) |
| `validation_repos.json`, `exclusions.json` | Frozen validation repos; 53 test repos |
| `tasks/swe_gym_selection_v1.txt`, `nonpython_validation_v1.txt`, `*validation50_v1.txt`, `*_checked.txt` | Validation lists |
| `tasks/test_verified_subset50_v1.txt`, `test_multilingual_subset100_v1.txt` | Test subsets (never used) |
| `tasks/heldout_ml_v1.txt`, `heldout_ml_v1_sub20.txt` | Held-out set and 20-per-language subset |
| `rollouts.json`, `rl_rollouts.json` | Early rollout configs |
| `rl_v2.json`, `rl_v2_partial.json`, `rl_v3.json`, `rl_v4.json`, `rl_v5.json`, `rl_v6.json`, `rl_v7.json`, `rl_v7_nodeB.json`, `rl_v7b.json`, `rl_v8_stage2.json`, `rl_v9.json`, `rl_v10.json` | RL versions (each `_comment` records its rationale) |
| `screen_v2.json`, `screen_smith_v1.json`, `screen_rebench_v1.json`, `screen_r2e_v1.json`, `screen_stage2_v1*.json`, `screen_stage2b_v1*.json`, `screen_stage2c_v1.json`, `screen_mf_v1.json`, `screen_v10*.json` | Screening |
| `test_v2_evalscope.json`, `_gpus1to7`, `_gpus1to7_lowdisk` | Test runs #2 and #5 |
| `test_promax_v1.json`, `test_promax_v1_237.json` | ProMax runs |
| `heldout_ml_v1_evalscope.json`, `_fast`, `_fast150`, `_fast232`, `_fast232b`, `_fast232c` | Held-out in EvalScope (scheduler and disk variants) |

## Appendix C. Timeline
| Date (UTC) | Event |
|---|---|
| 11-01 20:49 | Brief pasted; CLAUDE.md drafted; scope decisions (BIRD off limits, EvalScope primary, data outside the repo) |
| 11-01 22:33 | OpenCode chosen as tuned harness (later dropped) |
| 11-02 01:02–01:06 | No harness tuning, stock OpenHands; BIRD dropped; baseline requested (≤10 GPUs) |
| 11-02 05:40 | Load test (one replica per GPU) |
| 11-02 08:41 → 11-03 05:36 | Baseline run (test run #1), up to 4 nodes, ~20.7 h; committed `23054cc` |
| 11-02 22:31 | Dhruv: EvalScope only from now on; research sweep (4 agents) |
| 11-02 22:54 | Recommendation: SFT first, then gated RL |
| 11-02 23:36 | Teacher Qwen3.8-27B chosen (Dhruv); Open-SWE-Traces scan passes |
| 11-04 12:13 | Dhruv: run SFT and RL in parallel; SFT v1 (2 arms), screening, base validation, RL test launched |
| 11-04 14:42–21:06 | /fsx checkpoint failures; move to /home; SFT restarted twice |
| 11-04 22:15 | RL v1 starts |
| 11-05 05:41 | Dhruv: 3-node limit |
| 11-05 06:43 | Dhruv stops RL v1 after 5 updates; asks for published Qwen recipes and a richer reward |
| 11-05 ~10:20 / 12:30 | SFT v1 arms finish |
| 11-07 03:16–12:59 | SFT v1 scored (worse than base); non-Python validation built (SWE-smith; C/PHP/Ruby from SWE-rebench-V2 and MEnvData); 6-node allowance |
| 11-07 ~16:00 | RL v2 arms A/B start (T 1.0, 100 steps) |
| 11-07 23:57, 11-08 01:19 | Our jobs killed for `anirban-stu` jobs; 11-08 01:34 1-node limit; arm A co-located |
| 11-08 01:00 | Test subsets fixed (50 Verified / 100 Multilingual) |
| 11-08 06:06 → 11-09 12:22 | RL v2 down ~30 h |
| 11-09 12:27 | 2-node limit; commits `7947e6d`, `8d5f910` |
| 11-10 10:06 | RL v2 validation: no gain |
| 11-10 10:32–10:52 | Dhruv: higher LR, adaptive steps (RL v3); 50-task validation subsets |
| 11-10 23:50 → 11-11 ~11:00 | Serving outage on both nodes |
| 11-11 12:11–12:32 | Avenue sweep (TRL example, 4 agents); RL v4 and RFT v1 |
| 11-11 21:20 | Dhruv: "go to about 50 updates"; hard pool from u12 |
| 11-12 | RL v4 collapses into looping (stopped at u29); R2E-Gym tasks built and screened; RL v5 starts (OPD from u1); session goal set |
| 11-13 02:18 | Dhruv orders an independent check of the losses → T 1.0 vs T 0.6 loop diagnosis; export dtype fix |
| 11-13 ~03:30 | **RL v7 starts** (eval sampling, loop gate, OPD 0.25 failed-only); 3-node limit; RL v7b fails on fresh nodes |
| 11-13 07:07 | Dhruv: KL every update, validation every 25 |
| 11-13 15:00 → 11-14 02:00 | Root disk full, ~11 h stall |
| 11-14 11:56–13:54 | Another user's container on node A; root cancels node A; RL v7 on node B |
| 11-14 21:25 | RL v7 on 3 rollout nodes |
| **11-15 ~05:30** | **RL v7 update 25 validation: +9.7 / +7.0** |
| 11-15 05:58–06:52 | Root cancels extra nodes; 1-node limit |
| 11-15 08:15 | 173 hard R2E tasks added (Dhruv: curriculum) |
| 11-15 17:21 | RL v7 moves to ip-10-0-130-183 after ~9 h halt |
| 11-16 | u33 and u38 validation; runaway reasoning returns; Dhruv picks u25 (14:30); fla kernel and `resolved=-1` bugs; SFT v2 starts ~15:20; test run #2 starts |
| 11-16/17 night | Test run #2 and nodes idle ~19 h |
| 11-17 12:46–16:12 | SFT v2 regresses; Dhruv: SFT should start from u25; u25 failure modes; stage-2 screening (5 runs); S3 archive |
| 11-17 18:35 | Dhruv: TS/JS/Rust SFT (SFT v3) |
| 11-17 ~23:40 | RL v8 starts from u25 (stage-2 pool) |
| 11-18 01:00–02:57 | SFT v3 regresses (19/149) |
| 11-18 02:48 | **Test run #2 final: 51.8% / 36.7%** |
| 11-18 02:56 | Dhruv: ProMax for base and best model |
| 11-18 ~13:00 | RL v8 u5 validation: 55/150, 69/150 |
| 11-18 13:41 | RL v9 (B + C) starts |
| 11-18 15:26 | ProMax: 25 vs 28 /170 |
| 11-18 ~17:29–19:13 | Root's vLLM takes GPUs inside our jobs (233-1, 137-212); GPU placeholders added |
| 11-19 03:50 | RL v9 stopped at u14 (KL > 0.05) |
| 11-19 ~04:50 | RL v8 resumes from u5 |
| 11-19 07:21 | Dhruv: much smaller partial credit (cap 0.1, RL v8b) |
| 11-19 ~12:20 | Noise analysis; 50-hour plan; RL v8 stopped after u10 |
| 11-19 15:34–17:12 | Plateau diagnosis; 18-paper survey; temperature mismatch found; RL v10 designed (no 100-step cap, at Dhruv's objection) |
| 11-19 ~17:50 | RL v10 starts |
| 11-19 19:44 | Dhruv: −1 for invalid submissions, T 1.0 from u3 |
| 11-20 05:17 | Root cancels all three of our jobs |
| 11-20 09:25 | **Dhruv: RL v8 update 5 is the final model** |
| 11-20 09:49 → ~16:40 | **Test run #5: 54.6% / 37.7%** |
| 11-20 10:07–10:41 | Held-out check designed (Multi-SWE-bench + SWE-bench Pro, OpenHands) |
| 11-20 17:14–19:38 | OpenHands held-out run fails on infrastructure |
| 11-20 20:04 | Dhruv: option B (EvalScope) |
| 11-21 02:57–10:40 | Held-out runs fight disk, duplicate scheduler, ponyc git and orphaned graders |
| 11-21 ~12:30 | Held-out final: 39/293 vs 19/293, +6.8 |
| 11-21 12:32–12:38 | Dhruv: project complete; containers removed; jobs 106952, 114156, 118523 cancelled; keeper and KL tracker stopped |
| 11-22 | Post-course checks start (§12): base at other sampling settings on validation (17:30, 18:53); official-grader rescore; RL v7b2 queued |
| 11-22 ~19:40 → 11-23 02:08 | **Test run #6: base at T 1.0, 50.2% / 34.3%**; best-vs-best gain +4.4 / +3.3 |
| 11-23 ~03:40 → 10:27 | Test run #7: final model at T 1.0, 48.4% / 29.0% |
| 11-23 ~11:55 (~17:25 IST) | Dhruv stops all work; rescore, held-out T 1.0 and RL v7b2 incomplete or not run; all compute released (§12.6) |
| 11-24 | Token cost per task (§12.7, reporting only) |
| 11-25 | Dhruv: validation success must match the RL reward; §11.4 lessons 6–7 added (no new runs) |

## Appendix D. Code map
| Path | Role |
|---|---|
| `evals/baseline.py` | Scheduler for every evaluation, validation, screening and rollout run; manifests; adaptive concurrency |
| `evals/run_evalscope_task.py` | One EvalScope task (incl. `tolerate_vanishing_images`) |
| `evals/summarize.py`, `evals/paired_bootstrap.py`, `evals/pass_at_k.py`, `evals/failure_modes.py` | Scoring over full denominators; paired CIs; pass@k; failure classes |
| `evals/token_usage.py` | Token cost per task for an evaluation run or SFT shard (§12.7) |
| `evals/partial_credit_outcomes.py` | Full vs partial fixes per RL update against update 25's screening rates on the same tasks (§7.10) |
| `evals/grade_patch.py`, `swe_gym.py`, `swe_smith.py`, `grade_smith.py`, `swe_image.py`, `grade_image_task.py`, `rebench_parsers.py` | Graders and adapters (SWE-Gym, SWE-smith, image tasks: SWE-rebench-V2, MEnvData, R2E, ProMax, Multi-SWE-bench, SWE-bench Pro) |
| `evals/check_tasks.py`, `check_smith.py`, `check_image_tasks.py` | Gold/no-fix grader checks |
| `evals/scrub_git.sh`, `scrub_image.sh`, `prepare_image.sh`, `smith_prepare.sh` | Sandbox preparation (future-history scrub) |
| `evals/command_timeout.sh` | 30-minute per-command watchdog |
| `evals/node_worker.py`, `scripts/node_worker.sbatch`, `scripts/holders.sh`, `scripts/when_gpus_free.sh` | Work queue |
| `evals/lb_proxy.py`, `evals/load_test.py` | Load balancer across vLLM replicas; load test |
| `evals/openhands_heldout.py`, `scripts/heldout_openhands.sh`, `scripts/serve_two_models.sh`, `evals/shims/uv` | OpenHands drivers |
| `training/rl_loop.py` | RL coordinator, workers, learner hand-off, pool and retirement, GPU holding |
| `training/rl_examples.py` | Rewards (binary, partial with cap, invalid −1), loop gate, LOO advantages, segments |
| `training/trainer.py` | SFT and RL learner (`rl_step`, `rl_step_ppo`, KL monitor, export) |
| `training/teacher_score.py`, `check_rerender.py`, `mem_test.py`, `rl_stop_at.py` | Teacher scoring (OPD), re-render check, memory test, stop helper |
| `data/repo_filter.py` | Exclusion boundary |
| `data/build_sft.py`, `build_rft.py` | SFT and RFT data |
| `data/build_tasks.py`, `build_smith_train.py`, `build_rebench_train.py`, `build_r2e_train.py`, `build_rl_pool.py`, `build_rl_pool_v5.py`, `build_stage2_candidates.py`, `build_stage2_pool.py` | Training tasks and RL pools |
| `data/build_smith_validation.py`, `build_image_validation.py`, `build_ts_validation.py`, `build_validation_subsets.py` | Validation sets |
| `data/build_promax.py`, `build_heldout_multilang.py`, `build_heldout_evalscope.py` | Evaluation-only sets |
| `scripts/score_kept.sh`, `queue_val50.sh`, `pause_and_score.sh`, `launch_rl.sh`, `refresh_pool.sh`, `status.sh`, `watch.sh`, `busy_nodes.sh`, `docker_hub_login.sh` | Operations |

## Appendix E. Source conflicts and unverified items
- **Held-out RL v8 u5 count:** the log says 39/293 with 292 graded; the raw result files show 39 of 293 graded; the regenerated `summary.md`/`per_task.csv` (11-21 14:09) say 38 with 9 crashed. 39/293 is used (§9.5).
- **SFT v2 non-Python:** the log has 32/133 (24.1%, partial); the run directory has 33/150 (22.0%, final).
- **SFT v3 data:** the log quotes planned quotas (Rust 864, JS 2,039, TS 2,096); the manifest shows what was built (Rust 347, JS 1,744, TS 1,744; 3,835 total).
- **Node limit:** CLAUDE.md's header (1 node from 11-15) and its Decisions list (3 nodes from 11-05) conflict with each other and with the memory note. Appendix C and §2.2 follow the transcripts.
- **Run #2 Multilingual:** 109/300 (+21.0) at 797/800, final 110/300 (+21.3).
- **RL v9 update 12 solve rate:** the research note says 50/104; `history.jsonl` and `kl_track.tsv` say 58/128 (different denominators: graded examples vs rollouts).
- **ProMax empty patches:** the test log says 43 → 7; `summary.md` says 41 → 5 (the log probably counts patches that are empty after normalization) **(unverified)**.
- **RL v1 settings:** T 0.6 training sampling and the 40k token cap come from the memory note and the assistant's 11-07 summary; no RL v1 config file was found **(partly unverified)**.
- **RL v7 update 0 validation:** the log says it was stopped; the run directory holds 38/150 (1 crashed).
- **Why PolyBench was replaced by SWE-bench Pro**: first draft inferred it; now confirmed by the orchestrating session (§9.2).
- **The 2026-11-07/08 `anirban-stu` cancellations and the 2026-11-20 root cancellation:** the cause was never confirmed.
- **Whether `anirban-stu` is the teammate** was asked of Dhruv and never answered in the transcripts **(unverified)**.
- **The fresh-node vLLM SIGKILLs (2026-11-13):** root cause unknown.
- **Docker deletions of 2026-11-21:** the first draft said approval was "not given". Corrected (§9.4): Dhruv's 02:57 message approved deletions. The ~43 OpenHands agent-server containers and images on ip-10-0-150-127 were removed. The old RL images on ip-10-0-232-187 were blocked by the tool's safety classifier and never deleted. The ponyc grading containers were removed only at ~12:40.
- **Project end:** jobs 106952 (ip-10-0-232-187), 114156 (ip-10-0-150-127) and 118523 (ip-10-0-129-167, taken late by the keeper) were cancelled at ~12:38–12:45 UTC on 2026-11-21, after Dhruv's "Release any nodes because we wont be requiring any GPU compute anymore". keeper2.sh and kl_track.py were stopped and the queue halted (confirmed by the orchestrating session).

### E.2 Corrections made after examiner round 1 (verified against the sources)
| # | First draft said | Verified fact | Source |
|---|---|---|---|
| 1 | The teacher term "did not work" | It was active in every RL v7 update (opd_tokens 0.16–1.15M), so it is part of the recipe that worked; its effect is unmeasured. In RL v8 it timed out (0 tokens) | `rl-v7/update_*/learner.json`, `rl-v8/update_*/learner.json` |
| 2 | The loop gate produced "almost all of the gain" | The penalty acted in updates 0–7 only; there was no ablation. Credit goes to the recipe as a whole | same |
| 3 | Rollouts "exactly as at evaluation" | 1 h cap per rollout from update 4 (capped runs dropped as crashes); 48k training window | `configs/rl_v7.json` |
| 4 | RL v2–v3 used a 100-step limit | Only RL v2; RL v3 used adaptive 150→250 | `configs/rl_v3.json` |
| 5 | "25 updates" / "5 steps" | `kept/update_25` = 26 steps; v8 u5 = +6; final = 32 | `history.jsonl` (`policy` field) |
| 6 | "Always submits a patch" | Empty patches 3/500, 5/300, 32/293 | run summaries |
| 19 | Python validation grader-checked on 43/44 | The checked tasks were 48 RL v1 training tasks; no Python validation task was checked | `task_checks_v*.jsonl` |
| 22 | Power estimate dated 11-02 | First in the 11-11 avenues note (11-02 said only "~6 points detectable"); 3+3 total = 2 more base runs | research note |
| 27 | SFT v2 step-limit 75 vs 76 | 75/149 partial, 76/150 final | log |
| 36 | RL v1 pool ~40–90 | 40 tasks (pandas 25, dask 15) | `runs/rl_tasks.txt` |
| 45 | Held-out set "committed" | Frozen in a file at 10:20 UTC 11-20, untracked in git | `git status`, mtime |
| 46 | Deletion approval "not given" | Given at 02:57 (see above) | transcript, orchestrator |
| 49 | Lesson 4 sizes and "1.3×" | Corrected sizes; 1.3× is a hypothesis; RFT lost without looping | §6 |

### E.3 Where the examiner was wrong or imprecise
- **#34 (kernels):** the 8 "falling back" warnings in RL v8 updates 4–5 are for `causal_conv1d_fn`, not `chunk_gated_delta_rule`. Updates 4–5 did use fla linear-attention kernels; their learner time of 201–239 s against ~1,500 s confirms it. Only update 3 (16 warnings) had both fallbacks.
- **#46 (containers):** the 43 containers removed on ip-10-0-150-127 after the 02:57 approval were OpenHands agent-server containers. They are **distinct** from the ~43 orphaned ponyc grading containers reported at 05:39. The similar counts are a coincidence.
- **#35 (test-touching patches):** the counts (7, 7, 8, 1, 4) are right. One of the resolved cases is legitimate, because the SWE-smith bug was injected in a spec file, and three are image tasks whose grader restores test files. Only one remains unverified.
- **#8 (unscrubbed test images):** correct as stated. Note that base and trained models were exposed equally, and RL could not learn the exploit from training images.
- **#14:** correct for `rl_v8_stage2.json`. For `rl_v10.json`, the T 0.6 history of updates 0–2 is recorded in the config's own `_comment`, so the record exists, though the values are misleading.

### E.4 Round-2 changes
- Test image digests verified identical across runs #1, #2 and #5 (800/800).
- §1.4 table repaired; §1.5 bullets regrouped; §8.5/§8.6 order fixed.
- Loop-gate firing corrected: 1 run in update 14, none in 15–34. Teacher token range unified at 0.16–1.15M.
- Update 25's full Python validation recounted: 237 graded runs, 80 graded tasks, paired +5.0 (0.0 to +10.0). The original message said +4.9 (+0.4 to +10.3) on "81" tasks.
- Grader-restoration wording narrowed to files in the hidden test patch (examiner's #35 caveat accepted).
- "No training tasks" changed to "essentially none" (one Ruby task, one C++ task).
- §11.2 gains the missing limitations, including why future-history reads on the test suites were deliberately not measured.

### E.5 Post-course changes (2026-11-24 → 11-25; no new runs)
- §12.7 added: token cost per task for test runs #1 and #5–#7, with Qwen3.8-27B traces for comparison.
- §11.4 gains lessons 6 (validation must measure the reward being trained) and 7 (test-level partial credit traded full solves for partial ones); the old lessons 6–9 are now 8–11. Pointers added in §0, §0.4, §7.10, §7.11, §11.1 and §11.2. §0's main lessons now name their §11.4 numbers.
- RL v2 arm B corrected: it trained one update before it was parked (§7.3, §7.1), not none as lesson 7 first said.
- §10 and §11.1 now lead with the best-vs-best gain (final at T 0.6 vs base at T 1.0: +4.4 / +3.3), matching the correction at the top of §0. The +21.8 / +22.3 against base at T 0.6 stays, labelled as such.
- §7.10 gains the full-vs-partial-fix table for RL v8, RL v9 and RL v10, controlled for task mix (`evals/partial_credit_outcomes.py`). It supports the rise in partial fixes under partial credit, but finds most of the raw fall in full solves (81 → 32) is task mix. Lesson 7, §0 lesson 3 and the RL v9 row in §0.4 are qualified to match.
- Appendix C extended through 2026-11-25.

