# RL (and SFT+RL) for SWE agents: survey and comparison with our recipe (2026-11-22)

Web research only. No cluster jobs, no git. Written by a research agent on 2026-11-22.

**How sure each number is**
- **[V]**: read on the primary source (arXiv abstract or HTML, official blog, or paper PDF) in this session.
- **[V-abs]**: from the abstract only. The body wasn't readable or wasn't read.
- **[P]**: from our earlier note `research_notes/small_qwen_swe_rl_survey_2026-11-19.md`, which read these papers in full. Not re-checked today.
- **[T]**: from a third-party summary (alphaXiv overview, search snippet). Not confirmed on the primary source.
- **n/r**: not reported in what was read. That means either the paper doesn't give it, or it sits in a section the fetch didn't reach. Those cases are noted.

Scores are SWE-bench Verified pass@1 (%) unless marked otherwise. "TTS" means test-time scaling: best-of-N, verifiers, or reranking.

---

## 0. Our row, taken from `results/PROJECT_REPORT.md` §0 and §0.1

| Item | Value | Report section |
|---|---|---|
| Base | Qwen3.5-4B @ `851bf6e` | §0.1 |
| SFT | None in the final model. RL starts from base. Four teacher-trace SFT attempts and RFT v1 all lost to base | §0 "What did not work" |
| Algorithm | On-policy policy gradient with a leave-one-out mean baseline, no std normalization, token-mean loss, **one Adam step per update**, LR 1e-6 constant, no KL. From update 6, groups with a single reward value are dropped. Plus a loop gate (4 identical commands give reward 0, a cut, and −1.0 weight on the loop tokens) and an OPD term from Qwen3.6-27B at 0.25, clipped ±3, on failed runs only | §0.1 |
| Updates | **32 optimizer steps**: RL v7 u0–25 (26) plus RL v8 u0–5 (6). The brief said "~31". The report counts 32 | §0 |
| Batch | **16 tasks × 8 rollouts = 128 rollouts per update.** Exceptions: v7 u8 had 56 rollouts, and v7 u25 had 80 rollouts giving 43 examples | §0.1 |
| Trajectories seen | Nominally 32 × 128 = **~4,100 rollouts**. The actual count is a little lower because of crashes, dropped 1 h-capped runs, and short updates. From u6, all-same-reward groups were dropped from training, so fewer trajectories got gradient | computed |
| Max tokens / turns | Rollouts get **250 steps** at T 0.6 / top-p 0.95 / top-k 20, with a 1 h cap from v7 u4. **The trainer sees the first 48k tokens of each segment.** Evaluation allows a 262k context | §0, §0.1 |
| Training data | **v7 pool: 306 tasks.** R2E-Gym 225 (base solved 1–2 of 2), SWE-rebench 2, SWE-smith Java/Go 79. Fixes touch about 1.5 files. The 173 hard R2E tasks entered only at u29, after u25. **v8 pool: 146 → 190 tasks** that u25 solves sometimes: Python 95 (R2E), Rust 33, JS 28, Java 21, Go 10, TS 3. Checked against the instance and repo exclusion list | §0.1, §7.8.2, §7.9 |
| Harness | EvalScope `swe_bench_toolcall`, bash only, 250 steps. Base and trained run in the same harness | §0 |
| Result | Verified 32.8 → **54.6 (+21.8**, CI +17.4 to +26.2). Multilingual 15.3 → **37.7 (+22.3**, CI +17.0 to +27.7). Held-out (Multi-SWE-bench 213 + SWE-bench Pro 80) 6.5 → 13.3 (+6.8). Single run, pass@1, no TTS | §0 |
| Compute | About 600–900 H100-hours held. Updates were synchronous and took 45–80 min each | §2 (lines ~409–410) |

**Corrections to the brief:**
1. The final model's RL pool was **R2E-Gym, SWE-smith Java/Go and SWE-rebench**. SWE-Gym was not in it: SWE-Gym repos supply our Python *validation* set. The image-based multilingual tasks (Rust/JS/TS/Java/Go) were in RL v8's stage-2 pool.
2. The v7 pool filter was "base solved 1–2 of 2" for R2E. It wasn't "1–3 of 4".
3. The step count is 32, not 31.
4. The report itself says the OPD teacher **timed out in every RL v8 update**, so RL v8 was outcome-only in effect.

---

## 1. Papers, one by one

### Small models (≤14B)

**FrogNano** (arXiv 2609.07925, "Training a 4B Coding Agent via Online Task Synthesis") [V]
1. Base: Qwen3.5-4B.
2. Data: synthetic tasks generated online ("TaskPilot") from real repo snapshots (SWE-rebench / Scale-SWE).
   - About 1,500 environments, about 300 new tasks per iteration.
   - Each round is calibrated to the current policy: iterations 1–4 target a 0.5 solve rate, and iteration 5 targets 0 < p ≤ 0.5.
   - Mostly Python. Decontamination wasn't in the part read.
3. RL only, no SFT.
4. Algorithm: DPPO with group-relative advantage, asynchronous, no KL, no entropy bonus, and a log-length penalty on successful runs only.
   - **5 rounds × 200 updates ≈ 1,000 updates.**
   - **32 tasks × 8 rollouts = 256 per update**, so about 256k trajectories in total (computed).
   - Evaluation runs at 150 steps / 131k. Training ran at 75 turns / 64k for iterations 1–4, then 150 / 131k [P, App. A.1].
5. Results, own 5-tool harness "Leaf": 39.4 at the start of TaskPilot → **61.5**. mini-SWE-agent: 43.8 → 56.4 (+12.6). Pro 37.6. Base and trained used the same harness.
   - **Harness sensitivity:** base Qwen3.5-4B scores 8.3 under R2E-Gym against 37.2 under Leaf (§1–2).
6. TTS: a verifier tournament reaches 62.8. The 61.5 headline is pass@1.

**Arctic-SWE** (arXiv 2610.24914) [V]
1. Base: Qwen3.5-4B and 9B.
2. Data:
   - "Foundation" run: raw R2E-Gym, 3,606 tasks.
   - Curated run: 7,500 tasks from 21,099 candidates (R2E-Gym, SWE-rebench V2, Scale-SWE). The curation used an LLM judge, rewrote 1,233 issues, and strengthened 4,909 loose test suites.
   - An overfit testbed used 160 tasks base solved at least 1 of 4 times.
   - Decontaminated against Verified (App. F.5).
   - The paper doesn't use a pass-rate filter for the main runs.
3. RL only.
4. Algorithm: CISPO, with importance-sampling (IS) weights capped at 2, IcePop masking, no KL, no length penalty, and a gated reward.
   - **The curated runs use 16 prompts × 8 rollouts, the same batch as ours.** The overfit runs used 32 × 5.
   - The 4B curated run peaked at **step 250** (64.2). The R2E-only run peaked at update 340 (62.0) and sat around 60 from update 200 to 440. The 9B peaked at step 550.
   - Limits: 100 turns, 131k total, 32k per response.
   - About 32k trajectories to the 4B peak (computed from 128 × 250).
5. Results, mini-SWE-agent-plus (bash + str_replace edit), same harness for base and trained, pass@1 averaged over 4 runs on 483 problems:
   - 4B: 47.4 → 62.0 (R2E-only) → **65.0** (curated), a gain of +17.6.
   - 9B: 56.2 → 65.7.
   - Pro-v1: 4B 25.0 → 38.3, 9B 31.9 → 39.6.
   - **Caveat:** the Verified subset was also used for checkpoint selection (§2, §6). The 4B fell 8.6 points after its peak [P].
6. No TTS in the headline.

**OPRD: On-Policy Reminder Distillation** (arXiv 2610.21496) [V]
1. Base: Qwen3.5-4B (and 9B).
2. Data:
   - Coding SFT: 8,000 verified trajectories (SWE-rebench V2 7,262; Multi-SWE-RL 738).
   - IF SFT: 2,000 examples.
   - OPRD pool: 4,000 tasks (3,630 + 370), in 10 languages.
   - The paper doesn't describe a difficulty filter.
3. SFT first.
   - Coding SFT alone: +3.2 Verified, +3.4 Multilingual, +1.4 Pro.
   - Adding IF SFT: +5.4 / +7.0 / +2.5 over base.
4. Method: on-policy distillation, with **no RL reward and no GRPO baseline**.
   - The teacher is a periodically refreshed copy of the student, conditioned on reminders from test diagnostics. It gives reverse-KL supervision on **failed rollouts**, and successful rollouts are used for self-imitation.
   - Global batch 32 for 3 epochs, and the paper doesn't say whether that counts tasks. If it does, that's about 375 steps (inferred, unverified).
   - Rollouts per task: n/r. Limits: 200 turns, 131k training, 262k inference.
5. Results, Claude Code scaffold, same harness for base and trained:

   | | Verified | Pro | Multilingual |
   |---|---|---|---|
   | Base | 50.4 | 24.2 | 35.3 |
   | Full pipeline | **61.2** | **30.5** | **52.0** |
   | Gain | +10.8 | +6.3 | +16.7 |

   - OPRD over the SFT stages: +5.4 / +3.8 / +9.7.
   - Table 2's column order was inferred from row averages, so treat Pro and Multilingual as likely but not certain.
6. No TTS. Temperature 1.0, top-p 0.95.
- *Relevance:* this is the closest published analogue to our teacher-on-failed-runs term. Their teacher is the student plus privileged hints, not a larger model.

**SWE-Master** (arXiv 2602.03411) [V]
1. Base: Qwen3-4B-Instruct-2507 and Qwen2.5-Coder-32B.
2. SFT on "~60K instances" from SWE-Gym, SWE-rebench, R2E-Gym and SWE-smith. Table 1's final trajectories sum to about 12.6k, which is inconsistent with that figure. The RL data has the same distribution, with size n/r. Decontamination: not seen. The paper restricts `git log` / `git show`.
3. SFT first.
   - 4B: SFT 27.6, base n/r.
   - 32B: base 6.2 (OpenHands) → SFT 57.8.
4. Algorithm: a GRPO variant with leave-one-out advantage, no std normalization, fixed-constant length normalization, clip-higher, and no KL.
   - **32 problems × 4 rollouts**, T 1.0.
   - Limits: 150 turns, 108k, 5,400 s.
   - RL steps: n/r in the part read.
5. RL gain: 4B 27.6 → **33.4 (+5.8)**, 32B 57.8 → 61.4 (+3.6). Harness: R2E-Gym (OpenHands-derived).
6. 32B with TTS@8: 70.8. The headline 61.4 is pass@1.

**ProRL Agent** (arXiv 2603.18815, NVIDIA, Table 2) [V]
1. Bases: Qwen3-4B-Instruct-2507, Qwen3-8B and Qwen3-14B.
2. Data: **293 SWE-Gym instances**, the same subset as SkyRL-v0, with tasks of 0% or 100% resolve dropped.
3. RL only.
4. Algorithm: DAPO, batch 32 with mini-batch 8, **8 rollouts**, KL 1e-4, LR 1e-6, on 32 H100s. Steps n/r, and turns and scaffold n/r.
5. Results (reproduced base → RL):
   - 4B: 14.8 → **21.2 (+6.4)**
   - 8B: 9.6 → 18.0 (+8.4)
   - 14B: 15.4 → 23.6 (+8.2)
6. No TTS.

**SkyRL-v0** (Berkeley Sky Lab blog, sky.cs.berkeley.edu/project/skyrl) [V for scores; the rest n/r]
1. Bases: OpenHands-7B-Agent, Qwen3-8B (no thinking) and Qwen3-14B (thinking).
2. About 300 SWE-Gym tasks. ProRL says the subset has 293.
3. RL only. The algorithm, steps, batch and turns weren't on the page read. The Notion blog wouldn't render. The repo says it's built on VeRL + OpenHands.
4. n/r.
5. Results:
   - 7B: 11.0 → 14.6 (+3.6)
   - 8B: 3.6 → 9.4 (+5.8)
   - 14B: 18.0 → 21.6 (+3.6), trained for 20 h on 8×H200 [T: search snippet of the repo]
   - Harness: OpenHands.
6. No TTS.

**Dockerless** (arXiv 2606.28436) [V]
1. Base: Qwen3.5-9B.
2. SFT data: 4k trajectories from a 16k environment-free pool. RL tasks come from SWE-rebench-v2, with languages n/r.
3. SFT first: 59.6 → 60.6 Verified, 41.3 → 47.7 Multilingual, 32.3 → 35.3 Pro.
4. Algorithm: GRPO with an **execution-free verifier reward**.
   - **50 steps, batch 64, G = 8**, so about 25.6k trajectories (computed).
   - Harness: OpenHands, 150 turns.
5. RL results: Verified 62.0 (+2.4 over base), Multilingual 50.0 (+8.7), Pro 35.2 (+2.9). The execution-reward RL control scored 62.4 / 51.3 / 35.7.
6. No TTS.

**SWE-Dev** (arXiv 2506.07636) [V]
- Bases: Qwen2.5-Coder-7B/32B-Instruct.
- Data: 38k instances from 4,413 repos, with about 2.3k correct trajectories from DeepSeek-V3.
- Method: rejection-sampling FT. KTO and OREO offline RL gave "marginal" gains.
- Results: OpenHands, 30 iterations: **7B 23.4, 32B 36.6**. Absolute base scores weren't given, only relative gains.

**SWE-Protégé, SWE-TRACE, SWE-Lego, Klear-AgentForge** [P only; not re-verified]
- SWE-TRACE (Qwen3-4B): SFT 37.8, execution-only RL 36.2 (−1.6), rubric process-reward RL 38.9.
- SWE-Protégé (Qwen2.5-Coder-7B): SFT plus RL with a loop penalty, 42.4 with expert calls.
- SWE-Lego 8B: 42.2 from SFT only.
- Klear 8B: about 38–39.

### Larger open models (32B–72B) with published recipes

**DeepSWE** (Together/Agentica blog) [V]
1. Base: Qwen3-32B.
2. Data: 4.5k R2E-Gym subset, with repos overlapping Verified (e.g. sympy) removed.
3. RL only. SFT cold-start on Claude traces "did not improve after 100 iterations" of RL.
4. Algorithm: GRPO++ (clip-high, no KL, no std normalization, Dr.GRPO length normalization, LOO advantage, compact filtering of max-context, max-step and timeout runs, no entropy).
   - **64 tasks × 8 rollouts = 512 per step.**
   - **200 steps** shown in the validation curve. The total wasn't stated explicitly.
   - Evaluation at 64k / 100 steps. About 102k trajectories (computed). Ran on 64 H100s for 6 days.
5. Results, R2E-Gym 4-tool scaffold: about 23 (start of RL curve) → **42.2** pass@1, averaged over 16 runs (+~19).
6. Hybrid TTS: 59.0 at K = 16. Pass@16 is 71.0.

**SA-SWE / SkyRL-Agent** (arXiv 2511.16108) [V]
1. Base: Qwen3-32B.
2. Data: about 4.5k R2E-Gym instances, with no difficulty filter described.
3. RL only.
4. Algorithm: fully on-policy, LOO advantage, no std or length normalization, no KL or entropy, LR 1e-6.
   - **Batch 64, 8 rollouts.**
   - **Final checkpoint at step 125**, so about 64k trajectories (computed).
   - Training limits: 32k context, 50 turns. Runs that hit those limits are masked.
   - Ran on 2×8 H100s, 4,601 H100-hours (Table 2).
5. Results: 24.4 → **39.4 (+15.0)**. Training used AST-search tools and hints. **Evaluation used a ReAct loop with bash + file editor at 40k / 100 steps.** Base was evaluated in the same eval harness.
6. No TTS.

**Nebius: "Training long-context, multi-turn SWE agents with RL"** (arXiv 2508.03501) [V]
1. Base: Qwen2.5-72B-Instruct.
2. Data: SWE-rebench, 21,336 → **7,249 tasks**. Filters: ≤7 files, <500 lines, LLM quality score, flaky tests over 50 runs, and the May/June splits held out.
   - **Stage 2 keeps tasks that are neither ≥2/3 solved nor never solved: 2,028.**
   - Verified-50 is used for intermediate evaluation, which counts as selection on test.
3. RFT first: 6,548 trajectories, error turns masked, 50 steps. Verified 11.4 → **20.5 (+9.1)**.
4. Algorithm: DAPO (clip-higher 0.2/0.3, then 0.2/0.26; dynamic sampling; soft overlong penalty; token-level loss) plus a length penalty beyond 10 steps. **G = 10.**
   - Stage 1: 300 problems per iteration, batch 128, 65k, 40 turns.
   - Stage 2: 100 problems per iteration, batch 256, 131k, 80 turns.
   - Synchronous. **">100 iterations"** in total, with the split between stages n/r.
   - Order of 10^5 trajectories (stage 1 alone is 3,000 rollouts per iteration).
   - Ran on 16 × 8 H200s.
5. Results: Stage-1 RL 35.7 (+15.2), stage-2 RL **39.0 (+3.3)**, total +27.6 over base. SWE-rebench May: 14.5 → 35.0. SWE-agent-style harness, the same for every stage.
6. Pass@10 is 58.4. The headline is pass@1 averaged over 10 runs.

**SWE-RL** (Meta, arXiv 2502.18449) [V for base, data and 41.0; T for steps and batch]
1. Base: Llama-3.3-70B-Instruct.
2. Data: 273k PR seeds from about 11M raw PRs. This is single-turn patch generation from real GitHub history.
3. RL directly from Instruct. The SFT baseline is a separate model: 36.2 against RL's 41.0.
4. Algorithm: GRPO with a **patch-similarity reward (difflib), not execution**.
   - **1,600 steps, 32 problems × 16 rollouts = 512, 16k context**, so about 819k single-turn samples [T: alphaXiv summary of the paper].
   - Ran on 512 H100s for about 32 h [T].
5. Results: **41.0** with Agentless Mini, which is a pipeline, not an agent. The base's end-to-end score isn't reported. On oracle-file repair, greedy: Instruct 5.4 → RL 34.8 [T].
6. **The 41.0 is after TTS**: 500 repair samples, reranked with the top 30 reproduction tests [T]. With 40 samples it's 33.6 [T].

**Kimi-Dev** (arXiv 2509.23045) [V]
1. Base: Qwen2.5-72B-Base.
2. About 150B tokens of mid-training with Verified repos excluded, then SFT on R1 long-CoT data.
3. Agentless RL used a Kimi k1.5 REINFORCE-style method with a mean-reward baseline and 0/1 reward.
   - 1,024 problems from SWE-Gym + SWE-bench-extra, 10 rollouts, 64k.
   - Curriculum: add 500 harder prompts every 100 steps.
   - Total steps and batch size: n/r in the part read.
4. Results:
   - Agentless: **48.0 at 1×1 → 60.4 with 40 patches × 40 tests (TTS)**.
   - SWE-Agent adaptation: SFT on 5,016 SWE-smith Claude-3.7 trajectories gives **48.6 pass@1**, from SFT only.
   - An agent-mode RL comparison (300 steps, batch 256) is used as an ablation only.

**SWE-Swiss** (Findings of ACL 2026; Qwen2.5-32B-Instruct) [V-abs / T]
- Multi-task SFT followed by two-stage RL, using the Agentless scaffold.
- 58.0 with TTS, 60.2 with "heavy" TTS. The pass@1, SFT size and RL hyperparameters couldn't be read: the PDF wouldn't extract and the Notion page wouldn't render.
- SA-SWE notes that Agentless-trained models transfer poorly to ReAct.

**Agent-RLVR** (arXiv 2506.11425) [V]
- Base: Qwen2.5-72B-Instruct.
- Data: 817 environments (593 SWE-Gym + 219 own).
- Method: SFT on 20% of positives, then **offline DPO** with Claude-written guidance during training. 16 samples per problem.
- Results, simplified Agentless: 9.4 → 22.4 (RFT baseline 20.8). With a best-of-32 reward model: 27.8.

**CWM** (Meta, arXiv 2510.02387) [V]
1. Base: CWM, 32B dense, trained from scratch, with 8T pretraining + 5T mid-training tokens.
2. SWE RL data: **12.6k instances** (6.9k primary + 5.7k secondary).
   - Instances with pass@1 > 95% are dropped. Instances with zero pass@1 go to a secondary set that gives tests as hints early on.
   - Sources: own images, SWE-Gym, R2E-Gym.
   - **Decontaminated against Verified at repo level.**
3. 100B tokens of SFT. Self-bootstrapped SFT went 30 → 37 → 43 pass@1.
4. Algorithm: asynchronous multi-turn GRPO variant (returns, no σ or length normalization, no KL, clip 0.2/0.25, skips zero-advantage runs and staleness > 100). **G = 8.**
   - Batches of 8.4M → 16.8M tokens.
   - **Over 14k gradient steps** in joint multi-domain RL, run on 2,560–4,608 GPUs.
   - Limits: 128 turns, 131k.
5. Results: **53.9 pass@1** in its own bash-centred harness with edit/create/submit plugins. Bash-only at 128 turns: 42.1. mini-SWE-agent: 37.6. OpenHands: 36.0–42.6.
6. Best@16 TTS: 65.8.

**SFT-only data papers.** These are reference points for "what SFT alone buys":
- **SWE-Gym** (2412.21139) [V]: Qwen2.5-Coder-32B, 491 trajectories. Verified 7.0 → 20.6, Lite 3.0 → 15.3, OpenHands. Best-of-16 verifier: 32.0. On-policy RFT in OpenHands *lowered* performance. Its 11 repos are disjoint from SWE-bench.
- **SWE-smith** (2504.21798) [V]: Qwen2.5-Coder-32B, 5,016 trajectories, SWE-agent, **40.2**. 7B: 15.2. All 12 SWE-bench repos are excluded.
- **R2E-Gym** (2504.07164) [V]: Qwen2.5-Coder, 3,321 trajectories. Base 1.8 / 4.0 / 7.0 → 19.0 / 26.8 / **34.4** for 7B / 14B / 32B. Hybrid best@26: 51.0. The subset drops repos overlapping SWE-bench.
- **Skywork-SWE** (2506.19290) [V-abs]: Qwen2.5-Coder-32B, 8k+ trajectories, 10,169 tasks from 2,531 repos, OpenHands. 38.0, or 47.0 with TTS. Base n/r.
- **SWE-Mirror** (2509.08724) [V-abs]: Qwen2.5-Coder-7B/32B, 60,671 tasks across 40 repos and 4 languages, 12k+ trajectories, OpenHands. Gains of "+21.8% (7B), +46.0% (32B)", not stated as relative or absolute. The HTML wasn't available.
- **OpenHands LM 32B** (blog) [V]: Qwen2.5-Coder-32B-Instruct, rejection-sampling fine-tuning, 37.2 in OpenHands.

### Frontier and industry reports (agentic RL sections are thin)
- **Qwen3-Coder-480B-A35B** (blog) [V]: "Agent RL" with 20,000 parallel environments. SOTA "without test-time scaling", with no exact number on the page read. Data, steps and scaffold n/r.
- **GLM-4.5** (2508.06471) [V]: GRPO without KL, group mean baseline, outcome reward, and a zero reward with a halt on bad tool format. Data size n/r and no decontamination described. OpenHands v0.34, 100 iterations, 128k: **64.2**. GLM-4.5-Air (106B MoE): 57.6.
- **MiniMax-M1** (2506.13585) [V]: CISPO, with "several thousand" SWE RL samples in sandboxes. Modified Agentless scaffold: **56.0** (80k). Steps and batch n/r.
- **Devstral** (Mistral blog) [V]: 46.8 in OpenHands. The blog gives no training details. The 24B / Mistral-Small-3.1 base comes from the model card and was recalled, not re-checked.
- **Orchard-SWE** (2605.15040) [V-abs]: Qwen3.5-35B-A3B with SFT, OPD, rubric process reward and RL. 69.7, or 73.0 with value-model reranking.
- **DeepSeek-V3.1/V3.2, Kimi-K2:** not checked this session.

---

## 2. Comparison table

V = Verified, ML = Multilingual. "Traj." = total training trajectories, computed as batch × rollouts × steps where all three are known.

| Work | Base (size) | SFT first? (gain) | RL algo | Steps | Tasks × rollouts per step | Traj. | Max ctx / turns (train) | Train data | Harness (same for base?) | Base → final, pass@1 | RL-stage gain | TTS headline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Ours (RL v7 u25 + v8 u5)** | Qwen3.5-4B | No | LOO PG, 1 step, + loop gate, + OPD 0.25 on failures | **32** | **16 × 8** | **~4.1k** | 48k trained / 250 steps | 306 (R2E 225, smith Java/Go 79, rebench 2), base 1–2/2 solved; then 190 mixed for u25 | EvalScope bash-only (yes) | V 32.8 → **54.6**; ML 15.3 → **37.7**; held-out 6.5 → 13.3 | same (+21.8 / +22.3) | none |
| FrogNano | Qwen3.5-4B | No | DPPO async | ~1,000 | 32 × 8 | ~256k | 64k/75 → 131k/150 | ~1.5k envs, synthetic, solve-rate 0.5 targeted, Python-heavy | Leaf (yes); mini-SWE-agent | V 39.4 → 61.5 (Leaf); 43.8 → 56.4 (mini) | same | 62.8 tournament (separate) |
| Arctic-SWE 4B | Qwen3.5-4B | No | CISPO async | 250 (peak) | 16 × 8 (curated) | ~32k to peak | 131k / 100 | 7.5k curated (R2E + rebench V2 + Scale-SWE), decontaminated | mini-SWE-agent-plus (yes) | V 47.4 → 65.0; Pro-v1 25.0 → 38.3 | same | none |
| OPRD | Qwen3.5-4B | Yes, 8k + 2k (+5.4 V / +7.0 ML) | OPD (no reward RL) | n/r (~375 if batch = tasks) | 32 × n/r | n/r | 131k / 200 | 4k tasks, 10 languages | Claude Code (yes) | V 50.4 → 61.2; ML 35.3 → 52.0; Pro 24.2 → 30.5 | +5.4 V / +9.7 ML | none |
| SWE-Master 4B | Qwen3-4B-Inst-2507 | Yes, ~60k inst. (base n/r → 27.6) | GRPO (LOO, clip-high) | n/r | 32 × 4 | n/r | 108k / 150 | SWE-Gym, rebench, R2E, smith | R2E-Gym | V ? → 33.4 | +5.8 | none (32B: TTS@8 70.8) |
| ProRL Agent 4B | Qwen3-4B-Inst-2507 | No | DAPO | n/r | 32 × 8 | n/r | n/r | 293 SWE-Gym, 0/100% dropped | n/r (yes, reproduced) | V 14.8 → 21.2 | same | none |
| SkyRL-v0 8B / 14B | Qwen3-8B / 14B | No | n/r | n/r | n/r | n/r | n/r | ~300 SWE-Gym | OpenHands | 3.6 → 9.4; 18.0 → 21.6 | same | none |
| Dockerless 9B | Qwen3.5-9B | Yes, 4k (+1.0 V / +6.4 ML) | GRPO, verifier reward | 50 | 64 × 8 | ~25.6k | n/r / 150 | SWE-rebench-v2 | OpenHands (yes) | V 59.6 → 62.0; ML 41.3 → 50.0 | +1.4 V / +2.3 ML | none |
| Arctic-SWE 9B | Qwen3.5-9B | No | CISPO | 550 (peak) | 16 × 8 | ~70k | 131k / 100 | 7.5k curated | mini-SWE-agent-plus (yes) | V 56.2 → 65.7 | same | none |
| DeepSWE | Qwen3-32B | No | GRPO++ | 200 | 64 × 8 | ~102k | n/r (eval 64k / 100) | 4.5k R2E, Verified repos removed | R2E-Gym (yes) | V ~23 → 42.2 | same | 59.0 hybrid@16 |
| SA-SWE-32B | Qwen3-32B | No | on-policy LOO | 125 | 64 × 8 | ~64k | 32k / 50 | ~4.5k R2E | bash + editor ReAct (yes) | V 24.4 → 39.4 | same | none |
| Nebius | Qwen2.5-72B-Inst | RFT 6.5k traj. (+9.1) | DAPO | >100 iterations | 300 then 100 problems × 10 | ~10^5 | 65k/40 → 131k/80 | 7,249 → 2,028 mixed, SWE-rebench | SWE-agent-like (yes) | V 11.4 → 39.0 | +18.5 | none (pass@10 58.4) |
| SWE-RL | Llama-3.3-70B-Inst | No (SFT baseline 36.2) | GRPO, similarity reward | 1,600 [T] | 32 × 16 [T] | ~819k single-turn [T] | 16k, single turn | 273k real PRs | Agentless Mini pipeline | V n/r → 41.0 | n/r | **yes**: 500 samples + reranking |
| Kimi-Dev | Qwen2.5-72B-Base | Mid-train 150B + SFT | k1.5 PG (agentless) | n/r | n/r × 10 | n/r | 64k | 1,024 → +500 per 100 steps | Agentless; SWE-Agent (SFT) | 48.0 (1×1) / 60.4 (TTS); agent 48.6 | n/r | **yes** 40 × 40 |
| CWM | CWM 32B | Yes, 100B tokens (~43 after bootstrap) | async GRPO variant | >14k (joint) | token-batched, G = 8 | huge | 131k / 128 | 12.6k, pass@1 > 95% dropped, repo-decontaminated | own harness | 53.9 (bash-only 42.1) | n/r | 65.8 best@16 (separate) |
| Agent-RLVR | Qwen2.5-72B-Inst | Yes (RFT 20.8) | offline DPO + guidance | n/r | n/r × 16 | n/r | n/r | 817 envs | Agentless-lite | V 9.4 → 22.4 | +1.6 over RFT | 27.8 bo32 (separate) |
| GLM-4.5 | 355B MoE | Yes | GRPO no-KL | n/r | n/r | n/r | n/r | n/r | OpenHands 0.34 | 64.2 | n/r | none stated |
| MiniMax-M1 | 456B MoE | Yes | CISPO | n/r | n/r | n/r | n/r | "several thousand" | Agentless (modified) | 56.0 | n/r | n/r |

---

## 3. Analysis

**Is 32 updates × 128 rollouts small? Yes, by one to two orders of magnitude.**
- Every published multi-turn SWE RL run we could size trained for **125–1,000+ optimizer steps**:

  | Run | Steps | Trajectories |
  |---|---|---|
  | SA-SWE | 125 | ~64k |
  | DeepSWE | 200 | ~102k |
  | Arctic 4B, to peak | 250 | ~32k |
  | FrogNano | ~1,000 | ~256k |
  | Nebius | >100 iterations | ~10^5 |

  The one smaller run is Dockerless: 50 steps, about 26k, starting from SFT.
- Our ~4.1k trajectories are about **8× fewer than Arctic-4B at its peak with the same 16 × 8 batch**, about 15–25× fewer than SA-SWE and DeepSWE, and about 60× fewer than FrogNano.
- Per step we also do less. We take one Adam step per update with no minibatching. Arctic and FrogNano are asynchronous and PPO-style, CWM takes token-budgeted steps, and Nebius uses one epoch over larger batches.
- Our unique task count (306 + 190 ≈ 500) is also small next to 3.6k–7.5k (Arctic, DeepSWE, SA-SWE, Nebius). It is comparable to SkyRL and ProRL (~300).

**How does +22 points compare at similar size? It is among the largest base → final gains reported, but it comes from the lowest base.**
- Qwen3.5-4B in other papers:

  | Work | Base | Final | Gain | Steps |
  |---|---|---|---|---|
  | FrogNano | 39.4 | 61.5 | +22.1 | ~1,000 |
  | Arctic | 47.4 | 65.0 | +17.6 | 250 |
  | OPRD | 50.4 | 61.2 | +10.8 | SFT + OPD |
  | **Ours** | **32.8** | **54.6** | **+21.8** | **32** |

- Older 4B/8B/14B RL papers on Qwen3 report +4 to +8 (SkyRL, ProRL, SWE-Master's RL stage).
- On Multilingual, our +22.3 is larger than any other reported RL gain. OPRD reports +16.7 total and Dockerless +8.7. Few papers report Multilingual at all.
- **Absolute level:** our final 54.6 sits below the other Qwen3.5-4B results (61–65). Harnesses differ, so neither number ranks the other.
- **Our gain is mostly behavioural**, per PROJECT_REPORT §0 and §11.1. Empty patches fell from 124 to 3 on Verified, because the base model loops in a bash-only harness at T 0.6.
  - Arctic and FrogNano started from harnesses where base Qwen3.5-4B already scores 37–47. A dedicated edit tool and a 100–150-turn cap give it less room to loop.
  - So a large part of our "gain" is the fix for a failure mode that is specific to our harness. That makes it quick to learn, which fits 32 steps being enough. The same failure mode is much smaller in their setups.
  - Our held-out gain (+6.8 on Multi-SWE-bench / Pro) and ProMax (+1.8, not significant) are closer to the capability gains small-model RL typically reports.

**Caveats that make the comparisons unfair**
1. **Harness dominates small-model scores.** Qwen3.5-4B base scores:
   - FrogNano: 8.3 (R2E-Gym) vs 37.2 (Leaf) vs 43.8 (mini-SWE-agent).
   - Arctic: 47.4 (mini-SWE-agent-plus).
   - OPRD: 50.4 (Claude Code).
   - Ours: 32.8 (EvalScope bash-only).
   - CWM shows the same effect at 32B: bash-only 42.1 vs 53.9 in its own harness.

   Only **within-paper base → trained gains under one harness** are comparable, and even those depend on how much headroom the base harness leaves.
2. **Test-time scaling.** SWE-RL's 41.0 (500 samples + reranking) and Kimi-Dev's 60.4 (40 × 40) are TTS numbers. DeepSWE's 59.0, CWM's 65.8, SWE-Master's 70.8 and R2E-Gym's 51.0 are TTS too, but each also reports a separate pass@1, which is what the table uses. Ours is a single pass@1 run with no TTS.
3. **Pipeline vs agent.** SWE-RL, Kimi-Dev (agentless), SWE-Swiss, MiniMax-M1 and Agent-RLVR use Agentless-style pipelines, so they don't measure the multi-turn agent behaviour we train.
4. **Evaluation protocol and selection.**
   - Arctic averages 4 runs on 483 Verified problems and *uses Verified for checkpoint selection*. Nebius used Verified-50 for intermediate evaluation.
   - DeepSWE averages 16 runs and Nebius 10. We use one run with bootstrap CIs over instances, and select on held-out validation, never on test.
   - We evaluated two checkpoints on test (u25, then v8u5; §11.2).
5. **Verified contamination.**
   - Qwen3.5 was released after SWE-bench Verified was public, and pretraining exposure is unknown for every paper using Qwen bases.
   - Repo-level decontamination of *training* data is done by us, DeepSWE, R2E-Gym, SWE-smith, CWM, Kimi-Dev and Arctic. Others say nothing about it.
   - The test images' future git history: ours were not scrubbed. §12.4 finds it doesn't explain the gain. Arctic reports git-history reward hacking rising from 5% to 99% without countermeasures [P]. Other papers rarely state how they handle it.
6. **Base strength and starting checkpoint.** 70B/72B/32B results (Nebius, SWE-RL, DeepSWE) start from very different priors. Kimi-Dev and CWM add mid-training at a scale we cannot match.
7. **The OPD term.** Our recipe isn't pure RL: a 27B teacher term was active in all RL v7 updates, and its effect was never ablated. OPRD is the closest published analogue: failed-rollout reverse-KL from a privileged teacher, +5.4 V / +9.7 ML on top of SFT at 4B.

**Bottom line**
- At 32 steps and about 4k trajectories, our run is tiny next to published SWE RL. FrogNano, Arctic, DeepSWE and SA-SWE use 125–1,000 steps and 32k–256k trajectories.
- Its +21.8 / +22.3 base → final gain is at the top of the range for ≤14B models. But it comes from a harness-specific low base and is mostly a reliability fix.
- The project report already names the step budget as the leading hypothesis for the plateau, and the literature supports it. Arctic, with our exact batch shape, needed about 250 steps to peak.
- In absolute terms, published Qwen3.5-4B results in friendlier harnesses (61–65 Verified) are higher than ours. We can't tell whether our recipe would reach them, because no run used the same harness.

## Sources
- FrogNano https://arxiv.org/abs/2609.07925
- Arctic-SWE https://arxiv.org/abs/2610.24914
- OPRD https://arxiv.org/abs/2610.21496
- SWE-Master https://arxiv.org/abs/2602.03411
- ProRL Agent https://arxiv.org/abs/2603.18815
- SkyRL-v0 https://sky.cs.berkeley.edu/project/skyrl/
- Dockerless https://arxiv.org/abs/2606.28436
- SWE-Dev https://arxiv.org/abs/2506.07636
- DeepSWE https://www.together.ai/blog/deepswe
- SA-SWE / SkyRL-Agent https://arxiv.org/abs/2511.16108
- Nebius https://arxiv.org/abs/2508.03501
- SWE-RL https://arxiv.org/abs/2502.18449 (with the alphaXiv summary https://www.alphaxiv.org/abs/2502.18449.md for steps, batch and TTS)
- Kimi-Dev https://arxiv.org/abs/2509.23045
- SWE-Swiss https://aclanthology.org/2026.findings-acl.790/
- Agent-RLVR https://arxiv.org/abs/2506.11425
- CWM https://arxiv.org/abs/2510.02387
- SWE-Gym https://arxiv.org/abs/2412.21139
- SWE-smith https://arxiv.org/abs/2504.21798
- R2E-Gym https://arxiv.org/abs/2504.07164
- Skywork-SWE https://arxiv.org/abs/2506.19290
- SWE-Mirror https://arxiv.org/abs/2509.08724
- OpenHands LM https://www.openhands.dev/blog/introducing-openhands-lm-32b----a-strong-open-coding-agent-model
- Qwen3-Coder https://qwenlm.github.io/blog/qwen3-coder/
- GLM-4.5 https://arxiv.org/abs/2508.06471
- MiniMax-M1 https://arxiv.org/abs/2506.13585
- Devstral https://mistral.ai/news/devstral
- Orchard https://arxiv.org/abs/2605.15040

**Not verified or not found:**
- SkyRL-v0 hyperparameters (the Notion blog wouldn't render).
- SWE-Swiss pass@1 and recipe (the PDF wouldn't extract).
- SWE-Mirror absolute numbers.
- Qwen3-Coder's exact score and RL details.
- Devstral's training recipe.
- DeepSeek-V3.x and Kimi-K2 agentic RL sections (not checked).
- The SWE-RL step and batch figures, which come from a third-party summary.
- One embedded instruction in the SWE-Gym HTML page was ignored.

## Addendum 2026-11-23: evaluation sampling used by Qwen SWE-agent papers

Collected after test run #6 showed base Qwen3.5-4B scores 32.8% at T 0.6 and 50.2% at T 1.0 in our harness. Most of these come from search snippets and model cards; the primary PDFs were not read in full.

| Work | Model | Evaluation sampling | Source |
|---|---|---|---|
| Arctic-SWE (arXiv 2610.24914) | Qwen3.5-4B base and RL checkpoints | Base at T 1.0, top-p/top-k off; RL checkpoints at T 1.0, top-p 0.95 (some top-k 20); each checkpoint reported under the best of 3 sampling configs on Verified | paper, via search |
| OPRD | Qwen3.5-4B | T 1.0, top-p 0.95 | survey §1 |
| Qwen's own SWE-bench scaffold | Qwen3.x | T 1.0, top-p 0.95 (user report in a QwenLM GitHub discussion, not an official statement) | GitHub discussion |
| DeepSWE-Preview | Qwen3-32B RL | T 1.0 (model card; rLLM scripts `TEMP=1.0`) | model card |
| "On Randomness in Agentic Evals" (arXiv 2602.07150) | Qwen3-32B base | T 0.6, top-p 0.95, top-k 20 (card's thinking setting) | paper, via search |
| V3AST-Bench (arXiv 2610.35188) | Qwen3.5-4B in mini-SWE-agent | T 0.6, top-p 0.95 (notes the vLLM default T 1.0 was used elsewhere) | paper, via search |
| SWE-Gym (Qwen2.5) | Qwen2.5-Coder | T 0 | paper |
| Qwen3.5-4B model card | — | Thinking, precise coding (e.g. WebDev): T 0.6; thinking, general: T 1.0 + presence 1.5 | local README |

Reading: the RL papers on Qwen3.x/3.5 mostly evaluate at **T 1.0, top-p 0.95**, not the card's coding setting. Arctic-SWE's base Qwen3.5-4B at T 1.0 (47.4% in mini-swe-agent-plus) is close to our base at T 1.0 (50.2%), while our original T 0.6 baseline (32.8%) was out of line with that literature. FrogNano's sampling was not found.
