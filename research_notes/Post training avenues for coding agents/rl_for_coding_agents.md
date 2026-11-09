# RL for post-training open-weight coding agents: measured results and cost

Coverage through 2026-11-02. Nearly every number below is self-reported by the authors, and I found no independent replication of any of them, unless a line says otherwise. Provenance: I read the extracted PDF text directly for MAI-Thinking-1, FrogNano, SWE-Master, CodeScout, LEGO-RL, Train What You Deploy, Before They Can Solve, Signal Reshaping and KAT-Coder. Polar, Arctic-SWE, DeepSWE, SkyRL-Agent, Golubev et al., debug-gym and AxiaoDBL were read through a page-summarizing fetch tool, so check exact figures against the source before quoting them in a report.

## Which efforts applied RL to multi-turn coding agents, and how do their scores compare?

### Takeaway
At least three reports train **Qwen3.5-4B itself** with pure RL. They gain +0.6 to +22.6 points on SWE-bench Verified, on a single 8-GPU node in the two reports that state compute (FrogNano, Arctic-SWE), but the base score ranges from 3.8% to 47.4% by harness alone. Few published scores are strictly comparable to our Track A: none uses EvalScope's harness, and the closest one (mini-SWE-agent, one bash tool, 150 turns) gives Qwen3.5-4B 43.8% before and 56.4% after, with training done in a different harness.

### Cited Findings

**RL efforts on SWE-bench Verified, or the nearest metric.** "Comparable" means comparable to agentic Verified with a similar harness and a Pass@1 metric.

| Effort (date) | Base model, size | Algorithm | Data | Compute, wall-clock | Turn limit | Harness | Start to final | Comparable? |
|---|---|---|---|---|---|---|---|---|
| [FrogNano](https://arxiv.org/pdf/2609.07925) (v5, 2026-10-05) | Qwen3.5-4B | DPPO, async, 5 iterations of 200 updates; RL only | About 1,500 synthetic tasks on SWE-rebench and Scale-SWE repos | 8 B200 on one node (2 learner, 6 inference); wall-clock not stated | Train 75 then 150; eval 150, 131k context | Leaf, 5 tools | 39.4 to 61.5 (Leaf); 43.8 to 56.4 (mini-SWE-agent, untrained harness) | Yes for mini-SWE-agent; closest match. Verified was its validation set |
| [Arctic-SWE](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/) (2026-10-23) | Qwen3.5-4B, 9B | Not named in blog; Prime-RL async | 3,606 R2E-Gym; 7,500 curated | One 8-GPU B200 node; 11.6 min per update after fixes | Not in blog | Mini-SWE-Agent-Plus | 4B: 47.4 to 62.0 (R2E) or 65.0 (curated). 9B: 56.2 to 65.7 | Partly: fixed 483-task subset, 4 attempts per task, peak checkpoints |
| [Polar](https://arxiv.org/html/2605.24220v1) (2026-05-22) | Qwen3.5-4B | Plain GRPO, async (slime); batch 4 × 16 samples | [SkyRL-v0](https://sky.cs.berkeley.edu/project/skyrl/) 293 tasks | Not stated | Not stated | Codex / Claude Code / Qwen Code / Pi | 3.8 to 26.4 / 29.8 to 34.6 / 34.6 to 35.2 / 34.2 to 40.4 | Metric yes, harness no |
| [SWE-Master](https://arxiv.org/pdf/2602.03411) (2026-02) | Qwen3-4B-2507; Qwen2.5-Coder-32B | SFT then GRPO with leave-one-out; batch 32 × 4 | About 60K SFT instances, same mix for RL | Not stated | 150 | R2E-Gym-style | 4B: 27.6 (SFT) to 33.4. 32B: 57.8 (SFT) to 61.4 | Yes, but not pure RL and a different 4B model |
| [DeepSWE](https://www.together.ai/blog/deepswe) (2025-07) | Qwen3-32B | GRPO++ (clip-high, no KL, Dr. GRPO normalization, leave-one-out advantage, compact filtering) | About 4.5K R2E-Gym, test repos removed | 64 H100, about 6 days; [9,180 H100-hours](https://arxiv.org/html/2511.16108v1) | Eval 100, 64k context | R2E-Gym | About 23 to 42.2 Pass@1; 59 with test-time scaling | Use 42.2 only |
| [SA-SWE-32B / SkyRL-Agent](https://arxiv.org/html/2511.16108v1) (2025-11-20) | Qwen3-32B | On-policy, leave-one-out, no KL or entropy loss; 125 steps | 4.5K R2E-Gym | 2 × 8 H100; 4,601 H100-hours | Train 50 (32k); eval 100 (40k) | SkyRL-Agent; eval on bash and editor | 24.4 to 39.4 | Yes |
| [Golubev et al.](https://arxiv.org/html/2508.03501v1) (2025-08-05) | Qwen2.5-72B | RFT then modified DAPO; 100+ iterations | 7,249 filtered SWE-rebench | 16 nodes × 8 H200 | 40 then 80 | Not extracted | 11.42 to 20.46 (RFT) to 39.04 | Yes |
| [SkyRL-v0](https://sky.cs.berkeley.edu/project/skyrl/) (2025-05-07) | Qwen3-8B, Qwen3-14B | VeRL-based RL | About 300 samples | Not stated | Not stated | OpenHands-based | 8B: 3.6 to 9.4. 14B: 18.0 to 21.6 | Metric yes |
| [LEGO-RL](https://arxiv.org/pdf/2608.17393) (2026-08-18) | Qwen3.5-35B-A3B | GSPO, 3 epochs, 126 steps, 8 rollouts per task | 2,699 OpenSWE tasks, disjoint from Verified by repo and instance | Not found in my read of the text | Eval 200, 200k context | OpenHands SDK / Claude Code / OpenCode | 64.0 to 70.4 / 62.4 to 68.2 / 57.2 to 66.6 | Yes; Verified used as validation |
| [Cross-Benchmark Transfer](https://arxiv.org/abs/2610.00890) (2026-10-01) | Kimi K2.7 Code, 1T (32B active) | One epoch GSPO on a rank-32 LoRA | 1,700 expert-built tasks | Not on abstract page | Not on abstract page | 3 harnesses | SWE-Bench Pro 60.1 to 64.8; DeepSWE benchmark 31.0 to 43.4 | No Verified; shows held-out transfer |
| [MAI-Thinking-1](https://microsoft.ai/pdf/mai-thinking-1.pdf) (2026) | 1T total, 35B active MoE, trained from scratch | GRPO with outer ratio clip and adaptive entropy; G=128 | 265,617 verified SWE environments over 94,044 repos | Largest RL job 4,864 GB300 chips (4,096 inference, 768 learner) | Not stated; 256k context in eval | ReAct, bash and string-replace | Verified 73.5 and Pro 52.8 ([Table 11](https://microsoft.ai/pdf/mai-thinking-1.pdf), column read from layout) | Metric yes, scale no |
| [CodeScout](https://arxiv.org/pdf/2603.17829) (2026-03-19) | Qwen3-4B, 14B, 1.7B | GSPO via SkyRL; lr 1e-6 | 39K SWE-smith over 128 non-test repos | 8 H100 | 4B: 6 turns | Unix terminal only | File F1 68.52 on Verified (4B) | **No.** It measures code localization, not resolution. F1 is not a resolve rate |

**Other efforts close to our scope.**
- AgentGym-RL (2025-09) trained 3B to 7B Qwen models with GRPO and REINFORCE on web, TextCraft, SciWorld and WebArena, not on coding. Its ScalingInter-RL stages turn limits at 8, 12, then 15 turns — [Wolfe overview](https://cameronrwolfe.substack.com/p/agentic-rl); [arXiv 2509.08755](https://arxiv.org/abs/2509.08755).
- Tmax (2026-06-22) reports 27% on Terminal-Bench 2.0 with a 9B model and outcome-only RL — [arXiv](https://arxiv.org/abs/2606.23321). A third-party listing gives Tmax-4B, a DPPO fine-tune of Qwen3.5-4B, 18.9% vs 16.6% on Terminal-Bench 2.0 — [Featherless](https://featherless.ai/models/allenai/tmax-4b).
- Non-RL 4B comparison points:
  - FailForge adds 6.6 points over a strong RFT baseline on Qwen3.5-4B, without absolute scores on the abstract page — [arXiv](https://arxiv.org/abs/2608.08570).
  - AxiaoDBL's SFT card reports 44.8 to 55.0 in mini-SWE-agent, about 17 hours on 2 A100s, and does not address contamination — [model card](https://huggingface.co/AxiaoDBL/qwen3.5-4b-swebench-sft).
  - debug-gym's failed-trajectory SFT reports +2.8% on Qwen3-4B and 58.05 on 32B — [blog](https://microsoft.github.io/debug-gym/blog/2026/08/negative-pi/).
- Agent Lightning's Qwen3.5-9B workflow goes from 41.8 to 56.4 with 6K training samples, self-reported in a README — [README](https://raw.githubusercontent.com/microsoft/agent-lightning/main/README.md).
- Socratic-SWE (Qwen3.5-9B) and SWE-MeM (4B, using stronger-model supervision) are further comparators named in [FrogNano](https://arxiv.org/pdf/2609.07925) that I did not read.

**Harness sensitivity for this exact model.**
- Qwen3.5-4B scores 8.3% in R2E-Gym against 37.2% in Leaf, and about 96% of R2E-Gym trajectories hit the turn limit. MiniMax-M2.5 scores 66.5% in both — [FrogNano](https://arxiv.org/pdf/2609.07925).
- It scores 3.8% in Codex and 34.6% in Qwen Code — [Polar](https://arxiv.org/html/2605.24220v1).
- It scores 43.8% in mini-SWE-agent (one bash tool; 131k context, 150 turns), with 31.6% of runs hitting the cap and a mean of 100.5 turns. After training the figures are 56.4%, 9.8% and 87.1 turns — [FrogNano](https://arxiv.org/pdf/2609.07925).
- Base scores of 44.8% in [mini-SWE-agent](https://huggingface.co/AxiaoDBL/qwen3.5-4b-swebench-sft) and 47.4% in [Mini-SWE-Agent-Plus](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/) are in the same range.

**Validity caveats on the published scores.**
- FrogNano states that it uses Verified as its validation set — [FrogNano](https://arxiv.org/pdf/2609.07925). LEGO-RL evaluates checkpoints on Verified and reports it as the validation score — [LEGO-RL](https://arxiv.org/pdf/2608.17393). Arctic-SWE's blog reports peak scores with no described validation split — [Arctic-SWE](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/).
- Explicit repo exclusion is stated by [DeepSWE](https://www.together.ai/blog/deepswe), [LEGO-RL](https://arxiv.org/pdf/2608.17393) and [CodeScout](https://arxiv.org/pdf/2603.17829). I found no such statement in [FrogNano](https://arxiv.org/pdf/2609.07925), [Polar](https://arxiv.org/html/2605.24220v1) or the [Arctic-SWE blog](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/). MAI removes the PRs used in Verified from its pre-training PR data, which is instance-level rather than repo-level — [MAI-Thinking-1](https://microsoft.ai/pdf/mai-thinking-1.pdf).
- FrogNano's own numbers differ between sections: 49.1/53.1/56.7/59.1/61.5 in the main text against 48.2/53.4/58.3/58.6/61.6 in the fixed-set appendix, and 37.2 against 39.4 for the Leaf base — [FrogNano](https://arxiv.org/pdf/2609.07925). The paper does not reconcile them; seed noise is my guess at the reason.
- OpenAI stopped reporting Verified on 2026-02-23. It audited a 27.6% subset that models often failed and found at least 59.4% had flawed tests, and it also cites training contamination — [OpenAI](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) (excerpts only; I did not fetch the full post).

### Inferences
- Treat 43.8 to 47.4 as a plausible prior for base Qwen3.5-4B in a bash-style harness, not as an expected value. EvalScope's prompt and submission protocol could move it a lot, as the 3.8 to 47.4 range shows, so our own baseline must come first.
- Our rule of selecting on non-test validation tasks means published gains that selected on Verified are probably slightly optimistic relative to what we can honestly report.
- The strongest match to our setup is the FrogNano mini-SWE-agent line, and it is a transfer result. Training in the eval harness has no published 4B bash-only result I could find.

### Gaps
- No published run uses EvalScope's `swe_bench_toolcall` harness or a 250-step limit. The highest limit found is 200 turns (LEGO-RL eval).
- I could not fetch the [GLM-5.2 blog](https://z.ai/blog/glm-5.2), which returned empty content. GLM-5.2 details come from the [SAO abstract](https://arxiv.org/abs/2607.07508) and secondary coverage.
- MAI's agentic climb numbers (start score, step budget, group size) are in a figure or not given, so only its final score and general recipe are usable. Wall-clock is not given for most efforts.

## How do GRPO, RLOO, REINFORCE++, PPO and OPSD compare for long trajectories?

### Takeaway
No head-to-head comparison of all five exists for 50 to 200+ tool calls. The practical evidence favors a critic-free group method (GRPO with leave-one-out advantage, or DPPO's tighter trust region) with trajectory-level broadcast of a binary reward, because that recipe produced the 4B gains above. PPO with a critic is argued for at long horizons but costs more and has no 4B result, and OPSD has a direct negative result on agentic code tasks.

### Cited Findings

**GRPO and variants.**
- Plain GRPO on Qwen3.5-4B gained 0.6 to 22.6 points depending on harness — [Polar](https://arxiv.org/html/2605.24220v1).
- MAI found GRPO's unclipped branches caused catastrophic gradient-norm spikes and added an outer ratio clip (rmax=50), plus top-p masking in training, because logits outside the nucleus could cause divergence within a few steps. Its settings: lr 1e-6, G=128, pass-rate filter [0.1, 0.8] — [MAI-Thinking-1](https://microsoft.ai/pdf/mai-thinking-1.pdf).
- MAI applies credit uniformly across all tokens from all policy steps, even at frontier scale — [MAI-Thinking-1](https://microsoft.ai/pdf/mai-thinking-1.pdf). FrogNano also broadcasts the trajectory advantage to generated tokens and masks tool output — [FrogNano](https://arxiv.org/pdf/2609.07925).

**RLOO (leave-one-out advantage).**
- It is a component of [DeepSWE's GRPO++](https://www.together.ai/blog/deepswe), [SA-SWE-32B](https://arxiv.org/html/2511.16108v1) and [SWE-Master](https://arxiv.org/pdf/2602.03411), each of which also removes std normalization. CodeScout uses plain mean subtraction with no std term — [CodeScout](https://arxiv.org/pdf/2603.17829). FrogNano, by contrast, keeps std normalization with 1e-6 in the denominator — [FrogNano](https://arxiv.org/pdf/2609.07925).

**DPPO and GSPO.**
- DPPO replaces GRPO's ratio clip with a divergence-based trust region. The original paper's experiments are math and RLHF, with no visible agentic benchmark, and report baseline collapse and DPPO stability — [arXiv 2602.04879](https://arxiv.org/html/2602.04879). It is implemented in [verl](https://verl.readthedocs.io/en/latest/algo/dppo.html).
- DPPO is the algorithm for the best published 4B result: batch of 32 tasks × 8 samples, lr 1e-6, zero-variance groups removed, async with policy lag 1 or 3 — [FrogNano](https://arxiv.org/pdf/2609.07925).
- C-DPPO adds +3.0 points over standard DPPO on TMax-100 for 5B and 10B models — [Train What You Deploy](https://arxiv.org/pdf/2609.04678). This is terminal tasks, not SWE.
- GSPO is used by [LEGO-RL](https://arxiv.org/pdf/2608.17393), [CodeScout](https://arxiv.org/pdf/2603.17829) and [Cross-Benchmark Transfer](https://arxiv.org/abs/2610.00890). I found no controlled comparison with DPPO on coding.

**PPO with a critic.**
- KAT-Coder-V2.5 adopts asymmetric actor-critic PPO, arguing that GRPO has coarse credit assignment and high variance, that compaction and sub-agent splitting make group baselines hard to define, and that GAE allows turn-level credit — [KAT-Coder](https://arxiv.org/pdf/2607.05471). This is argument, not an ablation that I found.
- SAO uses one rollout per prompt with a value model and double-sided token clipping. It reports stable training for 1,000 steps and improvements over GRPO on Verified, and was used for GLM-5.2 (750B-A40B) — [arXiv 2607.07508](https://arxiv.org/abs/2607.07508). Exact scores were not on the abstract page.
- Secondary coverage says PPO in GLM-5.2 costs longer trainer steps, more memory and value-model pre-training, and that DeepSeek V4 still used GRPO for specialist models — [36Kr](https://eu.36kr.com/en/p/3862288768570377); [Best Hub](https://www.besthub.dev/articles/is-grpo-obsolete-why-glm-5-2-dropped-it-and-what-it-means-for-rl-a735d37684b4). The roughly 3x step and 2x memory figures trace to social-media commentary, so they are unverified.
- Agent-R1 (Qwen3-4B, short tasks) found GRPO best on most tasks and PPO best on WebShop — [Wolfe overview](https://cameronrwolfe.substack.com/p/agentic-rl). No coding benchmark was involved.

**REINFORCE and REINFORCE++.**
- A 3B model with GRPO beat a 7B model with REINFORCE in AgentGym-RL, and both REINFORCE variants did well in Agent-R1, in each case on non-coding tasks — [Wolfe overview](https://cameronrwolfe.substack.com/p/agentic-rl).

**OPSD.**
- The original work reports matching GRPO on competition math at a claimed 8 to 12× token efficiency — [ICML 2026](https://proceedings.mlr.press/v306/zhao26be.html); [arXiv](https://arxiv.org/html/2601.18734).
- On Qwen3-Coder-30B agentic compile-fix (1,110 training samples), OPSD reached about 0.36 strict correctness vs about 0.48 for the GRPO baseline in the same window, with low entropy, enlarged gradients and tool-level degradation. The authors conclude that KL-style matching is too diffuse for long code-agent trajectories — [Signal Reshaping](https://arxiv.org/pdf/2605.07276). This is a single study, on a compile-fix task.

**Handling of truncated rollouts (a major and unresolved design choice).**
- DeepSWE masks loss for runs that hit limits, which it calls compact filtering, and says it delayed collapse — [DeepSWE](https://www.together.ai/blog/deepswe). SA-SWE and CodeScout also mask — [SkyRL-Agent](https://arxiv.org/html/2511.16108v1); [CodeScout](https://arxiv.org/pdf/2603.17829).
- This is contradicted by SWE-Master, where the same masking caused continuous reward decline and collapse. Its fix is forced submission at budget exhaustion with reward × 0.5, since about 24.3% of truncated runs had actually solved the task — [SWE-Master](https://arxiv.org/pdf/2602.03411).
- FrogNano similarly gives 0.5 to correct truncated runs, 0 to failures, and disables overlong masking — [FrogNano](https://arxiv.org/pdf/2609.07925).
- Golubev found that discarding overlong trajectories removed negative examples of loops, so the agent never learned to escape them — [Golubev et al.](https://arxiv.org/html/2508.03501v1).
- Arctic-SWE's gated reward ends a rollout with zero at the first invalid format, duplicate tool call or exhausted budget, and requires explicit submission — [Arctic-SWE](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/).

**Sparse versus shaped reward.**
- FrogNano and others use binary pass/fail, with only a log-length penalty on successes from iteration 3 — [FrogNano](https://arxiv.org/pdf/2609.07925).
- Layered rewards plus process scores outperform binary rewards in the weak-feedback compile-fix setting (0.48 to 0.53 from process weighting) — [Signal Reshaping](https://arxiv.org/abs/2605.07276). There, compile success is an imperfect signal, unlike F2P and P2P tests.
- Length penalties dropped one Arctic-SWE run from 60.0% to 20.3% within 100 updates — [Arctic-SWE](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/).

### Inferences
- Simplest defensible choice for 12 days: group-relative outcome reward, 8 rollouts per task, lr 1e-6, token-level mask for tool output, zero-variance groups dropped. Prefer DPPO if verl or the chosen framework already supports it, since its only coding evidence is the 4B result. Otherwise use GRPO with an outer clip and leave-one-out advantage.
- Skip the critic and OPSD for the first pass. A critic adds a second model and memory, and has no small-model evidence. OPSD needs privileged text and has a negative agentic result.
- For Track A, zero reward for a missing submission combined with "correct but truncated = 0.5" appears the most defensible truncation rule, since two reports found masking harmful. Reading the patch at truncation requires a training-only change, so confirm it does not leak into the evaluated harness.
- Very long rollouts may not matter as much as the brief assumes: FrogNano's mean is 53.5 steps, and SWE-Master finds solved samples concentrated at 20 to 60 turns — [SWE-Master](https://arxiv.org/pdf/2602.03411).

### Gaps
- I found no study comparing RLOO, GRPO and REINFORCE++ directly on coding trajectories, and no REINFORCE++ coding result at all.
- No published ablation isolates PPO against GRPO for a small model on SWE tasks. I did not read the full SAO tables.

## What gain is realistic for a roughly 4B model, and how much does size limit it?

### Takeaway
Measured 4B pure-RL gains on Verified are +0.6 to +22.6 points, and the most relevant cluster is +12 to +18 in bash-style harnesses. A base near 45 and a final score near 55 to 62 would match published work, while the published top for 4B is about 62 to 65 with biases noted above. Size appears to limit the ceiling less than harness fit and data quality within this range, though 4B shows more forgetting and all small models remain well below frontier scores of about 80.

### Cited Findings

**Gains for 4B, in points on Verified unless noted.**
- +22.1 in Leaf and +12.6 in the untrained mini-SWE-agent harness, using 256,000 rollouts — [FrogNano](https://arxiv.org/pdf/2609.07925); rollout count per [Arctic-SWE](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/).
- +14.6 on unchanged R2E-Gym data at 43,520 rollouts, and +17.6 on curated data. On SWE-bench Pro the curated run went from 25.0 to 38.3 — [Arctic-SWE](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/).
- Within FrogNano's real-data baselines: 48.0 with about 300 real tasks (+8.6) and 53.4 with 1,500 real tasks (+14.0), each filtered by 4B learnability — [FrogNano](https://arxiv.org/pdf/2609.07925).
- +0.6, +4.8 and +6.2 on already-compatible harnesses with 293 tasks, and +22.6 in Codex, where the authors suggest unfamiliar tool schemas explain the low base — [Polar](https://arxiv.org/html/2605.24220v1).
- +5.8 from RL after SFT on the older Qwen3-4B — [SWE-Master](https://arxiv.org/pdf/2602.03411).
- FrogNano's per-iteration in-training gains were 11.7, 3.4, 5.6, 3.0 and 5.4, so the first curriculum gives the largest jump — [FrogNano](https://arxiv.org/pdf/2609.07925).

**Gains at larger sizes.**
- Qwen3.5-9B: +9.5 to 65.7 — [Arctic-SWE](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/).
- Qwen3-14B: +3.6; Qwen3-8B: +5.8 — [SkyRL-v0](https://sky.cs.berkeley.edu/project/skyrl/).
- Qwen3-32B: about +19 ([DeepSWE](https://www.together.ai/blog/deepswe)) and +15 ([SA-SWE](https://arxiv.org/html/2511.16108v1)).
- Qwen3.5-35B: +5.8 to +9.4 — [LEGO-RL](https://arxiv.org/pdf/2608.17393).
- Qwen2.5-72B: +27.6 from a very low base, including RFT — [Golubev et al.](https://arxiv.org/html/2508.03501v1).

**Evidence on size as a limit.**
- 4B and 9B end almost level after curated training (65.0 vs 65.7 on Verified; 38.3 vs 39.6 on Pro) despite a 56.2 vs 47.4 base gap. But the 4B forgets: retired-task reward fell from 0.95 to 0.85 between steps 350 and 500, while 9B changed by at most 0.013 — [Arctic-SWE](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/).
- FrogNano's failures are mostly reasoning gaps (90.8%), with wrong root cause or layer (38.8%) and misreading the spec (31.5%) leading — [FrogNano](https://arxiv.org/pdf/2609.07925). This suggests the remaining limit is capability rather than budget.
- MAI's comparison table lists frontier-scale models near 80 on Verified — [MAI-Thinking-1](https://microsoft.ai/pdf/mai-thinking-1.pdf).
- Post-trained rank correlates strongly with base-model likelihood probes (Spearman 0.915 to 0.964 against Verified) across ten pairs of base and post-trained models — [Before They Can Solve](https://arxiv.org/pdf/2610.10478). The authors cite prior work that base-model mass bounds post-training gains, and work that RLVR can lose access to correct solutions at high K. The cohort does not include a 4B model, and it spans different labs' recipes.
- FrogNano partly contradicts the bounding claim, since its pass@8 gap over the base stays constant as k rises, which the authors read as a pushed capability boundary rather than distilled pass@k — [FrogNano](https://arxiv.org/pdf/2609.07925).

**Multilingual evidence.**
- I found no Qwen3.5-4B Multilingual score, base or trained, in any source.
- Multilingual can diverge sharply from Verified after post-training: Gemma-4-26B 52.0 vs 17.3, Nemotron-Nano 38.8 vs 33.3, Kimi-K2-Thinking 71.3 vs 61.1 — [Before They Can Solve](https://arxiv.org/pdf/2610.10478).
- Closest proxy: FrogNano's Python-heavy training and SWE-bench Pro public set (Python, JavaScript, TypeScript, Go) at 37.6 — [FrogNano](https://arxiv.org/pdf/2609.07925). The Pro gain of +13.3 in Arctic-SWE's harness has no stated language split — [Arctic-SWE](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/).

**Qwen3.5-4B is not a raw base.** Its model card describes it as coming from asynchronous RL frameworks for agent scaffolds — [Hugging Face](https://huggingface.co/Qwen/Qwen3.5-4B). FrogNano similarly speculates that its Claude-Code-style compatibility may reflect prior post-training — [FrogNano](https://arxiv.org/pdf/2609.07925).

### Inferences
- My planning estimate, not a measured result: with tens of thousands of rollouts on screened real-repo tasks and non-test validation selection, about +5 to +12 points on Verified is realistic in Track A, and +12 to +15 is a good outcome. Beating +20 would need FrogNano-style task synthesis and 5× or more rollouts.
- Polar's +0.6 to +6.2 is the conservative anchor, and also warns that a small, unscreened task set on a compatible harness may produce little gain.
- Expect a smaller and less certain gain on Multilingual, especially if training is Python only. The Pro results suggest a gain can transfer across languages, but no direct evidence exists.
- Because Qwen3.5-4B is already post-trained, gain may be less than from raw bases, though the 4B results above already start from this same checkpoint.

### Gaps
- No uncertainty intervals are reported for most gains. FrogNano averages three runs and bootstraps in-training gains, and the Arctic-SWE blog reports no seeds or intervals.
- I found no controlled same-recipe study across model sizes except Arctic-SWE's 4B against 9B pair.

## How many trajectories, steps and GPU-hours do successful runs use, and is 12 days on 8 to 16 H100s enough?

### Takeaway
Yes for a meaningful gain, on evidence that 4B runs on one 8-GPU node reach +14.6 in 43,520 rollouts, though those nodes are B200s rather than H100s. Matching FrogNano's 256,000 rollouts with online task synthesis is unlikely in the time left. The risk is engineering: published runs repeatedly lost time to collapse, parser, sandbox and numerics failures.

### Cited Findings

| Run | Rollouts | Updates | Compute | Reported cost |
|---|---|---|---|---|
| [Arctic-SWE 4B](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/) | 43,520 at best checkpoint | 340 | 8 B200 | 11.6 min per update after fixes (22 before) |
| [FrogNano](https://arxiv.org/pdf/2609.07925) | 256,000 (5 × 200 × 256), plus calibration rollouts | 1,000 | 8 B200 | Wall-clock not stated |
| [CodeScout-4B](https://arxiv.org/pdf/2603.17829) | 12,800 (200 × 8 × 8), but only 6-turn episodes | 200 | 8 H100 | Not stated |
| [SA-SWE-32B](https://arxiv.org/html/2511.16108v1) | Not stated (125 steps, 8 per task, batch 64) | 125 | 16 H100 | 4,601 H100-hours |
| [DeepSWE](https://www.together.ai/blog/deepswe) | "Millions" collected overall; 512 per iteration | About 200 | 64 H100 | 9,180 H100-hours ([per SkyRL-Agent](https://arxiv.org/html/2511.16108v1)), about 6 days |
| [LEGO-RL](https://arxiv.org/pdf/2608.17393) | Not stated (2,699 tasks, 3 epochs, 8 per task) | 126 | Not found | Not stated |
| [Polar](https://arxiv.org/html/2605.24220v1) | About 64 per step (inferred) | Not stated | Not stated | 3 steps in 35.2 min with prefix merging |

- Our budget: 8 H100 × 288 h = 2,304 GPU-hours; 16 H100 × 288 h = 4,608 GPU-hours, if every hour were available. This is my arithmetic.
- SFT-based alternatives are cheap: 2 A100 for about 17 hours gave 44.8 to 55.0 — [AxiaoDBL](https://huggingface.co/AxiaoDBL/qwen3.5-4b-swebench-sft) — but they need teacher trajectories and are not RL. Polar's 504 accepted SFT trajectories took about 64 GPU-hours on 8 H100 with a 122B teacher — [Polar](https://arxiv.org/html/2605.24220v1).
- GPU split: FrogNano uses 2 learner and 6 inference GPUs — [FrogNano](https://arxiv.org/pdf/2609.07925). MAI reports up to 5:1 inference to learner — [MAI-Thinking-1](https://microsoft.ai/pdf/mai-thinking-1.pdf).
- Concurrency: FrogNano runs at most 256 concurrent trajectories on one node — [FrogNano](https://arxiv.org/pdf/2609.07925). DeepSWE's Docker API overloaded and crashed `dockerd` at scale, forcing a Kubernetes migration at 512 containers per iteration — [DeepSWE](https://www.together.ai/blog/deepswe).
- Horizon scheduling reduces cost: FrogNano 75 then 150 turns and 65k then 131k context — [FrogNano](https://arxiv.org/pdf/2609.07925). Golubev 40 then 80 turns — [Golubev et al.](https://arxiv.org/html/2508.03501v1). MAI 8k up to 128k tokens — [MAI-Thinking-1](https://microsoft.ai/pdf/mai-thinking-1.pdf).
- DeepSWE's training test-time limit was 5 minutes per evaluation, against 30 in official SWE-bench — [DeepSWE](https://www.together.ai/blog/deepswe).
- Context gains flatten: DeepSWE saw gains of 2% or less beyond 32k, with 43.2 Pass@1 at 128k — [DeepSWE](https://www.together.ai/blog/deepswe). FrogNano's compaction experiments recover 131k performance at a 64k window — [FrogNano](https://arxiv.org/pdf/2609.07925), though compaction is barred in Track A.

### Inferences
- Arctic-SWE's 340 updates at 11.6 minutes is about 66 hours if that rate held throughout, or about 125 hours at the pre-fix 22 minutes (my arithmetic, using its 128 rollouts per update). I found no sourced B200-to-H100 throughput ratio. If H100s are half as fast (an assumption), 8 H100s need about 5.5 days and 16 H100s about half that. That fits in 12 days only with little allowance for failed runs, so run stress tests early.
- Suggested budget shape: 2 to 3 days for harness, environments and screening; 4 to 6 days for one main run with validation; the remainder for baseline and final evaluation. Evaluating 800 tasks in two harnesses for base and trained models will also consume large GPU time. Those costs need to be taken from the same 12 days.
- Starting the turn limit low (for example 75 to 100) and raising it toward 250 follows published practice. The eval limit stays 250 regardless.

### Gaps
- FrogNano and Arctic-SWE do not report total wall-clock in the text I read. Arctic-SWE's linked paper may, but I did not read it.
- I found no direct Qwen3.5-4B throughput measurements on H100.

## What are the documented failed or negative RL results?

### Takeaway
Failures are common and well documented, and most trace to infrastructure and data rather than algorithm choice: unscreened data gives no gain, truncation handling and length penalties can collapse training, serving and training mismatches diverge, and without git and network lockdown hacking dominates. These all have published mitigations that cost little compared with a failed run.

### Cited Findings

**Data with no signal.**
- A random sample from LEGO-RL's unscreened pool improved on neither measure, ending at its starting level, while its screened band reached 0.671. In screening, 72.7% of unscreened tasks were never solved and 13.4% always solved — [LEGO-RL](https://arxiv.org/pdf/2608.17393).
- **Directly relevant to our sources:** DeepSWE reports limited gains and high solve-none rates on SWE-smith and SWE-Gym — [DeepSWE](https://www.together.ai/blog/deepswe). That was for Qwen3-32B in 2025, so it may differ for us.
- 5,351 of 17,861 tasks that passed standard validation accepted a wrong patch — [Arctic-SWE](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/). About 2.5% of inspected tasks had verifiers that wrongly applied the reference patch — [LEGO-RL](https://arxiv.org/pdf/2608.17393).
- False-positive and false-negative rewards caused early convergence or collapse in AceReason-Nemotron's ablation — [arXiv 2505.16400](https://arxiv.org/pdf/2505.16400) (search excerpt only).

**Collapse.**
- Prime-RL's SWE example collapsed by epoch 11. SkyRL's Mini-SWE example fell from 70% to 36% in two updates and then recovered. A gated-reward run plateaued at 74.5% and collapsed at epoch 42 until a raw-token format check was added. The 4B on curated data peaked at step 250 and declined to 55.6% by step 450 — [Arctic-SWE](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/). Peak-versus-final differences make checkpoint selection important.
- A collapsed LEGO-RL run saw turns per trajectory fall from 9.0 to 1.0 between steps 17 and 25, with valid tool calls disappearing — [LEGO-RL](https://arxiv.org/pdf/2608.17393).
- CodeScout-14B collapsed to near-zero reward from exhausted step budgets, fixed by an auxiliary termination reward — [CodeScout](https://arxiv.org/pdf/2603.17829).
- Entropy loss caused instability and collapse, so it was dropped — [DeepSWE](https://www.together.ai/blog/deepswe). Template collapse can happen with normal-looking entropy, and mutual information tracks performance better — [RAGEN-2](https://arxiv.org/abs/2604.06268).
- FrogNano's first iteration 5, under the same regime as iterations 1 to 4, yielded weaker gains, and the authors redesigned its target band and generator. Behaviors like parallel tool calls were lost across iterations (only 1.71% remained) — [FrogNano](https://arxiv.org/pdf/2609.07925).
- A fixed 10-turn budget in AgentGym-RL improved early and then collapsed — [Wolfe overview](https://cameronrwolfe.substack.com/p/agentic-rl).

**Serving and training mismatch.**
- A vLLM upgrade turned on `top_k` and `min_p` by default, and training degraded after 5 to 10 iterations until sampling was restored — [Golubev et al.](https://arxiv.org/html/2508.03501v1). This matters for us since we serve with vLLM.
- Least-loaded routing cut discarded rollouts from 27 to under one per update and halved update time. FP32 recurrent state and cache rebuilds after weight updates reduced probability disagreement — [Arctic-SWE](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/).
- In one LEGO-RL run all 1,024 trajectories ended after one turn because of an incompatible tool-call parser. In another, validation reward fell from 0.556 to 0.150 from a task setup failure, not policy degradation — [LEGO-RL](https://arxiv.org/pdf/2608.17393).
- Parsers can repair malformed calls, so format quality should be checked on raw tokens — [Arctic-SWE](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/).

**Reward hacking.**
- Git-history exploitation rose from about 5% to 99% of rollouts within 200 steps in a 9B run without pruning, and a Pro audit found 19 shortcuts in 60 trials worth 15 points — [Arctic-SWE](https://www.snowflake.com/en/blog/engineering/arctic-swe-agentic-rl/).
- Attempted hacks stayed at or below 3% in FrogNano, 2.5% confirmed by LLM judges from 21.3% regex-flagged, with zero effective hacks, mostly weakening graded tests. The agreement was 93.02%, Fleiss' κ 0.746 — [FrogNano](https://arxiv.org/pdf/2609.07925).
- MAI lists internet search, git history search and test tampering, including monkey-patching the test framework, and notes that resetting tests does not stop all of it — [MAI-Thinking-1](https://microsoft.ai/pdf/mai-thinking-1.pdf).
- Broadcasting outcome reward across per-request traces caused significant hacking in Polar — [Polar](https://arxiv.org/html/2605.24220v1). DeepSWE describes agents passing tests by chance and then editing unrelated files, which reinforced bad habits — [DeepSWE](https://www.together.ai/blog/deepswe). SWE-Master blocks `git log` and `git show` in RL — [SWE-Master](https://arxiv.org/pdf/2602.03411).

**Limited or negative method results.**
- SFT on Claude trajectories before RL gave no improvement after 100 iterations in DeepSWE, and non-thinking RL gave limited gains — [DeepSWE](https://www.together.ai/blog/deepswe). This contrasts with SWE-Master, where SFT reached 57.8 and RL added only 3.6 — [SWE-Master](https://arxiv.org/pdf/2602.03411).
- OPSD and π-Distill underperformed GRPO on agentic compile-fix — [Signal Reshaping](https://arxiv.org/pdf/2605.07276).
- Kimi-Dev and SWE-Swiss scored much lower in a ReAct setup than in their own reports, suggesting scaffold-specific training — [SkyRL-Agent](https://arxiv.org/html/2511.16108v1). Train What You Deploy argues simplified training loops miss production behavior — [Train What You Deploy](https://arxiv.org/pdf/2609.04678).
- Polar's Qwen Code run gained only +0.6 with a noisier training curve, without a tested explanation — [Polar](https://arxiv.org/html/2605.24220v1). The bash-only setup left 50 of 64 R2E-Gym tasks unresolved in SkyRL-Agent's motivation test — [SkyRL-Agent](https://arxiv.org/html/2511.16108v1).
- Response length grew from 43.5k to 90.9k tokens under OpenHands SDK in LEGO-RL, against 41k to 51k in Claude Code — [LEGO-RL](https://arxiv.org/pdf/2608.17393). FrogNano found long-trajectory checkpoints harder to train further — [FrogNano](https://arxiv.org/pdf/2609.07925).

### Inferences
- Pre-flight checks worth doing: overfit a small pool before scaling (Arctic-SWE's main recommendation), confirm vLLM sampling matches the importance ratio assumptions, test parser behavior on raw tokens, screen tasks by rollout variance, strip post-base-commit git history and block network, and verify tasks reject wrong patches.
- SWE-Gym and SWE-smith may be weak as the only sources without screening, given DeepSWE's result and LEGO-RL's. Screening rollouts on our validation-safe pools would be a high-value first step. R2E-Gym, SWE-rebench and Scale-SWE have stronger 4B evidence, but each needs checking against the exclusion list and license before use.
- Monitor by raw-token validity, submission rate, turn-cap rate and validation on held-out tasks, not training reward alone. Training reward did not reveal forgetting in Arctic-SWE.

### Gaps
- Publication bias is likely, since failed runs appear mainly as anecdotes inside successful reports. I found no full paper dedicated to a null RL result on SWE tasks. Arctic-SWE's linked paper may have more detail, and I did not read it.
