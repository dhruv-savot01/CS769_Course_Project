# Survey: RL for small Qwen SWE agents (research agent, 2026-11-19; web only)
[V] = read on the source page, [S] = search snippet / aggregator, [R] = recalled. Scores are pass@1 unless stated; harnesses differ, so rows are not directly comparable (FrogNano shows Qwen3.5-4B base at 8.3 / 37.2 / 43.8 on Verified across three harnesses; ours is 32.8 in EvalScope bash-only).

| Model | Method | Scaffold | Verified | Multilingual | ProMax | Source |
|---|---|---|---|---|---|---|
| FrogNano (Qwen3.5-4B) | pure RL (DPPO), 5 curriculum rounds of synthesized tasks re-targeted to the current policy | own 5-tool harness, 150 steps, 131K | 61.5 [V] (base 37.2) | – | – | arXiv 2609.07925 |
| Arctic-SWE-4B (Qwen3.5-4B) | RL (CISPO) on R2E-Gym 3.6k / curated 7.5k; stability fixes | mini-SWE-agent-plus, 100 turns, 131K | 62.0 / 65.0 [V] (base 47.4) | – | – | arXiv 2610.24914 |
| Arctic-SWE-9B | same | same | 65.7 [V] | – | – | same |
| Dockerless-9B | execution-free verifier reward, SFT+RL | ? | 62.0 [S] | 50.0 [S] (+8.7) | – | arXiv 2606.28436 |
| AxiaoDBL Qwen3.5-4B SFT | SFT, step-level error masking | mini-SWE-agent | 55.0 [V] (base 44.8) | – | – | HF card |
| SWE-Master (32B) | SFT then RL | ? | 61.4 (70.8 with TTS@8) [V] | – | – | arXiv 2602.03411 |
| DeepSWE (Qwen3-32B) | RL GRPO++ | OpenHands-style | 42.2 (59 with TTS) [S] | – | – | HF card |
| ProMax paper, Qwen3.5 | none | mini-swe-agent / OpenHands | – | – | 20.6 / 36.5 [V] | arXiv 2608.09802 |
| **Ours, RL v7 u25 (Qwen3.5-4B)** | RL (LOO PG, binary, loop gate) | EvalScope bash-only, 250 steps | 51.8 (base 32.8) | 36.7 (15.3) | 16.5 (14.7) | test runs #2-4 |
No small RL-trained model reports Multilingual or ProMax except Dockerless (Multilingual).

Takeaways (to verify before citing): (1) task diversity and difficulty targeting: FrogNano re-generates tasks at ~50% then (0, 0.5] solve rate for the current policy, shifting from bug fixes (85% → 41%) to features/refactors/perf; ProMax is mostly multi-file refactors. (2) data curation: Arctic-SWE LLM-judge filtering, rewriting ambiguous issues, strengthening loose tests (strengthened suites beat raw). (3) stability: reward only on explicit submission, cap rollout staleness, T=1.0 sampling, monitor rollout-vs-trainer logprob mismatch, token-level IS clipping; the 4B still peaked and lost 8.6 pts after, so keep checkpoint selection. (4) FrogNano: 32 tasks x 8 per update, drop zero-variance groups, no KL, length penalty on successful runs only, budget-cut correct runs get 0.5. (5) harness strongly matters for small models (dedicated edit tool), not changeable for us; train bash-only edit idioms. (6) reward hacking via git history at scale (Arctic: 5% → 99% without countermeasures); we scrub future history and mask history reads. (7) TTS gains reported separately from pass@1.
Sources: https://arxiv.org/abs/2609.07925, https://arxiv.org/abs/2610.24914, https://arxiv.org/abs/2608.09802, https://arxiv.org/abs/2602.03411, https://arxiv.org/abs/2508.03501, https://huggingface.co/agentica-org/DeepSWE-Preview, https://huggingface.co/papers/2606.28436, https://huggingface.co/AxiaoDBL/qwen3.5-4b-swebench-sft

## Recipes read in full (2026-11-19, ~17:00 UTC), against ours
| | FrogNano 4B (2609.07925, App. A.1) | Arctic-SWE 4B (2610.24914) | DeepSWE 32B (Together blog) | Ours (RL v7/v8) |
|---|---|---|---|---|
| Updates | 5 x 200 = ~1,000; iter 1 (200 updates) base 39.4 → 48-49 | peak 64.2 at 250, 62.0 at 340, ~60 from 200-440; 4B then −8.6 over 200 | 200 steps, 23 → 42 | 25 (v7) + 10 (v8) |
| Batch / step | 32 x 8, 1 Adam step, LR 1e-6, β (0.9, 0.98), wd 0.1, clip 1 | 32 x 5 / 16 x 8, CISPO (IS weight ≤ 2), AdamW β2 0.98, no KL | 64 x 8, GRPO++ (LOO, no KL, clip-high, mask overlong) | 16 x 8, 1 step, LR 1e-6, β2 0.98 |
| Training sampling | T 1.0, top-p 1 | T 1.0 | n/a | T 0.6 |
| Training budget | 75 turns / 64k (iters 1-4), then 150 / 131k | 100 turns, 131k | 100 steps eval; 20-min generation timeout | 250 steps, 48k |
| Reward | binary; correct but budget-cut 0.5; success-only log-length penalty from iter 3; drop zero-variance groups | binary, gated (0 for no submit / repeated calls / bad format / budget out; −1 in curated runs) | binary, overlong masked | binary + loop gate |
| Speed | async, policy lag 1-3, 1 node 8 x B200 | 11.6 min/update, lag ≤ 4, 1 node 8 x B200 | 64 H100 x 6 days | 45-60 min/update (vLLM restart 3-8 min + rollouts 12-60 min + learner ~5 min), sync, 2 x 8 H100 |
| Mismatch | — | FP32 recurrent state etc.: KL 3e-4 → 1.2e-4; system fixes alone insufficient | — | 2.3e-4 (rl-v9 update 0) |
Main gap: update count (10-40x). Their gains accrue over ~200 updates (~+10 pts per 200 from base); we can afford ~30-60 more in the remaining time.

## Wider survey (18 sources, 2026-11-19 evening; full text read for FrogNano, Arctic-SWE, Nebius, SWE-Master; others abstract/blog)
| Source | Model | Method | Key numbers |
|---|---|---|---|
| FrogNano 2609.07925 | Qwen3.5-4B | async DPPO, 32x8, LR 1e-6, T 1.0 untruncated, 75 turns/64k then 150/131k, ~1,000 updates, synthetic tasks at ~50% solve | V 39.4 → 61.5 (own harness); mini-SWE-agent 43.8 → 56.4 |
| Arctic-SWE 2610.24914 | Qwen3.5-4B/9B | async CISPO, T 1.0, 100 turns, gated reward, staleness ≤ 4, FP32 recurrent state | 4B V 47.4 → 64.2 peak at step 250, −8.6 after; 9B 56.2 → 65.7 |
| Nebius 2508.03501 | Qwen2.5-72B | RFT (error-masked) then DAPO, G=10, LR 1e-6, T 1.0 with NO top-k/top-p/min-p, 40 → 80 turns, >100 iterations, 128 H200 | V 11.4 → 20.5 (RFT) → 35.7 → 39.0. Top-k/min-p sampling broke IS ratios → degraded after 5-10 iterations; discarding long runs removed loop negatives → more looping |
| SWE-Master 2602.03411 | Qwen3-4B, Qwen2.5-Coder-32B | 60K teacher SFT then GRPO (LOO, no KL, clip-high), 32x4, LR 1e-6, T 1.0, 150 turns | 4B SFT 27.6 → RL 33.4; 32B 57.8 → 61.4. Zero reward for truncated runs → collapse; forced submit at 0.5x fixed it |
| DeepSWE (Together) | Qwen3-32B | GRPO++ (LOO, no KL, clip-high, mask overlong), 64x8, 200 steps, 64 H100 x 6 days | V 23 → 42 (59 TTS). SFT-initialized RL didn't improve after 100 iterations |
| Dockerless 2606.28436 | Qwen3.5-9B | execution-free verifier reward, GRPO | V 59.6 → 62.0, Multilingual 41.3 → 50.0, Pro 32.3 → 35.2; env-based reward 0.2-1.5 better |
| LEGO-RL 2608.17393 | Qwen3.5-35B-A3B | harness-native GSPO, trainer-side logprob recompute matched to rollouts (corr > 0.99) | V +5.8 to +9.4 across 3 harnesses |
| SWE-Protégé 2602.22124 | Qwen2.5-Coder-7B | SFT + RL penalizing loops, asks an expert | V 42.4 (with expert) |
| SWE-Lego 2601.01426 | 8B / 32B | SFT only, 32k tasks hybrid real+synthetic, error masking, curriculum | 8B V 42.2 (49.6 TTS@16) |
| Skywork-SWE 2506.19290 | 32B | SFT on 8k trajectories, no saturation with data | V 38.0 (47.0 TTS) |
| SWE-smith 2504.21798 | 32B | SFT on synthetic tasks (50k, 128 repos) | V 40.2 |
| R2E-Gym 2504.07164 | 32B | SFT + hybrid verifiers | V 34.4 (51 TTS) |
| Kimi-Dev 2509.23045 | 72B | agentless RL as skill prior, light agent SFT | V 60.4 agentless, 48.6 agent |
| SWE-RL 2502.18449 | Llama3-70B | RL with patch-similarity reward | V 41.0 |
| Socratic-SWE 2606.07412 | ? | self-evolving tasks from own traces | V 50.4 after 3 rounds |
| SWE-TRACE 2604.14820 | 4B | SFT + rubric process reward + TTS | V ~39-41 (snippet) |
| Lean4AgenticRL 2610.22448 | 9B / 27B | process rewards via Lean4 workflows | +9.9 avg over base (no V given) |
| QwenGyre 2609.33848 | large | elastic async RL for very long horizons | infra: 1.8x speedups |
Recurring practice: unbiased sampling for RL (T 1.0, no top-k/top-p) or logprobs recomputed to match the sampler; binary reward; budget-cut runs handled (0.5x or forced submit, not discarded); difficulty filtering to mixed tasks; 100-1,000 updates; RL gains on an already-good small model typically +2-6 pts on Verified.
**Our mismatch:** rollouts at T 0.6 / top-p 0.95 / top-k 20, but `training/trainer.py:135` takes log_softmax at T 1 over the full vocabulary, so RL v7-v9 optimized a different policy from the one that sampled (and is evaluated). Nebius saw exactly this kind of mismatch degrade training after 5-10 iterations.
