# Published recipes on Qwen3.5-4B, compared with ours

Collected 2026-11-05. All scores are self-reported and unreplicated, none use EvalScope, and most select or validate on Verified, which we can't. Details came through a summarizing fetch tool, so check the source before quoting a number.

## RL

| Setting | [Arctic-SWE](https://arxiv.org/html/2610.24914) | [FC-SWE](https://arxiv.org/html/2610.07898) (GRPO arm) | [FrogNano](https://arxiv.org/html/2609.07925) | Ours, `rl-v1` |
|---|---|---|---|---|
| Verified | 47.4 to 62.0 at update 340; curated 65.0 at step 250, 55.6 by step 450 | 27.9 to 38.9 | 39.4 to 49.1 after 200 updates, 61.5 after five rounds | Not measured |
| Tasks | 3,606 to 7,500 | 4,518 | About 300 new per round | 40 |
| Task filter | Retire on first 8/8, or after three 0/8 in a row | No repo overlap with Verified | Target solve rate about 0.5 | Solved 1 to 3 of 4, no retirement |
| Rollouts per update | 16 x 8 = 128 | 16 x 8 = 128 | 32 x 8 = 256 | 16 x 8 until update 4, then 4 x 4 = 16 |
| Learning rate | 1e-6 constant | 1e-6 constant | Not stated | 1e-6 constant |
| Optimizer | AdamW, beta2 0.98, eps 1e-15 | Adam, beta2 0.999, eps 1e-8 | Not stated | AdamW, beta2 0.999, eps 1e-8 |
| Gradient clip | 1.0 (Appendix D) | 1.0 | Used, value not stated | 1.0 |
| Advantage | Group-centered, no std | Leave-one-out, divided by std | Divided by std | Leave-one-out, no std |
| Importance control | Masks tokens with ratio above 2 | Clip 0.2 and 0.28 | Masks tokens with change above 0.2 | None |
| Training sampling | T 1.0, no top-p or top-k | Not stated | Not stated | T 0.6, top-p 0.95, top-k 20 |
| Turn limit in training | 100 | 100 | 75, then 150 | 250 |
| Tokens in training | 131,072 per run | 65,536 | Not stated (eval 131k) | First 40,000 |
| Bad format | Ends the run, reward 0 or -1 | Token advantage -5 | Not stated | No penalty |
| Git history | Removed, network blocked | Not stated | Not stated | Removed from update 3, network open |
| Length penalty | None; ablation lost about 6.5 to 9.3 points | None | Success-gated, from round 3 | None |
| GPUs | 8 B200: 2 train, 6 serve, async | Not stated | 8 B200: 2 train, 6 serve | 16 H100: 8 serve, 8 train, synchronous |
| Time per update | 11.6 min after fixes (22 before) | Not stated | Not stated | 73 to 99 min at 128 rollouts |

Arctic-SWE's ablations (mean Verified %):
- Token mean 52.6 vs per-prompt mean 49.2.
- No std normalization 51.9 vs std 50.2.
- No length penalty 51.9 vs penalties 45.4 and 42.6.
- beta2 0.98 53.2 vs 0.95 51.9.

Its stability findings:
- Gated reward without a raw-token check plateaued at 74.5, then collapsed at epoch 42. With the check it held near 80.
- The public Prime-RL SWE example collapsed by epoch 11.
- Without history pruning, git-history use went from about 5% to 99% in 200 steps on the 9B.

FC-SWE's reported checkpoint is step 67, but that's the failure-conditioned arm, and it's selected partly on a Verified subset. The GRPO arm's step count isn't stated.

## SFT

| Setting | [Community card](https://huggingface.co/AxiaoDBL/qwen3.5-4b-swebench-sft) | Ours, `sft-v1-*` |
|---|---|---|
| Verified | 44.8 to 55.0 in mini-SWE-agent, teacher unnamed | Not measured |
| Traces | 2,784 | 3,165 and 2,681 |
| Epochs and steps | 2 epochs, 1,392 steps, about 4 traces per step | 1 epoch, 295 and 256 steps, about 10.5 traces per step |
| Learning rate | 1e-5 cosine, 5% warmup | 1e-5 constant, 20-step warmup |
| Max length | 65,536, split across 2 GPUs | 48,000 |
| Ordering | Short to long, in bins of 64 | Shuffled |
| Bad actions | 1,250 low-quality steps masked from the loss | Whole traces filtered |

[Open-SWE-Traces](https://arxiv.org/html/2606.16038) used 1e-5 to 1e-8 cosine, batch 32, 131,072 context and 3 epochs.

## What's inference, not evidence

- Sampling at T 0.6 and top-k 20 while taking gradients at T 1.0 biases the gradient. That's my reasoning. No paper tests it on this model.
- Which difference costs us most isn't measured anywhere.
