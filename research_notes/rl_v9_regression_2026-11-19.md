# Why RL v9 underperformed (research agent, 2026-11-19; training/validation data only; literature from memory, unverified)

## Verified in our data
- **4 Adam steps per update on quarter-batches**: each minibatch loss normalised by its own tokens, so 4 full-size noisy steps. Per-minibatch grad norms 0.16-0.96 through update 12 (RL v8 single steps: 0.09-0.21), 0.78/1.27/0.59/2.34 at update 14. RL v9 update 10 = 44 Adam steps from RL v7 update 25 vs 5 for RL v8 update 5. RL v7 itself peaked at 25 single steps and collapsed by ~30.
- **Clipping never bound**: clip fraction 1e-6 to 4e-3, mean |ratio-1| 0.006-0.033.
- **KL penalty inert**: k3 KL to update 25: 0.0002 (u0), 0.0041 (u6), 0.033 (u10), 0.058 (u12), 0.09 (u13), roughly exponential; penalty gradient ~1% of the advantage signal at coef 0.01.
- **Drift to longer runs**: mean steps 87 → 108 (u10) → 125 (u11); trained tokens 1.4M → 2.33M (u14); 64k truncation back to 66-69 examples at u11/u13.
- **Late collapse on stage-2 tasks**: 81/128 (u10) → 50/104 (u12) → 35/120 (u13) → 32/128 (u14). The 19 multi-file tasks (8-24 rollouts/update, solve rates ~1/8 to 7/16) were too few to cause it.
- **Partial credit**: mild dilution only. ~50-55% of |advantage| on unresolved runs under binary and partial alike (structural); only 4.3% of |A| on tasks with no resolved run; resolved runs' mean advantage 0.34 → 0.27 (~20% less push to real solves). 534/1002 unresolved runs got partial reward (mean 0.39). No test-editing or reward hacking found (flagged patches were false positives).
- **64k**: truncated examples 43-69/update (48k, RL v8) → 25-46 (u2-u10); truncated failures still trained on a prefix as failures (`mask_limits: false`).

## Ranked causes
1. 4x Adam steps on noisy quarter-batches (high) - 2. no effective anchor (clip ~0, KL ~1% of signal; same issue) - 3. longer runs / truncation as a side effect (medium) - 4. partial-credit dilution ~20% (low-medium) - 5. multi-file tasks (low) - 6. 64k (low/neutral). Not a controlled ablation.

## Literature pointers (to verify before citing)
Binary outcome rewards: DeepSWE (Together AI 2025), Kimi-Dev (2509.23045), Nebius SWE RL (2508.03501, two-stage curriculum). SWE-RL (2502.18449) patch similarity. Multi-minibatch PPO with large batches: DAPO (2503.14476), Dr. GRPO (2503.20783); staleness: ScaleRL (2510.13786); single-step LOO: RLOO (2402.14740), REINFORCE++ (2501.03262). KL often dropped (DAPO, Dr. GRPO, DeepSWE); ProRL (2505.24864) uses KL with resets. Truncated runs masked ("compact filtering") in DeepSWE.

## Recommendation for RL v8's continuation
Keep one full-batch Adam step per update at LR 1e-6, no PPO minibatches, clip or KL; binary reward (or partial capped at 0.25 if wanted); 64k optional; consider masking truncated failures; validate every 5 updates and treat ~25-30 steps from update 25 as the horizon unless validation keeps improving. Any multi-step test: 2 minibatches at LR 5e-7, or larger batches.
