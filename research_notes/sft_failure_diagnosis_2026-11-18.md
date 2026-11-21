# Why our SFT runs loop (research agent, 2026-11-18; read-only, no test-suite data)

## Bottom line
No train/inference format or masking bug found: SFT and RL share one renderer (`data/build_sft.py` tokenize → `apply_chat_template(messages, tools=TOOLS)`, same `trained_positions` as `training/rl_examples.py`); thinking is kept in history in both; tool outputs and prompts are masked; trained span is thinking → `</think>` → content → `<tool_call>` → `<|im_end|>`. The looping is behavioural/optimisation, not rendering.

## Loop measurements (val50 Python, 150 runs each)
| Checkpoint | Runs with a 3-identical-command loop | Loop start step, median (p10/p90) | Runs with ≥4 identical in a row |
|---|---|---|---|
| RL v7 update 25 | 0 | – | 0 |
| Base | 32 | 79 (37/124) | 26 |
| RFT v1 epoch 2 | 28 | 53.5 (27/119) | 25 |
| SFT v2 epoch 2 | 67 | 56 (17/159) | 65 |
| SFT v3 epoch 1 | 86 | 33.5 (15/61) | 83 |
No looping SFT run resolved afterwards. Loops are verbatim self-repetition (same thought + same command, ~200x), mostly after normal output (66/86), not after failures.

## Teacher data vs our model
- Teacher traces are resolved-only and short: median 24.5 steps (v3), 32 (v2); p90 41/57; zero repeated consecutive commands, no "still stuck / recover" examples. Update 25's validation median is 86 steps.
- 22% of teacher turns have ≥2 parallel bash calls (our model: 0%); SFT models now emit them.
- Teachers write content text after `</think>` (our model: ~none); teacher thinking median ~90-120 tokens, p90 ~1k.
- mini-SWE-agent failure output lacks EvalScope's `[stderr]\nCommand failed with exit code N` text (not a loop trigger per the data).

## Ranked hypotheses
1. Resolved-only short traces teach a ~25-30-step script with no recovery; once off-script the model repeats. (Loop onset ≈ 1.3x teacher median length.)
2. Entropy collapse from SFT LRs 1e-5-5e-5 (RL uses 1e-6); verbatim repetition is a low-entropy signature.
3. Teacher-style mismatch for a 4B (parallel calls, content text, long thinking tails; learnability gap, arXiv:2502.12143).
4. Tool-output format mismatch (`[stderr]`): evidence against.
5. Rendering/masking bug: unlikely.

## Recommendation
Skip SFT as the main lever; use RL (RL v8). If an SFT arm is wanted: from update 25, ~55% update-25 own resolved runs weighted to long ones, ~35% teacher traces cut to single-call turns with thinking ≤300 tokens and no content text in EvalScope's failure format, ~10% loop-interrupted examples; LR 2e-6 cosine, 1 epoch / 30-40 steps, save every 10 steps; stop at the first checkpoint whose Python val50 step-limit rate exceeds 5/150 or whose resolved drops below 54/150; then RL with the loop gate.

Sources: Open-SWE-Traces card (huggingface.co/datasets/nvidia/Open-SWE-Traces), arXiv:2502.12143 (small models' learnability gap), SWE-Master arXiv:2602.03411, SWE-Lego arXiv:2601.01426, Xu et al. arXiv:2206.02369 (repetition). Abstracts only; recipe numbers from research_notes/sft_then_rl_recipes_2026-11-16.md.
