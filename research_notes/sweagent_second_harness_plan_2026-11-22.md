# Second harness: SWE-agent (plan, 2026-11-22)

Dhruv 2026-11-22: "after the current set of experiments are done, we can do another benchmark on SWE-agent".
Order: official rescore -> Python validation gold check -> RL v7b2 (2 nodes) -> SWE-agent runs.

- SWE-agent v1.1.0, commit 0f3acafacabc0def8cc76b4e48acb4b6cf302cb9, cloned to /fsx/dhruv.savot/src/SWE-agent,
  installed editable in /fsx/dhruv.savot/envs/sweagent (SWE-ReX 1.4.0).
- Stock, untuned, the same rule as OpenHands: base and final model (RL v8 u5) in the identical config.
  Verified: `config/default.yaml` (str_replace_editor + bash, function calling). Multilingual: stock
  `config/benchmarks/anthropic_filemap_multilingual.yaml`. Settings only to make it run: model served by our vLLM
  through litellm's OpenAI-compatible route, T 0.6 / top-p 0.95 / top-k 20, 250 model calls per task (our step budget).
- Smoke test on SWE-Gym validation tasks only, never on a test-suite task.
- Grading with the official swebench 4.1.0 harness (`evals/official_rescore.py` path), full denominators.
- These are test-suite runs: 4 runs (base / final x Verified / Multilingual), logged toward the team total, and
  they need the teammate's sign-off before launch.
