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

### Recipe

Changes from v1, following published Qwen3.5-4B runs:
- Pool of screened tasks (solved 1 to 3 of 4 times by base) from SWE-Gym, SWE-smith (Go, Java, JS, Rust, TS, C++) and SWE-rebench-V2 (real issues, same languages plus PHP and C). Tasks retire once always solved, or never solved in three updates running.
- 16 tasks x 8 rollouts per update, temperature 1.0 with no top-p or top-k, 100-step limit, first 40k tokens trained (48k before update 7).
- Binary reward, leave-one-out advantage, token-mean loss, AdamW LR 1e-6 with beta2 0.98 and epsilon 1e-15.
- Images scrubbed of future history.
- Updates 0-6 used two rollout nodes and a separate learner node. From update 7 (2026-11-08, one-node limit), one node serves the policy, rolls out, and trains between rounds, keeping full-precision state in RAM with a copy on /home every 5 updates.
- Arm B (`configs/rl_v2_partial.json`): the same with partial credit for unresolved runs, 0.5 x share of fail-to-pass tests passing x (1 - share of pass-to-pass tests broken).
