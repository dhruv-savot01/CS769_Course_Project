# SFT-then-RL recipes that work for small SWE agents (2026-11-16)

Context: RL v7 update 25 is our best checkpoint, and Dhruv chose it as the best on 2026-11-16. Updates 33 and 38 fell back on Python validation, from 36.0% to 31%. On top of that, update 38 brought back runaway reasoning. Dhruv asked what to do next, other than more GRPO from base, given the published SFT+RL work.

## What the papers did

| Work | Base | Recipe | SWE-bench Verified | Multilingual |
|---|---|---|---|---|
| SWE-Master (2602.03411) | Qwen3-4B-Instruct-2507 | SFT on ~60k instances (MiniMax-M2 / GLM-4.6 teachers, SWE-Gym + SWE-rebench + R2E-Gym), then GRPO | 27.6 SFT, 33.4 after RL | n/a |
| SWE-TRACE (2604.14820) | Qwen3-4B | 60k "shortest successful path" SFT corpus, then GRPO with a rubric process reward | 37.8 SFT; 36.2 execution-only RL; 38.9 rubric RL | n/a |
| SWE-Lego (2601.01426) | Qwen3-8B / 32B | SFT only: 18k validated trajectories (Qwen3-Coder-480B, real SWE-rebench PRs + synthetic bugs), error masking, 3-stage curriculum by turn count, 4 epochs, LR 1e-4 (8B), 128k context | 8B: 42.2 | n/a |
| Klear-AgentForge (2511.05951) | Qwen3-8B | SFT, then multi-turn RL, then merging | ~38-39 | n/a |
| SWE-Protégé (2602.22124) | Qwen2.5-Coder-7B | SFT + RL that explicitly penalises looping; asks a large expert sparingly | 42.4 (with expert calls) | n/a |
| SWE-Zero/Hero (2604.01496) | Qwen2.5-Coder | SFT only: 300k execution-free + 13k execution-backed trajectories from Qwen3-Coder-480B | 32B: 62.2 | 44.1 (Python-only training) |

## Takeaways for us

1. **Every strong small-model result starts from a large SFT on strong-teacher trajectories. RL on top adds +1 to +6 points.** SWE-Master's 4B gets +5.8 from RL, and SWE-TRACE's 4B +1.1, with execution-only RL even falling 1.6. Our RL from base got about +10 on Python and +7 on non-Python validation by update 25, then plateaued. That matches the papers: outcome-only RL has a limited ceiling on its own.
2. **Our SFT v1 differed from these recipes on every axis that matters:**

   | | SFT v1 | Published recipes |
   |---|---|---|
   | Trajectories | ~3k | 14k-60k |
   | Epochs | 1 | 4-5 |
   | Learning rate | 1e-5 | 5e-5 to 1e-4 |
   | Trajectory length | truncated at 48k tokens | 80k-128k context, whole trajectories |

   The looping we saw after SFT v1 fits "never saw a long run". So SFT v1 doesn't show that SFT fails.
3. **Fixes that pay off cheaply:**
   - Mask turns whose command errored (SWE-Lego: +2.0 on 8B).
   - Add semi-resolved trajectories (+1.2).
   - Curriculum by turn count (+0.4 on 8B, small).
   - Difficulty filter: keep tasks with mixed outcomes (SWE-Master: +3.6 on 32B).
4. **RL details that matter (SWE-Master):**
   - Leave-one-out advantage, no std normalisation, fixed-constant length normalisation.
   - Clip-higher, no KL.
   - A truncated run is forced to submit, with its reward halved. Masking truncated runs made their RL collapse.
5. **On difficulty, Dhruv's reading is consistent with the papers.**
   - They filter RL and SFT tasks to ones with mixed outcomes, and none of them push a 4B on tasks it never solves.
   - SWE-Lego's curriculum goes easy, then medium, then hard during SFT, with easier tiers kept in.
   - Our step at update 29 put 173 tasks base never solved into the RL pool. Two thirds of their rollouts never solved and gave no signal.
6. **Multilingual:** SWE-Hero reports that Python-only SFT transfers to Multilingual (44.1% at 32B). We can add SWE-smith Java/Go trajectories, but Python teacher data is the main lever.

## Public trajectory data (licences to confirm on the cards before use)

- `nvidia/SWE-Hero-openhands-trajectories`: 34k trajectories, 11.8k issues, Qwen3-Coder-480B, OpenHands, CC-BY-4.0.
- `nebius/SWE-rebench-openhands-trajectories`: 67k trajectories, 1,823 Python repos, Qwen3-Coder-480B, OpenHands v0.54, CC-BY-4.0 (per Nebius's blog).
- `SWE-Lego/SWE-Lego-Synthetic-Data` and `SWE-Lego-Real-Data`: 18k trajectories, Qwen3-Coder-480B. Licence not stated in the search results.
- `nvidia/Open-SWE-Traces`: already used for SFT v1.

All of these use OpenHands' tools (`str_replace_editor` etc.), while we train and evaluate with EvalScope's single `bash` tool. The traces need re-rendering into our format, as SFT v1's were, plus the usual exclusion check by instance and repo. Many SWE-rebench repos may overlap the test repos.

## Proposed next step (SFT v2, then short RL from it)

1. **Data:**
   - Start from SWE-Hero and nebius trajectories.
   - Exclusion filter by repo and instance, against both test suites and our validation repos.
   - Keep resolved trajectories plus semi-resolved ones.
   - Re-render to EvalScope bash-only format.
   - Keep whole trajectories, up to ~96k tokens, with no 48k cut.
   - Pick 10-20k trajectories, balanced by turn count.
2. **SFT:**
   - Train from base Qwen3.5-4B, since the papers all SFT the base first.
   - 3-4 epochs, LR ~5e-5 cosine.
   - Error-turn masking, 2-3 stage curriculum by turn count.
   - Estimate: 2-3B training tokens, roughly 40-60 H100-hours, about 5-8 h on one node.
   - Risk: our trainer's 48k window has to grow to ~96k (sequence/context parallel or more checkpointing).
3. **Validate** on the same 50+50 sets against base and update 25.
4. **RL, if time allows:**
   - 10-20 updates from SFT v2 with SWE-Master's details.
   - Pool restricted to tasks SFT v2 solves 1-6 of 8 times. No never-solved tasks.
5. **Fallback:** update 25 stays the checkpoint for the test suites if SFT v2 doesn't beat it on validation.
