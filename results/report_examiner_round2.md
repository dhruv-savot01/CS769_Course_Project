# Examiner round 2: findings on PROJECT_REPORT.md

Verdict: complete enough; no full round 3 needed, one short polish pass on the new items below. Round 1: 52 FIXED, 3 PARTIAL (#17, #23, #54), 1 NOT DONE (#57, acceptable), #26 cross-reference only.

## Partial items
- #17: §3.2 still calls image digests "unverified". Verified: all 800 test-image digests in images.tsv are identical across runs #1, #2 and #5; state as fact.
- #23: "base 38/149" still unexplained but flagged in §0.3. Acceptable.
- #54: reading guide and §0.4 added; forward references remain and §8.6 comes before §8.5 (see N3).

## Rulings on the author's disputes (Appendix E.3)
- #34 (kernels): author right. rl-v8/update_4/learner.log warnings are all causal_conv1d_fn; update_3 had 8 causal_conv1d_fn + 8 chunk_gated_delta_rule. Updates 4-5 used fla attention.
- #46 (containers): author right. The 02:59 cleanup on ip-10-0-150-127 removed 43 OpenHands containers; orphaned ponyc containers are separate. Matching count is coincidence.
- #35 (test-touching patches): mostly right. RL v8 u0-4: 27 test-touching patches, 13 resolved (5 html-webpack-plugin with the injected bug in a spec file, 3 gluesql-71, 1 wasm-pack-162, 1 styled-components-196, 3 bigcache). For the three image tasks the edited files are inside each task's hidden test_patch, which the grader restores. Caveat: the grader restores only files listed in the hidden test patch (evals/grade_image_task.py:260-262), not every test file (see N6). bigcache unverified.
- #14 (rl_v10.json): accepted; its comment records updates 0-2 at T 0.6.
- #8 note: accepted. RL could still learn general habits like inspecting git history in scrubbed sandboxes; whether the gain is biased either way remains unknown.

## New issues
- N1 [FLOW][M] §1.4 table broken: the EvalScope-only paragraph was inserted between table rows; rows for 2026-11-20 10:07 and 20:04 follow it without a header. Move the paragraph below the table.
- N2 [FLOW][L] §1.5: bullets "The assistant applied this from the start... (22:54)" and "The failure-mode analyses used validation and training runs only" sit under "Test-suite images were not scrubbed"; they belong under "Checkpoints are chosen on validation only...".
- N3 [FLOW][L] §8.6 comes before §8.5; renumber.
- N4 [ERROR][L] §0 says the loop gate "fired on none in updates 14-33". rl-v7/history.jsonl: loop_gated is 1 at update 14, absent 15-34, fires again from 35. Should read "none in updates 15-34".
- N5 [ERROR][L] u25 full Python validation (§4.4, §7.13): per_task.csv has 237 graded (74 resolved, 156 failed, 7 empty) and 69 crashed (66 from the 22 never-run tasks + 3 real). Exactly 80 tasks have any graded result. Report says 240 results, 66 missing, paired on 81 tasks; fix and check the +4.9 (+0.4 to +10.3) paired figure's task set.
- N6 [ERROR][L] §7.9, §2.7: "the grader restores the repo's test files... a test edit cannot earn reward" is too broad; grade_image_task.py checks out only files in the hidden test patch. Reword; note all three audited edits were inside it.
- N7 [MISSING][M] §11.2 Limitations should add: official-grader check not done (§1.5); test images not scrubbed and future-history reads on test suites not checked (§1.5); Python validation set never gold/empty-checked (§4.1); held-out set and evaluation code uncommitted (§9.2).
- N8 [WHY?][M] Future-history aggregate check on test trajectories not done. Either run it (counts only) or say in §11.2 why not.
  - Orchestrator decision: NOT run. The project rule forbids reading test-suite trajectories; the report should say so in §11.2.
- N9 [ERROR][L] OPD token range: §0 and §0.1 say 0.3-1.15M per update, E.2 says 0.16-1.15M; update 8 had 156k. Use 0.16-1.15M everywhere.
- N10 [ERROR][L] "Languages with no training tasks at all" (§1.3, §8.6) not quite true: the RL v7 pool (rl-v5/pool.txt) holds swe_image ruby__bigdecimal-243 and mavlink__mavsdk-2595 (C++). Say "essentially none (one task each)" and list them in §1.3.
