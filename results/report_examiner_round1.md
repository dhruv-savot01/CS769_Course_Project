# Examiner round 1: findings on PROJECT_REPORT.md

Tags: [ERROR] factual error, [MISSING] detail absent, [WHY?] decision reasoning missing, [FLOW] structure. Severity H/M/L.

## Top 10 to fix first
1. OPD (teacher term) is listed under "What did not work", but it was part of the run that worked (#1).
2. The loop gate is credited with "almost all of the gain", but its penalty barely acted after update 7 (#2).
3. The final model was chosen against the project's own selection rule (#28).
4. RL v8 was stopped before its own validation came in, and RL v10 departed from the 50-hour plan without explanation (#29, #30).
5. No check of EvalScope's grading against the official SWE-bench grader is reported (#7).
6. The test runs used unscrubbed images while training and validation were scrubbed (#8).
7. The Python validation grader check never covered a validation task (#19).
8. The held-out set was never committed, contrary to the report (#45).
9. The configs no longer reproduce the final model, and the manifests lack checkpoint hashes, configs and seeds (#13, #14).
10. The final model's recipe is never stated in one place (#52).

## §0 Summary
1. [ERROR][H] OPD: §0 lists the teacher term (RL v5, v7, v8) as "a small or null effect". In rl-v7/update_N/learner.json it was active in every update 0-25 (opd_coef 0.25, opd_tokens 0.3-1.15M per update, mean gap -0.044 to ~0). RL v7b, the planned ablation, never ran, and §11.2 says OPD's contribution is unmeasured. Move OPD out of "did not work"; the final recipe includes an OPD term of unknown effect.
2. [WHY?][H] Loop gate: loop_tokens nonzero only in updates 0-7, 0 in 8-34; loop_gated 1-2 per update for u9-14, absent for u15-34. KL to base still rose 0.004 to 0.016 and OPD kept covering ~0.3-1.1M tokens per update. No ablation, so the attribution needs an argument or a softer claim.
3. [ERROR][M] "Rollouts sampled exactly as at evaluation" is not true: training rollouts had a 1 h cap (job_timeout_s 3600, max_infra_tries 1) and cut runs were dropped as crashes rather than counted as failures; training used a 48k window against 262k context at evaluation.
4. [ERROR][L] RL v3 did not use a 100-step limit (adaptive 150 to 250 steps).
5. [ERROR][M] Update counts off by one: update N's rollouts come from update_{N-1}/policy, so kept/update_25 is 26 Adam steps and v8 u5 adds 6. RL v9 is counted inclusively ("44 steps"), v8 u5 as "5 steps", "25 updates" elsewhere.
6. [ERROR][L] "Always submits a patch" overstated: 3 and 5 empty patches on the test suites, 32 of 293 on the held-out set.

## §1 Problem, scope and rules
7. [MISSING][H] Official grader check: CLAUDE.md requires checking EvalScope's grading against the official grader at pinned dataset revisions. No record of the check found; HF revisions of Verified and Multilingual not given.
8. [MISSING][H] Unscrubbed test images: test_v2_evalscope.json and baseline.json have no scrub_git_future, while validation and every RL config set it true (evals/baseline.py:557). §2.7 implies all sandboxes were scrubbed. Say whether test images still hold future history and whether base or trained models read it. build_rft.py's detector found 179 of 1,513 base resolved runs reading history.
9. [MISSING][M] Dhruv's 11-03 requests: 07:30 add C, C++ and Ruby via SFT; 09:37 "include Birdbench as well" after BIRD had been dropped, and the assistant budgeted BIRD traces; 09:42 assistant forecast +5-12 Verified / +1-6 Multilingual for RL alone. Say how resolved; compare forecast with outcome.
10. [WHY?][L] OpenHands drop decided on partial data; final numbers showed OpenHands +5.4 on Multilingual; never revisited.
11. [ERROR][L] §1.3 says "9 languages" but lists 8 entries (JS/TS combined).

## §2 Infrastructure
12. [MISSING][M] No compute accounting: GPU-hours for the final model and the project; wall-clock from RL v7 start to update 25.
13. [MISSING][M] Test run #5 manifest has only git SHA, dirty, host, job, start time and package versions; no checkpoint hash, config, seeds or dataset revision (all required by CLAUDE.md).
14. [ERROR][M] configs/rl_v8_stage2.json now says reward partial, partial_cap 0.1 (edited in place for RL v8b), so it no longer matches what trained v8 u5. rl_v10.json says T 1.0 but updates 0-2 ran at 0.6. All RL configs from v3 on are untracked; Appendix B presents them as the record.
15. [MISSING][L] Seeds never stated (trainer --seed, task sampler, vLLM).
16. [MISSING][L] Optimizer beta1 and weight decay not given.

## §3 Baseline
17. [WHY?][M] Base sweep reruns ran without the 30-minute command watchdog; test runs #2 and #5 had it throughout. Quantify affected base tasks; confirm image digests match across runs #1, #2, #5.
18. [MISSING][M] No per-language or per-difficulty test breakdown for u25 or v8u5 (Dhruv asked for difficulty buckets for this; u25 per-language table computed 11-18 08:31, e.g. Ruby 5->15, Java 6->18).

## §4 Validation
19. [ERROR][H] "43 of 44 checked" comes from task_checks_v{1,2,3}.jsonl: 48 tasks, 29 pandas and 19 dask, all RL v1 training tasks; none in swe_gym_selection_v1.txt (moto, mypy, dvc, hydra, pydantic, conan). Unless another check exists, the Python validation set was never gold/empty-checked.
20. [WHY?][M] TS, C, PHP and Ruby validation repos were frozen 11-07, after SFT v1's data was built 11-04 (TS+JS 880, PHP 80, C 12 traces). Was that data checked against the new repos? Same for the RL v1 pool and screening runs.
21. [MISSING][M] Why u25's full Python validation missed 22 tasks: started at Dhruv's 03:50 "first run the full validation set", stopped ~04:30 on 11-19 at 134/306 after a misunderstanding ("Why are you doing the full set validation step?"), three kills, requeued under the 50-hour plan, then cut to start RL v10. Give timeline and cause.
22. [ERROR][L] Power estimate dated 11-02 but first appears 11-11 ~12:26, repeated 11-13; why never done despite free time 11-20/21; §10 says "3+3" vs §4.3 "3 + 2 more".
23. [MISSING][L] Unexplained base figure "38/149 (34)" in §6.5.

## §5 Data
24. [WHY?][L] SFT v2 plan named SWE-Hero/nebius trajectories, but Open-SWE-Traces was used, no reason given.
25. [WHY?][L] Language scope contradicts itself (11-16 15:19 Dhruv listed C++ and Go as important; 11-17 19:07 "not an important language"). The final model trained on Python, Go and Java tasks only, yet Ruby, PHP and C/C++ improved on test; supports the reliability thesis and should be stated.

## §6 SFT
26. Covered by 9 and 20.
27. [ERROR][L] SFT v2 step-limit count is 75 in one place, 76 in another.

## §7 RL
28. [WHY?][H] Selection rule broken: the 11-19 rule (post_training_log.md:549) said update 25 stays final unless a checkpoint beats it with a CI above zero. v8u5's CIs (-4.7 to +6.0 Python, -0.7 to +11.3 non-Python) did not meet it. The assistant recommended u25 at 09:22; Dhruv overrode at 09:25. Report omits rule and override.
29. [WHY?][H] RL v8 stopped after u5 under a plan made 09:52-10:13 ("GRPO lived out its expectation"), before u5's validation (~13:00). The run that produced the final model was halted for an untested algorithm, on evidence (the "collapse") later corrected.
30. [WHY?][H] The 50-hour plan (post_training_log.md:527) specified 32x8 per update, partial cap 0.1, enlarged pool, from the better of u25 and v8u5 by full validation. RL v10 actually ran 16x8, binary reward with -1 for invalid submissions, the old pool, from u25. Report lists the plan only as "3. RL v10".
31. [WHY?][M] RL v10 switched to T 1.0 mid-run (Dhruv 19:44), contradicting Lesson 1, no recorded reasoning; the mid-run change confounds the run.
32. [WHY?][M] v8u5's full validation never rerun in the ~20 h before it was chosen, although item 1 of the plan.
33. [WHY?][M] RL v9 crossed its KL alert at u12 (0.058) but trained through u13 (0.090) and u14 until Dhruv stopped it. Was the alert seen?
34. [MISSING][M] RL v8 learner time fell from ~1,500 s (u0-3) to 239 s and 201 s (u4, u5) yet those logs still show 8 slow-kernel ("falling back") warnings each. Which kernels did the final model's steps use? u4-u5 timeline and the pause for ProMax after u3 unstated.
35. [MISSING][M] rl-v8/history.jsonl shows 7, 7, 8, 1, 4 test-touching patches in u0-4 (the final model's training) vs 21 across all 39 RL v7 updates. Were any rewarded or audited?
36. [MISSING][M] RL v1 pool size inconsistent: ~40 pandas/dask (§7.1) vs ~40-90 including bokeh (§7.2).
37. [WHY?][M] Validating only every 25 updates left u5-u20 and u30 unscored, limiting selection; not discussed.
38. [MISSING][L] Loop-gate test figures disagree: "77-86%, 0 of 37" (config comment) vs "55/150, 1 resolved" (post_training_log.md:266).
39. [MISSING][L] The step that produced u25 used only 80 rollouts and 43 examples.
40. [MISSING][L] No cause for ProMax's 96 gold-check sandbox build failures, or why model runs didn't hit them.

## §8 Test runs
41. [MISSING][M] Test run #5 restarts: two start attempts at 13:16 failed the 80 GB Docker check; a further crash at 15:22 UTC (docker info / nvidia-smi timeouts, ...failed1795188127.log), then a restart (manifest started 15:22:09Z). Not in the report or test_runs.md.
42. [MISSING][L] Test run #2 history: Docker timeout 17:15 on 11-16, early stop 17:28, a refused attempt on ip-10-0-130-183, KeyError 'USER' at the end of the 229-50 log.
43. [WHY?][M] u25 per-language test table shown to Dhruv 11-18 08:31, after which multi-file work and RL v9 followed; show explicitly that RL v8 and v9 designs rested on validation and screening only.
44. [ERROR][L] Final choice time 09:25 in the report vs ~09:30 in test_runs.md.

## §9 Held-out check
45. [ERROR][H] Not committed: report says "Built and committed"; last commit 8d5f910 (11-09). heldout_ml_v1.txt, heldout_ml_v1_sub20.txt, both held-out builders, paired_bootstrap.py and the 50-task validation lists are untracked.
46. [ERROR][M] Report says approval to delete images "not given", but Dhruv wrote 11-21 02:57 "No, delete Docker imahes"; 43 OpenHands containers were then removed on 150-127; on 232-187 the tool's safety check blocked deletion. Check whether these 43 are the same as the "~43 ponyc" containers mentioned.
47. [MISSING][M] Two of three held-out graders were new code with one gold check each. Pro at 0/80 for both models can't be told apart from a broken grader, and Python comes entirely from Pro.
48. [MISSING][L] The 14:20 UTC deadline that drove the 153-task subset is understated.

## §10-11 Results, conclusions, lessons
49. [ERROR][M] Lesson 4's "3k-12k traces" and "1.3x looping in all" don't match: SFT v3 had 4,287 examples; the 1.3x is a hypothesis; RFT v1 lost to base without extra looping.
50. [WHY?][M] "Too few optimizer steps" is a hypothesis presented as fact; counter-evidence RL v7 u26-38 got worse with more steps.
51. [MISSING][L] Final table needs a run-ID column.

## Structure and flow
52. [FLOW][H] One box with the final recipe: RL v7 u0-25 then RL v8 u0-5, with pool, sampling, window, LR, reward, loop gate, OPD status, kernels, Adam steps, nodes.
53. [FLOW][M] Glossary: uN/kept, pool, retire, screening, mixed task, loop gate, nudge, stage 2, pooled base, 50x3, OPD, k3, val50/valfull.
54. [FLOW][M] Results appear before setup (§2 incidents, §3.4, §4.3-4.4, §5.2 reference later RL work). A per-run table (hypothesis, change, result, why stopped) would help.
55. [FLOW][M] Six different Python base yardsticks; add a key table saying which each comparison uses.
56. [FLOW][L] Incomplete denominators (148, 149) used without saying how missing runs were handled.
57. [FLOW][L] Headline numbers repeated three times; long infrastructure narrative could move to an appendix.

Evidence used most: /home/cs769_dhruv/runs/rl-v7/update_*/learner.json, /home/cs769_dhruv/runs/rl-v8/history.jsonl, /home/cs769_dhruv/runs/task_checks_v3.jsonl, /home/cs769_dhruv/runs/workqueue/logs/090-test-v3-*.log, configs/{test_v2_evalscope,validation,rl_v8_stage2}.json, post_training_log.md lines 527, 549, 9.
