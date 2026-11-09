# SFT, imitation learning, and SFT-plus-RL for coding agents

Provenance: web research to 2026-11-02, no cluster or run data used. Paper and card values were extracted through a summarizing fetch tool, so spot-check any table value against the source before quoting it in a report. All scores are self-reported by their authors unless stated otherwise. I found no independent replication of any of them. "Verified" means SWE-bench Verified (500 tasks) and "Multilingual" means SWE-bench Multilingual (300 tasks).

## What did SWE-Gym, SWE-smith, and similar works report for SFT on agent trajectories?

### Takeaway
SFT gives the largest measured gains in this literature, but they depend heavily on the starting score. Weak bases gained about 9 to 50 points, depending on data volume (Qwen2.5-Coder-7B 1.8 to 10.6 on 491 trajectories; Qwen2.5-Coder-32B 6.2 to 57.8 on tens of thousands). Strong bases gained about 10 (Qwen3-Coder-30B 51.6 to 61.7; a community Qwen3.5-4B fine-tune 44.8 to 55.0). Qwen3.5-4B already starts near 45% in published runs, so gains on weak bases should not be used as forecasts.

### Cited Findings

**SFT results.** "Traj." is the number of training trajectories. Scores are Verified Pass@1 (%) unless noted.

| Work (date) | Base | Teacher / harness | Traj. | Base score | After SFT | Eval limits and comparability |
|---|---|---|---|---|---|---|
| [SWE-Gym](https://arxiv.org/html/2412.21139) (2024-12, rev. 2025-06) | Qwen2.5-Coder 7B / 14B / 32B | gpt-4o and Claude 3.5 Sonnet, OpenHands | 491 successes | 1.8 / 4.0 / 7.0 | 10.6 / 16.4 / 20.6 | OpenHands (bash plus editor), 100 turns, 32k context |
| [SWE-smith](https://arxiv.org/html/2504.21798) (2025-04) | Qwen2.5-Coder 7B / 32B | Claude 3.7 Sonnet, SWE-agent | about 5,000 (at most 3 per task) | not given in the text read; 32B base was [6.2 under OpenHands](https://arxiv.org/html/2602.03411v2) | 15.2 / 40.2 | 3 tools, 75 steps, $2 cap, temperature 0 |
| [mini-coder](https://rdolmedo.github.io/blogs/minicoder.html) (2025-09, blog) | Qwen3-4B | Qwen3-Coder-30B (itself 33.2), mini-swe-agent | 400k on SWE-smith issues | 4.0 | 26.8 | **Bash-only, closest interface to Track A**; turn limit not stated |
| [Revisiting DAgger](https://arxiv.org/html/2605.12913) (2026-05) | Qwen3-4B / Qwen3-8B | Qwen3-Coder-30B, OpenHands | 684 on SWE-Gym | 11.2 / 7.7 | 22.9 / 23.4 | **Denominator is 466**: 34 Matplotlib tasks excluded |
| [SWE-Master](https://arxiv.org/html/2602.03411v2) (2026-02) | Qwen3-4B / Qwen2.5-Coder-32B | MiniMax-M2 and GLM-4.6, R2E-Gym | "about 60K instances" in text; Table 1 lists 12,567 with one cell blank | 32B: "below 10", 6.2 | 27.6 / 57.8 | 3 tools, 150 turns, 128K context |
| [SWE-Zero / SWE-Hero](https://arxiv.org/html/2604.01496) (2026-04) | Qwen2.5-Coder 7B / 14B / 32B | Qwen3-Coder-480B, OpenHands | 300k execution-free, then 13.2k executed | not given | 52.7 / 60.8 / 62.2 | 4 tools, 100 rounds, 128k context; scores exclude git hacking |
| [Scale-SWE](https://arxiv.org/abs/2602.09892) (2026-02) | Qwen3-30B-A3B-Instruct | [DeepSeek V3.2](https://huggingface.co/datasets/AweAI-Team/Scale-SWE/blob/main/README.md) | 71,498 | [22.0](https://arxiv.org/html/2606.16038) | 64 | Interface and limits not stated on the card |
| [Open-SWE-Traces](https://arxiv.org/html/2606.16038) (2026-06) | Qwen3-30B-A3B (Coder variant) | MiniMax-M2.5 and Qwen3.5-122B, OpenHands and SWE-agent | 207,489 | 51.6 | 61.7 (no-think) | **250 turns**, 256k context, 3-run mean |
| [Orchard-SWE](https://arxiv.org/html/2605.15040) (2026-05, v3 2026-07) | Qwen3-30B-A3B-Thinking | MiniMax-M2.5 and Qwen3.5-397B, mini-swe-agent and OpenHands | 107,185 | 22.0 | 64.3 | Harness has bash, file editing, and submission; 62.1 under OpenHands |
| [qwen3.5-4b-swebench-sft](https://huggingface.co/AxiaoDBL/qwen3.5-4b-swebench-sft) (undated community card) | **Qwen3.5-4B** | Teacher not named, mini-SWE-agent | 2,784 train | 44.8 (224/500) | 55.0 (275/500); "Raw RFT" variant 51.0 | Single configuration, no isolating ablations, data source and repo overlap not stated |

**Published base scores for the target model.**
- Qwen3.5-4B: 44.8% under [mini-SWE-agent](https://huggingface.co/AxiaoDBL/qwen3.5-4b-swebench-sft) and 45.2% under [Uni-Agent's ReAct agent](https://uni-agent.readthedocs.io/en/latest/benchmark/inference.html) (Avg@1, 100 turns, 64K context). The Uni-Agent docs warn to consult the recipe before comparing rows.
- Turn and context budget matters a lot. Qwen3.5-9B moves from [53.8 at 100 turns and 64K to 63.8 at 200 turns and 128K](https://uni-agent.readthedocs.io/en/latest/benchmark/inference.html) in the same ReAct agent.
- The same page gives Qwen3.5-9B 51.0 under Claude Code at 200 turns and 128K, against 63.8 under ReAct.

**Data volume.**
- SWE-smith: [500 trajectories gave 28.2, about 5,000 gave 40.2](https://arxiv.org/html/2504.21798) (32B).
- SWE-Zero-14B: [42.1 at 4k samples, 49.1 at 150k](https://arxiv.org/html/2604.01496).
- SWE-Master: [57.8 at 60K, with a plateau beyond 48K](https://arxiv.org/html/2602.03411v2).
- SWE-Gym: resolve rate [kept rising up to 491 trajectories, with no saturation](https://arxiv.org/html/2412.21139).

**Training settings and compute.**
- Qwen3.5-4B fine-tune: [full-parameter, 2 epochs, 1,392 optimizer steps, LR 1e-5, 65,536 max sequence length, 2 x A100 80GB, about 17 hours](https://huggingface.co/AxiaoDBL/qwen3.5-4b-swebench-sft).
- Open-SWE-Traces: [LR 1e-5 to 1e-8 cosine, batch 32, 131,072 context, 3 epochs](https://arxiv.org/html/2606.16038).
- SWE-Master: [5 epochs, 80K context, LR 5e-5 to 5e-6, batch 256, tool output masked from the loss](https://arxiv.org/html/2602.03411v2).
- SWE-smith: [LR 5e-5, 3 epochs, 32768 context, 2 to 8 H100s](https://arxiv.org/html/2504.21798).

**Decontamination.**
- SWE-smith's text [does not describe filtering against SWE-bench test repos](https://arxiv.org/html/2504.21798), and its Flask case study used a test repo.
- [SWE-Master](https://arxiv.org/html/2602.03411v2), [SWE-Hero](https://arxiv.org/html/2604.01496), and [Open-SWE-Traces](https://arxiv.org/html/2606.16038) do not describe repo-level exclusion in the text read. [On-policy expert corrections](https://arxiv.org/html/2512.14895) handles overlap only at instance level.
- [DeepSWE](https://www.together.ai/blog/deepswe) (2025-07) does state that it filtered Verified repos such as sympy.

**Unstable base numbers.** Qwen3-Coder-30B scores [33.2 in mini-coder](https://rdolmedo.github.io/blogs/minicoder.html) (2025-09) and [51.6 in Open-SWE-Traces](https://arxiv.org/html/2606.16038) (2026-06), under different harness settings.

### Inferences
- Absolute scores across these rows are not comparable. Steps, context, tool set, and denominator all differ. Only within-paper gains are usable, and even those are bounded by each paper's harness.
- A realistic SFT forecast for Qwen3.5-4B is single-digit to about +10 points. The only direct data point is one unverified community card, so treat this as a prior and not a target.
- Published gains may be inflated relative to this project, because most of the large corpora describe no repo-level exclusion and this project requires it. The size of the effect is unknown.
- Throughput estimate from the Qwen3.5-4B card: 2,784 x 2 epochs over 34 GPU-hours is about 164 trajectory passes per GPU-hour. Eight GPUs at that rate give about 31k passes per day, so 10k trajectories for 3 epochs takes about one day. This assumes linear scaling and similar trajectory lengths, and is not a measurement.

### Gaps
- No published result uses EvalScope's `swe_bench_toolcall` harness. Nothing here predicts base Qwen3.5-4B's score under Track A.
- The Qwen3.5-4B card's lineage is inconsistent (it lists both Qwen3.5-4B-Base and Qwen3.5-4B), and its teacher, repos, and step limit are unstated. I could not assess it for contamination.
- SWE-Master's Table 1 does not reconcile with its "about 60K" figure, and I did not find the Qwen3-4B base score in the text read.

## How is an expert trajectory set generated, can it be converted to one `bash` tool, and what are the licensing limits?

### Takeaway
A suitable set may already exist. NVIDIA's Open-SWE-Traces (CC BY 4.0) has `minisweagent` splits, and the two rows I sampled in v1.2 define a single `bash` tool and use the same `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` sentinel as Track A. It must still be filtered against the exclusion list, and I could not run that overlap check. Avoid Claude-generated and OpenAI-generated trajectories because of terms-of-use risk.

### Cited Findings

**How sets were built.**
- SWE-smith: Claude 3.7 Sonnet under SWE-agent, 75 steps and $2 cap. [17,906 attempts gave 6,457 successes (36%) on 8,686 tasks](https://arxiv.org/html/2504.21798), capped at 3 per task to reach about 5,000. Total expert cost is not stated. Task generation [cost $1,360](https://arxiv.org/html/2504.21798).
- SWE-Gym: [gpt-4o and Claude 3.5 Sonnet at several temperatures and limits, 491 successes; gpt-4o resolved only 4.55 to 7.71% of the full set](https://arxiv.org/html/2412.21139). It also quotes frontier costs of "$1 or more per task."
- Open-SWE-Traces: [MiniMax-M2.5 for thinking traces and Qwen3.5-122B for non-thinking; 65,244 of the trajectories resolved, about 40.6% pass rate; repos limited to MIT, Apache-2.0, or BSD](https://arxiv.org/html/2606.16038).
- SWE-Hero: [Qwen3-Coder-480B teacher; execution-free stage produced 1M+ trajectories, filtered to 600k, 300k used](https://arxiv.org/html/2604.01496). Its parser pruned 35% of rollouts for attempted execution.
- Per-task cost reference: [median $0.54 for direct Sonnet 3.7 and $1.24 for Sonnet 4.5](https://arxiv.org/html/2602.22124), measured at 75 steps in SWE-agent.

**Common filters.**
- Test-file edits, empty patches, incomplete runs, and tool-use anomalies, plus an AST scanner for git hacking: [Open-SWE-Traces](https://arxiv.org/html/2606.16038).
- Exactly one tool call per turn, and fewer than three editor errors: [SWE-Hero](https://arxiv.org/html/2604.01496).
- Over 80K tokens or 100 turns pruned, plus dropping issues that are always or never solved across 3 to 12 rollouts. That difficulty filter [raised SFT from 54.2 to 57.8](https://arxiv.org/html/2602.03411v2).
- Per-task cap: SWE-Gym's 7B test [peaked at a cap of 2](https://arxiv.org/html/2412.21139) (9.7% versus 7.7% at cap 3), though this is a small sample.

**Success filtering conflicts across papers.**
- Including unresolved trajectories helped in Open-SWE-Traces: [Verified 55.3 to 58.1 and 57.7 to 59.8; Multilingual 40.5 to 47.6 and 49.6 to 57.1](https://arxiv.org/html/2606.16038).
- Orchard's [credit-assignment SFT beat resolved-only, 61.2 versus 59.3](https://arxiv.org/html/2605.15040).
- SWE-Hero [did not exclude by resolution](https://arxiv.org/html/2604.01496).
- On-policy expert corrections found the opposite: [no filtering dropped the score from 40 to 36.4 (32B) and 17 to 11 (7B)](https://arxiv.org/html/2512.14895).

**One-`bash` availability.**
- Open-SWE-Traces card: [CC BY 4.0, about 1.14M rows, 97.9 GB; v2.0 `minisweagent` split has 103k rows; rows carry `repo`, `license`, and `resolved` fields; source tasks are Scale-SWE and SWE-rebench-V2](https://huggingface.co/datasets/nvidia/Open-SWE-Traces).
- v1.2 `minisweagent` rows [define one `bash` function, name the teacher in `metadata.teacher_model` (Qwen3.8-27B in row 0), and end with the sentinel](https://datasets-server.huggingface.co/first-rows?dataset=nvidia/Open-SWE-Traces&config=v1.2&split=minisweagent). Sampled repos were `python-distro/distro` and `ros-infrastructure/rosdep`.
- mini-swe-agent's [default config uses a bash-only loop and `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`](https://raw.githubusercontent.com/SWE-agent/mini-swe-agent/main/src/minisweagent/config/default.yaml). That default uses `mswea_bash_command` text blocks, unlike the function format in the dataset rows.
- Orchard describes mini-swe-agent's tool set as ["bash execution, file editing, submission"](https://arxiv.org/html/2605.15040), which is a looser description than the config above.

**Conversion.**
- SWE-smith [converted function calls to XML for its student](https://arxiv.org/html/2504.21798). Open-SWE-Traces [mapped framework logs into role, content, and tool_calls fields](https://arxiv.org/html/2606.16038). Both are schema mappings and neither rewrites editor calls as shell commands.
- Switching harness has a measured cost, reported in the failure-mode section below.

**Licensing.**
- Anthropic [Commercial Terms D.4 (effective 2025-06-17)](https://www.anthropic.com/legal/commercial-terms) bars accessing the services "to build a competing product or service, including to train competing AI models" without approval. The [SWE-smith trajectories are Claude 3.7 Sonnet outputs](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories), though the dataset is labeled MIT.
- OpenAI's [terms of use](https://openai.com/en-GB/policies/terms-of-use/) prohibit using output "to develop models that compete with OpenAI." I confirmed this through search results only, as a direct fetch returned 403.
- Open teachers: [Qwen3.5-122B is Apache-2.0](https://huggingface.co/Qwen/Qwen3.5-122B-A10B) and self-reports 72.0 on Verified. [Qwen3-Coder-480B is Apache-2.0](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct). [GLM-5 is MIT](https://huggingface.co/zai-org/GLM-5) but about 750B. [MiniMax-M2.5 is "modified-mit"](https://huggingface.co/MiniMaxAI/MiniMax-M2.5), and the license text was not retrievable.
- Scale-SWE is [CC BY 4.0, but only 20k tasks and 71k trajectories are released so far](https://huggingface.co/datasets/AweAI-Team/Scale-SWE/blob/main/README.md).

**Do not use.** [tarsur385/swebench-verified-trajectories](https://huggingface.co/datasets/tarsur385/swebench-verified-trajectories) contains mini-swe-agent trajectories for all 500 Verified instances, so it is test-suite data under the project's rule.

### Inferences
- Reusing `minisweagent` traces fits the deadline better than generating new ones. Generating 17,906 expert attempts at SWE-smith's scale would cost at most about $36k at the $2 cap, or roughly $10k using the Sonnet 3.7 median as a rough per-attempt figure. Neither is a reported total.
- If new trajectories are needed, the clean route is to self-host an Apache-2.0 teacher such as Qwen3.5-122B and run it natively inside the Track A harness, since that avoids conversion and terms risk. Teacher throughput on 8 to 16 H100s is unmeasured here.
- Native generation beats converting editor-based traces. Rewriting `str_replace` as `sed` or heredoc would create action patterns no real model produced, and no paper validates it.
- Even the `minisweagent` traces need their prompts swapped for Track A's exact system prompt, and the submission step checked. Track A prints the sentinel followed by a patch, which may differ from the traces.
- Using Open-SWE-Traces would add a third training source to the two in CLAUDE.md, so it needs the same exclusion-list check and a recorded decision. CC BY 4.0 also requires attribution if derived data is published.
- The terms-of-use question for third-party MIT-labeled Claude traces is unsettled, and this note is not legal advice. Since open-teacher traces exist, the simplest course is to avoid the question.

### Gaps
- Repo overlap between Open-SWE-Traces and the test repos is unverified. The Hugging Face filter endpoint returned 503 for `sympy/sympy` and `caddyserver/caddy`, and the card and paper do not mention exclusion. It should be computed from the `repo` column at build time.
- Licenses of the v1.1 to v2.0 teachers (Qwen3.8-27B, Qwen3.8-Flash-Next, DeepSeek-V4-Flash-0731, Qwen3.6-27B) were not checked. Some may be hosted-API models with their own terms.
- The card's version row counts (v1.0 at 151k) do not reconcile with the paper's 207,489.
- I only sampled two rows, from v1.2. The format of v2.0 and the rest of the split is unverified because the viewer failed.
- No source reports the total dollar cost of an expert trajectory set, or measures editor-to-bash conversion.

## What evidence exists for DAgger or interactive correction, relabeling, offline RL, or distillation for agents?

### Takeaway
DAgger-style collection has the best direct evidence on small models: 3.6 to 3.9 points beyond on-policy distillation in one paper on 4B and 8B students, plus a 3.6-point gain (40.0 versus a 36.4 re-evaluation of the baseline) in another. Both are single-paper, self-reported results, and neither used a one-`bash` harness. I found no coding-agent evidence for trajectory relabeling or classical offline RL.

### Cited Findings

**[Revisiting DAgger](https://arxiv.org/html/2605.12913) (2026-05).** The closest match to this project's scale. Teacher Qwen3-Coder-30B, OpenHands, SWE-Gym with 100 held out, 512 tasks per iteration for 5 iterations, 4 A100s. The denominator is 466 tasks.

| Method | 4B Verified | 8B Verified | 4B holdout | 8B holdout |
|---|---|---|---|---|
| Base | 11.2 | 7.7 | 5.0 | 2.0 |
| GRPO | 11.6 | 8.2 | 8.0 | 4.0 |
| SFT | 22.9 | 23.4 | 15.0 | 12.0 |
| On-policy distillation | 23.4 | 26.2 | 16.0 | 16.0 |
| DAgger-style | 27.3 | 29.8 | 17.0 | 19.0 |
| AggreVaTe-style | 24.5 | 27.3 | 16.0 | 17.0 |

Its DAgger-style method runs the teacher on each turn with probability `β_i = max(0.6, 1.0 - 0.2(i-1))`, and the teacher labels every visited state. The student's reverse KL rebounded to about 0.126 under SFT, and stayed near 0.10 under both DAgger variants.

**[On-policy expert corrections](https://arxiv.org/html/2512.14895) (2025-12).** The student rolls out a prefix and the expert takes over, with the student portion masked from the loss.
- 32B with Claude 3.7 expert: 40.0 versus 36.4 for SWE-smith's baseline re-evaluated by the same authors (40.2 as originally published).
- 7B with SWE-agent-LM-32B as an open expert: 20.8 Verified, 17 Lite.
- Ablation: no masking gives 31.8 versus 40 (32B), while it makes no difference at 7B (17 versus 17).
- The "No training 31.2" row for 32B appears to be an already-trained student rather than the raw base, because raw Qwen2.5-Coder-32B is [listed at 6.2 under OpenHands](https://arxiv.org/html/2602.03411v2). This is unresolved.
- It also warns that too many trajectories from a single instance hurt performance.

**[SCoRe](https://arxiv.org/html/2509.14257) (2025-09, v3 2026-07).** Student-led correction, up to 5 attempts per task. No coding benchmark, only math, factual, and search. SCoRe-RL 52.3 versus BC 43.0 and BC plus GRPO 48.2. Deep search: 30.5 versus 22.8 and 22.2. It argues against plain DAgger's full trust in the teacher, but did not measure DAgger.

**Distillation at scale.** See the table in the first section. [Orchard](https://arxiv.org/html/2605.15040) reports on-policy distillation on Qwen3.5-35B at 69.3 from a 61.4 base, though whether it started from an SFT checkpoint is not stated. [SWE-Master](https://arxiv.org/html/2602.03411v2) reports a continued-SFT step that cut input tokens by 23.7% with resolve rate flat (61.4 versus 61.0).

**[SWE-Protégé](https://arxiv.org/html/2602.22124) (2026-02).** An expert-as-a-tool method reaching 41.0 to 42.4 on 7B, but it adds an `ask_expert` tool at inference.

**Execution-free data.** [SWE-Hero](https://arxiv.org/html/2604.01496) reports that a large execution-free stage before executed training helped: 62.2 versus 55.7 going straight to executed training, and 44.1 versus 30.8 on Multilingual (32B).

### Inferences
- DAgger is the strongest published method for small models, but it needs a live teacher during every iteration. A self-hosted teacher plus sandboxes competes with the student for the same 8 to 16 GPUs.
- With 12 days, DAgger-style is best treated as a stretch after plain SFT works. It reuses the same rollout infrastructure as RL, so building RL first lowers its marginal cost.
- SWE-Protégé's method cannot transfer, because CLAUDE.md forbids adding tools in Track A.
- The gains above were measured from weak bases (7.7 to 11.2). The DAgger margin on a 45% base is unknown.

### Gaps
- No trajectory-relabeling or hindsight result for coding agents turned up, and no offline RL result (CQL, IQL, or similar) on agent trajectories. This reflects my searches and is not proof of absence.
- No human-in-the-loop correction study on LLM coding agents was found.
- DAgger compute cost in wall-clock or GPU-hours is unreported, beyond 4 A100s.

## What evidence compares SFT alone, RL alone, and SFT followed by RL? Is warm-starting consistently better?

### Takeaway
SFT followed by RL usually beats SFT alone, by about 2 to 6 points on Verified, but it is not universal and Multilingual can regress. RL alone from a weak small base achieved almost nothing in the one direct small-model comparison. DeepSWE is the main counterexample: RL alone worked and its SFT warm-start did not, though at about 64 H100s for 6 days.

### Cited Findings

**SFT then RL, Verified Pass@1.**

| Work | Model | SFT | SFT + RL | RL budget |
|---|---|---|---|---|
| [SWE-Master](https://arxiv.org/html/2602.03411v2) | Qwen3-4B | 27.6 | 33.4 (+5.8) | GRPO, 32 problems x 4 rollouts per batch, 150 turns; steps and GPUs not reported |
| [SWE-Master](https://arxiv.org/html/2602.03411v2) | Qwen2.5-Coder-32B | 57.8 | 61.4 (+3.6) | As above |
| [Orchard](https://arxiv.org/html/2605.15040) | Moderate SFT checkpoint | 48.1 | 50.1 (+2.0); Multilingual 22.0 to 28.7 (+6.7) | Up to 150 steps, about 2k tasks |
| [Orchard](https://arxiv.org/html/2605.15040) | Qwen3-30B heavy SFT | 64.3 | 67.5 (+3.2); **Multilingual slightly regressed** | As above |
| [SWE-Protégé](https://arxiv.org/html/2602.22124) | Qwen2.5-Coder-7B | implied 34.8 and 39.6 | 41.0 (+6.2), 42.4 (+2.8), and 30.6 or 30.8 (+1.2) | 100 SWE-Gym tasks, 6 rollouts, 160 steps, single 8-GPU node |

**RL alone.**
- [Revisiting DAgger](https://arxiv.org/html/2605.12913): GRPO from the base moved 11.2 to 11.6 (4B) and 7.7 to 8.2 (8B), against SFT's 22.9 and 23.4. Holdout moved 5.0 to 8.0 and 2.0 to 4.0.
- [DeepSWE](https://www.together.ai/blog/deepswe) (2025-07): Qwen3-32B, RL only, about 4.5K R2E-Gym tasks, 64 H100s for 6 days, 200 steps, reached 42.2 over 16 runs. A figure shows 23 to 42 but its caption and text disagree on the dataset. **SFT warm-starts from Claude Sonnet trajectories did not improve after 100 iterations and were dropped.** SWE-smith and SWE-Gym data showed limited gains and a high solve-none rate.
- [Orchard](https://arxiv.org/html/2605.15040) on Qwen3.5-35B: 61.4 base to 69.1 (BAR), 69.3 (OPD), 69.7 (RPR). The text [does not say](https://arxiv.org/html/2605.15040) whether this started from the base or an SFT checkpoint, and describes it as "61.4% base."

**Iterative self-improvement often fails.** SWE-Gym's on-policy rejection sampling [dropped Lite from 15.3 to 8.7](https://arxiv.org/html/2412.21139), and its MoatlessTools 32B stayed at 19.7 from 19.0 across two iterations.

**Non-coding.** [SCoRe's](https://arxiv.org/html/2509.14257) BC plus GRPO beat BC on math and factual (48.2 versus 43.0) but not deep search (22.2 versus 22.8).

**What RL fixes.** On [SWE-Protégé](https://arxiv.org/html/2602.22124), repeated-action runs fell from 31.0% after SFT to 0.8% after RL, and tokens fell about 40%, in only 160 steps. That is mostly behavior cleanup and not new capability.

**Warnings about the sequence.**
- Orchard: heavy SFT ["places the policy on a sharper mode"](https://arxiv.org/html/2605.15040), and oversaturating on imitation "tends to drive it into a narrow imitation regime" that on-policy gradients struggle to escape (the second statement is from its GUI section).
- Loss masking conflict: [DeepSWE](https://www.together.ai/blog/deepswe) says masking truncated trajectories prevents reward collapse. [SWE-Master](https://arxiv.org/html/2602.03411v2) says the same masking caused reward decline and collapse in its setup, and instead forced submission when the budget ran out.
- SWE-Master's early RL had [about 20% of trajectories truncated, 24.3% of which would have resolved](https://arxiv.org/html/2602.03411v2).
- Sampling needs selected tasks: Orchard keeps [only tasks where the SFT model's pass rate is in (0, 0.5]](https://arxiv.org/html/2605.15040).
- Other pipelines follow the same recipe: [OpenThinkerAgent-8B-RL](https://huggingface.co/open-thoughts/OpenThinkerAgent-8B-RL) (9,437 SFT pairs, 5,000 RL tasks) has no published Verified score for that checkpoint per a [third-party mirror](https://huggingface.co/zurichquants/OpenThinkerAgent-8B-RL).

### Inferences
- For this deadline, SFT first and a short RL stage second has the best risk profile. SFT carries the expected gain. Short RL looks mostly useful for cutting loops and improving submission behavior, and is a modest add-on of about 2 to 6 points.
- Qwen3.5-4B starts much higher than the 4B base in Revisiting DAgger (11.2), so that paper's near-zero RL-alone result may not apply. Orchard's Qwen3.5-35B result suggests RL may have more traction on stronger Qwen3.5 bases, if it really started from base. This is the most useful unresolved question, and only an experiment on this model can settle it.
- Warm-starting is not "consistently better" in a strict sense, since no paper runs a controlled SFT-versus-SFT+RL-versus-RL-alone comparison on one model with a fixed budget. Evidence favors it but is largely observational across papers.
- Since Multilingual is half the target, heavy SFT should not be pushed to maximum before RL, given Orchard's regression. A moderate SFT checkpoint is worth keeping as an RL starting candidate.
- A 64-GPU, 6-day RL-only recipe is not reachable with 8 to 16 GPUs in 12 days. SWE-Protégé's single-node RL is the only reported run near this project's scale, and its total time was not stated.

### Gaps
- No controlled three-way comparison on coding agents was found.
- GPU-hours for RL are mostly unreported (SWE-Master, Orchard).
- Whether the Orchard Qwen3.5 RL results used SFT is unknown.
- Reward hacking under RL was not analyzed in Orchard's text read.

## How well do SFT or RL gains transfer across languages?

### Takeaway
Python-only SFT does transfer on modern models, but multilingual training data adds much more: about 14 points on Multilingual in Open-SWE-Traces, without hurting Verified. RL transfer is inconsistent. Training data for Ruby appears to be missing from the sources checked.

### Cited Findings
- **Python-only versus full corpus**, [Open-SWE-Traces Table 5](https://arxiv.org/html/2606.16038): Multilingual 33.2 to 47.6 (think) and 43.1 to 57.1 (no-think). Verified 54.9 to 58.1 and 58.6 to 59.8. The base checkpoint for this ablation is not named explicitly.
- **Best multilingual gain**: [Qwen3-Coder-30B 33.5 to 57.1 on Multilingual under MSWE-agent, 48.4 under MOpenHands](https://arxiv.org/html/2606.16038). The [ACL Anthology version (EMNLP Findings, 2026-10)](https://aclanthology.org/2026.findings-emnlp.131/) instead states 60% Verified and 46.2% Multilingual. This is a real discrepancy, so check versions before citing.
- **Python-only transfer**: [SWE-Hero](https://arxiv.org/html/2604.01496) reaches 44.1 / 42.2 (32B), 37.5 / 38.4 (14B), and 29.2 / 27.9 (7B) on Multilingual, with and without execution. No Multilingual base is reported. Going straight to the executed stage gave only 30.8 (32B).
- **Python-only transfer failing on older models**: [SWE-agent-LM-32B 8.4 versus base 6.5 on Multilingual, while Claude 3.7 scored 43](https://arxiv.org/html/2504.21798), despite 40.2 on Verified. It sometimes wrote Python-style syntax into non-Python files.
- **RL transfer**: [Orchard](https://arxiv.org/html/2605.15040) reports +6.7 on Multilingual from a moderate checkpoint and a slight regression from a heavy one. Scores are 51.0 Multilingual against 64.3 Verified.
- [Scale-SWE-Agent 45.2 Multilingual](https://arxiv.org/html/2606.16038), and a [baseline Qwen3-Coder-30B at 35.0](https://uni-agent.readthedocs.io/en/latest/benchmark/inference.html) under Uni-Agent ReAct (200 turns, 128K).
- **Multilingual training data**:
  - Open-SWE-Traces: [Python 48,179; Go 46,834; TypeScript 36,897; JavaScript 29,360; Rust 21,735; Java 13,176; PHP 10,323; C 683; C++ 302](https://arxiv.org/html/2606.16038). No Ruby.
  - [SWE-smith collection](https://huggingface.co/collections/SWE-bench/swe-smith) has separate py, go, rs, cpp, java, js, php, and ts datasets. Listed figures, unlabeled on the page: go 8.21k, rs 5.31k, cpp 5.12k, java 7.47k, js 6.07k, ts 5.03k, py 50.9k. A search summary reads them as task instances, and the PHP figure is unclear.
  - [SWE-rebench-V2-PRs](https://huggingface.co/datasets/nebius/SWE-rebench-V2-PRs): 126,300 samples across many languages, as seen in search results.
  - The original [SWE-smith dataset card](https://huggingface.co/datasets/SWE-bench/SWE-smith) is no longer actively updated and recommends the language-specific sets. Its description says 50,137 instances and 128 repos, while the viewer shows 59,136 rows and 222 repos.
- **Test suite languages**: [JavaScript, TypeScript, C, C++, Go, Java, PHP, Ruby, Rust](https://arxiv.org/html/2504.21798).

### Inferences
- The Multilingual gain is likely to come mostly from multilingual trajectories. SWE-Gym alone (Python-only) is unlikely to be enough.
- Multilingual tasks are where a Python-only pipeline loses the most, so non-Python data should be included from the first SFT run. Filtering must be strict, because CLAUDE.md notes SWE-smith overlaps some test repos.
- C and C++ are thin and Ruby looks absent from the traces. Scores there probably rely on transfer, and per-language reporting would reveal this.
- Multilingual has 300 tasks across 9 languages, about 33 per language, so per-language gains will be noisy. This matters for how uncertainty is reported.

### Gaps
- No source reports per-language gains.
- No published Qwen3.5-4B score on Multilingual was found.
- Whether SWE-smith's language-specific sets include trajectories, and their overlap with the 41 test repos, is unverified.
- Repo-level filtering may remove a larger share of non-Python data, since popular repos are few. The size of this effect is unmeasured.

## What are the known failure modes of SFT for agents?

### Takeaway
The best-documented failures are repetitive loops, running out of budget before submitting, and harness-format coupling. Loops can persist or worsen after SFT, and short RL appears to reduce them strongly. Hallucination and degraded exploration are discussed mostly qualitatively, with no direct measurements found.

### Cited Findings

**Loops and budget exhaustion.**
- SWE-smith: [over 25% of SWE-agent-LM-32B trajectories have a repeated sequence of length 10+, versus under 4% for Claude 3.7; a length-10 repeat means an 89% failure probability; 53% of failures involve cost, call, or runtime limits](https://arxiv.org/html/2504.21798). A scaffold fix for repetition [lowered resolved to 38.4%](https://arxiv.org/html/2504.21798), so the authors suggest repetition may be a symptom of difficulty.
- SWE-Protégé: [31.0% of trajectories had repeated runs over 10 steps after SFT](https://arxiv.org/html/2602.22124).
- OEC: [stuck-in-loop was 58.0% of no-submission failures for the student, falling to 51.9% with OEC plus BC data](https://arxiv.org/html/2512.14895).
- Open-SWE-Traces: [loops in about 5 to 10% of runs under MOpenHands](https://arxiv.org/html/2606.16038).
- Mixed effects: SWE-Gym's 32B [Lite stuck-in-loop rose 16.7 to 18.1, and Verified empty patches rose 9.5 to 13.8](https://arxiv.org/html/2412.21139), even as the resolve rate rose.

**Harness format coupling.**
- [Open-SWE-Traces](https://arxiv.org/html/2606.16038): "switching agent frameworks incurs a consistent performance penalty." Cross-harness rows: MOH to MSWEA 56.0 to 53.9 and 56.9 to 55.9 (Verified), 43.4 to 38.8 and 46.9 to 43.6 (Multilingual). MSWEA to MOH 56.8 to 53.9 and 59.5 to 55.3 (Verified), 44.5 to 43.8 and 52.5 to 51.1 (Multilingual). The paper does not define the arrows, and the likely reading is training harness to test harness.
- [Orchard](https://arxiv.org/html/2605.15040): 64.3 under mini-swe-agent versus 62.1 under OpenHands for the same checkpoint.

**Thinking mode.** Distilled models [underperformed in think mode relative to no-think](https://arxiv.org/html/2606.16038), 59.3 versus 61.7 on Verified, 47.6 versus 57.1 on Multilingual.

**Teacher errors and tool hallucination.**
- [Qwen3.5-397B sometimes emits tool calls undefined in the OpenHands interface, so those trajectories are discarded](https://arxiv.org/html/2605.15040).
- [SWE-Hero's teacher sometimes attempted prohibited execution](https://arxiv.org/html/2604.01496). Both SWE-Hero and Open-SWE-Traces note teacher biases may be inherited.
- Small students may [fail to reproduce a teacher's plan](https://arxiv.org/html/2509.14257), with compounding errors growing as O(H²) in horizon (a theoretical argument).

**Correctness errors.**
- SFT has the [highest syntax or runtime error rate among trained methods, 20.3%](https://arxiv.org/html/2605.12913).
- In one OEC analysis, [wrong solutions were 44.7% and syntax errors 7.1% of submitted-but-unresolved patches](https://arxiv.org/html/2512.14895).

**Covariate shift and exploration.**
- [SFT's reverse KL rebounds while DAgger's stays near 0.10](https://arxiv.org/html/2605.12913).
- [Heavy SFT narrows the policy](https://arxiv.org/html/2605.15040).
- Data diversity: SWE-Gym found [too many per-task samples skew toward easy tasks](https://arxiv.org/html/2412.21139).

**Reward hacking inherited through data.**
- [Git hacking via `git log` or `git show`](https://arxiv.org/html/2602.03411v2) appears in SWE-Master, and SWE-Hero [removes later commits and reports scores excluding it](https://arxiv.org/html/2604.01496).
- SWE-Master reports 57.8 / 61.4 without the git tool and 57.0 / 58.4 with it.
- [Test-patch edits are filtered in two datasets](https://arxiv.org/html/2606.16038).
- [SWE-smith instances keep fail-to-pass tests in the repo at inference](https://arxiv.org/html/2504.21798), and the authors say they are not designed for evaluation.

**Context limits.**
- DAgger-style no-submission failures were [mostly context overflow, 57.5%](https://arxiv.org/html/2605.12913).
- SWE-Master notes [out-of-memory risk from long trajectories](https://arxiv.org/html/2602.03411v2).
- [Diminishing returns beyond 125 turns](https://arxiv.org/html/2602.03411v2) at its 128K context.

### Inferences
- Monitor from the start: loop rate, empty-patch rate, no-submission rate, context overflow, and test-file edits. These can move in the wrong direction while the resolve rate rises.
- Training on the Track A interface means some Track B penalty is expected. If the arrows above mean training harness to test harness, the published drops are about 1 to 5 points. This should not be reported as lost model gain. Training on `minisweagent` traces only matches Track A's tool interface, not its prompts.
- Evaluate think mode and no-think mode deliberately and fix the setting before baselining, given the large gap in Open-SWE-Traces. The eval-time setting must match the training traces' format, and changing it requires a new evaluation version.
- Filtering git hacking matters for this project because bash gives full git access. Verified scores that exclude hacking are not directly comparable to those that do not.
- SWE-smith's in-repo fail-to-pass tests make it a poor choice for validation, and potentially a source of test-peeking behavior in training. This should be checked in sampled trajectories.

### Gaps
- No study measures hallucination rate before and after SFT for agents. Available evidence is anecdotal or about teachers.
- No study directly measures "degraded exploration" after SFT beyond KL or the qualitative claims above.
- No study isolates harness overfitting to prompt text versus tool schema, and none tests a one-`bash` training set against OpenHands.
- OpenAI's post ["why we no longer evaluate SWE-bench Verified"](https://arxiv.org/pdf/2604.00362) appears as a link in that paper's annotations. I did not read it, or that paper's text, so the question of benchmark contamination is not covered here.
