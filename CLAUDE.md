# CS769 Course Project: Long-Horizon RL for Coding Agents

## Goal

Post-train **Qwen3.5-4B** with long-horizon agentic RL so it gets as close to state of the art as possible on coding-agent benchmarks, and keep every step a reproducible pipeline.

This is Project 2A (Coding Agents track). The brief names BharatGen's foundation models, but **Qwen3.5-4B is our final target model**. BharatGen is background only.

**Deadline:** everything finished by 2026-11-22 (Dhruv on 2026-11-16; earlier 2026-11-21, set 2026-11-11). Keep about 2 days of it for the final test-suite runs. The aim is a publishable result. Prefer the simplest approach that produces a defensible result by then.

**Status (2026-11-25):** the project is complete and all compute is released. The final model is RL v8 update 5 (RL v7 updates 0–25, then RL v8 updates 0–5). Against base at T 0.6 it gains +21.8 on Verified and +22.3 on Multilingual. Base does much better at T 1.0 (test run #6), so the gain over base at its best setting is **+4.4 on Verified and +3.3 on Multilingual**. Report that as the headline. Seven test-suite runs are logged. `results/PROJECT_REPORT.md` has the full write-up (§0, with the post-course checks in §12), and `results/post_training_log.md` is the lab log. Add commands and a code map here as they come to exist, and don't document anything that doesn't exist yet.

## Commands

```bash
sbatch scripts/baseline.sbatch                                  # full baseline, both suites and harnesses
SUITES=swe_gym IDS=a,b,c sbatch scripts/baseline.sbatch         # smoke test, no test-suite tasks
RUN_DIR=/path/to/run sbatch scripts/baseline.sbatch             # resume, or add a node to a running baseline; pass the same SUITES and IDS
TRAJECTORIES=/path/to/smoke/run sbatch scripts/load_test.sbatch # compare serving settings
scripts/docker_hub_login.sh --check                             # Docker Hub account and pulls left
```

```bash
DATA=/path/to/data OUT=/path/to/out sbatch -w <node> scripts/train.sbatch          # SFT; a restart resumes from <out>/latest
CONFIG=configs/validation.json SUITES=swe_gym IDS=@configs/tasks/swe_gym_selection_v1.txt RUN_DIR=/path MODEL_PATH=/path/to/checkpoint sbatch -w <node> scripts/baseline.sbatch  # score a checkpoint on validation
IDS=/path/to/list OUT=/path/to/results.jsonl sbatch -w <node> scripts/check_tasks.sbatch  # real fix passes, empty patch fails
```

Nodes are scarce, so work runs through a queue on nodes we already hold (`evals/node_worker.py`):

```bash
# A work item is a JSON file in /home/cs769_dhruv/runs/workqueue/pending, run in name order:
#   {"argv": [...], "env": {...}, "after": "<shell command>", "min_docker_gb": 100}
MAX_NODES=6 scripts/holders.sh            # keep up to 6 holder jobs working the queue; idle holders give their node back after 20 minutes
echo <job id> >> /home/cs769_dhruv/runs/workqueue/adopt.txt   # a running evaluation job hands its node to the queue when its own run ends
ROOT=/home/cs769_dhruv/runs/rl-v4 scripts/score_kept.sh       # queue 50-task Python and non-Python validation for each policy an RL run keeps
scripts/queue_val50.sh <name> <policy dir>                    # the same for one checkpoint
python data/build_rft.py --out /home/cs769_dhruv/runs/rft-v1/data   # the base model's own resolved runs, filtered, for rejection-sampling SFT
python data/build_rl_pool.py --out /home/cs769_dhruv/runs/rl-v2/pool.txt   # RL pool from screening (solved 1-3 of 4)
```

RL v2 (`training/rl_loop.py`) runs as three queue items: a coordinator and optional rollout workers (`--worker`), each serving the policy on its own GPUs, plus a learner (`training/trainer.py --learner-dir`) on a node that needs no Docker disk. `--colocate-learner` instead trains on the coordinator between rollout rounds.

`evals/baseline.py` is the scheduler, configured by `configs/baseline.json`. It writes `progress.txt` and `metrics.tsv` in the run directory, and `evals/summarize.py` turns results into scores over the full denominators.

## Scope

**In scope**
- Containerized, execution-graded training environments
- Training tasks and environments whose tool interface matches the evaluation harness
- Async trajectory collection and distributed training
- Long-horizon RL algorithms
- An evaluation pipeline that runs the two benchmarks below in both harness tracks

**Out of scope for now**
- Comparing against other models
- BIRD, which was dropped on 2026-11-02
- All other benchmarks in the brief, including security (Cybench, CVE-Bench, etc.), research engineering (KernelBench, PaperBench, etc.), and the rest of the core group
- General Agents track benchmarks

These two suites are a starting point, so keep the environment and evaluation interfaces general enough to add more suites later. Don't build support for a suite until it's in scope.

## Benchmarks

| Suite | EvalScope benchmark | Size | Task | Mode | Graded by | Role |
|---|---|---|---|---|---|---|
| SWE-bench Verified | `swe_bench_verified_agentic` | 500 | Resolve GitHub issues in 12 Python repos | Multi-turn agent | Fail-to-pass and pass-to-pass tests | Test |
| SWE-bench Multilingual | `swe_bench_multilingual_agentic` | 300 | The same task across 41 repos (EvalScope's docs say 42) and 9 languages | Multi-turn agent | Fail-to-pass and pass-to-pass tests | Test |

- Use the `_agentic` SWE-bench variants only. The non-agentic `swe_bench_verified` gives the model oracle context and a single turn, so it doesn't measure agent behavior.

### Never train on held-out data

This is the project's most important rule, because breaking it invalidates the results.

- Don't use the SWE-bench test suites for RL training, reward shaping, curriculum design, few-shot prompts, or memory and retrieval content.
- Keep a machine-checked exclusion list of instance IDs and repos. Training-set builds must fail if they overlap with it.
- Run the SWE-bench test suites only to evaluate a checkpoint chosen in advance, and log every run so the number of test runs can be reported. Select SWE-bench checkpoints on validation tasks held out from the training sources.
- **SWE-bench training and validation repos must not overlap with any test repo.** Instance-level exclusion isn't enough, because a task from the same repo at a later commit can contain a test instance's fix. The exclusion list therefore holds repos as well as instance IDs.
- Subsets and variants of the SWE-bench test suites count as the test suites. That includes Verified Mini, Lite, and the oracle variants, so none of them can serve as validation or smoke-test data.
- Prompts and harness behavior must not be tuned by reading test-suite trajectories.

### Training data sources

Use only public or synthetic data, and check every source against the exclusion list. We can create our own data whenever it helps, without asking first.

| Source | Size | License | Notes |
|---|---|---|---|
| `SWE-Gym/SWE-Gym` | 2,438 tasks, 11 Python repos | MIT | No repo overlap with either SWE-bench test suite |
| `SWE-bench/SWE-smith` | 59,136 synthetic tasks, 222 repos | MIT | Includes non-Python repos, but **some overlap with test repos** (`caddyserver/caddy`, for example) and must be filtered |

## Success criteria

**We only care about the model's gain:** how much the trained model beats base Qwen3.5-4B on each benchmark, with both run in the **same harness and budgets**. Report that gain separately for each harness (see below).

Don't count a difference between harnesses as model gain. Frontier agents and other models are not comparison targets. Their scores may appear as context only, labeled as published or externally produced.

### Reporting rules
- Use each suite's official grader and metric, at a pinned dataset version.
- The denominator is the full suite. Crashes, timeouts, and empty patches count as failures.
- Fix the limits (turns, wall-clock, tokens) before evaluation and report them.
- Report uncertainty across seeds or by bootstrap over instances, not just a point estimate.

## Evaluation harnesses

**Tests now run in EvalScope only (decided 2026-11-02).** Track B describes the OpenHands baseline, which is kept for the record.

The original plan ran every checkpoint in both:

| Track | Harness | Purpose |
|---|---|---|
| A: minimal | EvalScope native agent | Primary result. Harness features can't inflate the gain |
| B: full harness | OpenHands, stock and untuned | Shows whether the gain holds in a realistic harness |

### Track A: EvalScope
- `swe_bench_toolcall`, the default agent strategy for SWE-bench, gives the model **one `bash` tool** inside a per-instance Docker container with a default cap of 250 steps. The model submits by printing `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` followed by its patch.
- **Don't add harness features to raise scores.** That includes planners, retrieval, memory, context-management layers, and custom tools. Changes to the system prompt or agent settings need a new evaluation version.
- Pin `evalscope` (1.14.1 was the latest on PyPI on 2026-11-01; earlier runs used 1.12.0) and `swebench==4.1.0`, which its docs require.
- **EvalScope drops crashed samples from its score.** With `ignore_errors`, a crashed task disappears from both predictions and report (smoke job 52227 reported 1/2 when the true result was 1/3). Never quote its report directly: compute scores against the full task list and count missing tasks as failures.
- **Sandbox limits:** `ms_enclave` defaults to 4 GB of memory and 2 CPUs per container. These apply to both harnesses and may cause kills on heavy tasks, so set them explicitly before any baseline and record them.
- Before relying on it, check that EvalScope's grading matches each suite's official grader.

### Track B: OpenHands
- OpenHands is the second harness, used as an already well-built coding harness. **We don't tune it.** Tuning a harness would pollute the result, so run it stock at a pinned version and record its configuration.
- Base and trained models must run in the identical version and configuration.
- EvalScope has no built-in OpenHands runner. Use OpenHands' own evaluation repo, `OpenHands/benchmarks` (MIT), which has `swebench`, `swebenchmultilingual`, `swegym`, and `swesmith` directories. Check that its grading matches Track A's, and that it counts crashed tasks as failures.
- OpenCode was tried first and dropped. Its smoke results (job 52227) don't carry over.
- **Settings needed to run it locally, none of which change what the model sees:** `IMAGE_TAG_PREFIX` set to the SDK's short SHA, because its local build path otherwise fails on every SWE-bench task; its own `HF_DATASETS_CACHE`, because its `datasets` 3.0.1 can't read a cache made by EvalScope's 4.8.4; and the model URL set to the Docker gateway, because its containers can't reach the node's IP.
- **`evals/shims/uv` serves one prebuilt copy of OpenHands' source package.** Its stock `uv build --sdist` step collides with itself when builds run concurrently. The contents match, and the agent isn't affected.
- **`--n-critic-runs 1`** replaces the default of 3, which could spend up to 750 steps instead of the 250-step budget.
- **Stuck runs are model failures:** OpenHands' stuck detector ends runs where the model keeps repeating itself and reports no prediction. These count as failures under their own `agent_stuck` outcome, not as crashes.

## Target model

`Qwen/Qwen3.5-4B`, checked against its Hugging Face config on 2026-11-01:

- Apache-2.0, not gated
- `qwen3_5` / `Qwen3_5ForConditionalGeneration`, a multimodal class (`image-text-to-text`), though we only need text
- 32 layers, hidden size 2560, `max_position_embeddings` 262144

Pinned to revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, stored in `/fsx/dhruv.savot/CS769_Models/Qwen3.5-4B` (9.3 GB). Serve it with vLLM 0.30.0 using `--tool-call-parser qwen3_coder --reasoning-parser qwen3`.

## Pipeline

The reference loop is policy step → tool dispatcher → tools run in the sandbox → environment step.

1. **Task data:** build training and validation tasks from sources that don't overlap with the test suites, with a manifest for each split.
2. **Environments:** one sandbox per task, built reproducibly, with execution-based rewards.
3. **Harness:** training uses Track A's interface by default: one `bash` tool, the same prompts, and the same submission protocol. Shell, file editing, search, tests, and git all happen through `bash`. Track B then tests whether the gain transfers.
4. **Rollouts:** async workers, a curriculum-aware task sampler, and a batched inference pool (the reference design uses SGLang).
5. **Learner:** distributed training with weight transfer back to the inference pool.
6. **Evaluation:** one entry point that takes a checkpoint and suite, runs the chosen harness, and produces graded results.

Frameworks and algorithms aren't chosen yet. Candidates from the brief are GRPO, RLOO, REINFORCE++, PPO, and OPSD. Choose by experiment and record the reasoning.

### Problems the design must address
- Sparse, binary test-based rewards
- Credit assignment over trajectories of 50 to 200+ tool calls
- Repository-scale context management, which the model itself must learn since Track A won't do it
- Multi-turn debugging and self-correction
- Slow, costly environment steps
- Curriculum by task difficulty and repository complexity

### Reward hacking
Treat this as a threat to the training signal, not an edge case. Agents may edit or delete tests, special-case outputs, or tamper with the grader.

- Run grading outside the agent's control, using a clean copy of the tests restored after the agent finishes.
- Keep the expected answers and grader out of the sandbox.
- Monitor for it: track test-file edits and similar patterns throughout training, and audit samples of high-reward trajectories.

## Data storage

Datasets don't go in this repo or on GitHub. They live in one umbrella folder outside the repo, with each split kept separate, and get published to Hugging Face:

```
<DATA_ROOT>/        # outside the repo, set through config
  train/
  validation/
  test/             # read-only for everything except evaluation
```

- Default `<DATA_ROOT>` is `/fsx/dhruv.savot/CS769_Datasets`. Never hardcode it, since teammates may use another path.
- The repo holds only what's needed to rebuild or fetch data: build scripts, manifests, the exclusion list, and pinned Hugging Face revisions.
- Training code must not be able to read `test/`. Pass it only the split it needs.
- Confirm with the team before each Hugging Face upload, and check the source dataset's license first. Uploads are outward-facing.

## Earlier work outside this repo

Reuse this tooling instead of rebuilding it, and bring what we use into this repo so it's pinned.

- `/fsx/dhruv.savot/swebench_evals/evalscope/`: the EvalScope run scripts, including sliding-window image handling (`prepull_images.sh`, `task_images.py`), the 30-minute per-command limit (`command_timeout.sh`), and `INCIDENTS.md`. Read that file before running SWE-bench.
- `/fsx/dhruv.savot/eval_reports/`: results for other models on Multilingual.

**These reports contain test data and per-task results, including Multilingual tasks.** Never feed them into training, prompts, or harness tuning. Base Qwen3.5-4B hasn't been evaluated in them, so we still need that baseline.

## Team and shared benchmarking

There are two of us, sharing one compute allocation. Research can run in parallel, but **benchmarking is shared**:

- One shared evaluation config, one results table, and one test-run log.
- Test-suite runs count toward a **single team-wide total**, because selecting among either person's runs is still selection on the test set.
- Coordinate test-suite runs before launching them, since they use shared compute.
- Compare approaches only on results from the same evaluation version.

## Reproducibility requirements

Any reported number must be regenerable from the repo and a run manifest.

- Everything is driven by version-controlled config, with no hand-edited run parameters.
- Pin dependencies with a lockfile (`uv` is available), plus model revisions, dataset revisions, and container images by digest.
- Set and record seeds, and note where full determinism isn't achievable (async rollouts, for example).
- Each run writes a manifest: git SHA, a dirty-tree flag, config, versions, seeds, and checkpoint hashes.
- Store trajectories so results can be audited.
- Every reported result traces back to a run ID. Keep a results table that links each number to its run.
- Each pipeline stage can be run on its own, and a small smoke-test config exercises the whole pipeline end to end.

## Cluster constraints

Observed on 2026-11-01. Re-check before relying on them.

- **Login node:** no usable GPU. Don't run training or inference here. Submit through Slurm.
- **GPUs:** the `dev` partition has nodes with 8x H100, and it's shared. **Our limit is 1 node (8 GPUs) at any one time, counting every job we have running (Dhruv, 2026-11-15, after root cancelled our extra nodes three times for another user's job; it was 3 from 2026-11-14, 2 from 2026-11-09).** Earlier limits of 1, 3 and 6 nodes no longer apply. Free nodes don't change that, and going over needs Dhruv's approval first. Make scale a config value.
- **Slurm's idle state doesn't mean the GPUs are free:** on 2026-11-02 most nodes listed as idle had all 8 GPUs held by processes outside any allocation, and `--exclusive` doesn't prevent this. Check `nvidia-smi` on a node and pin it with `sbatch -w`. `evals/baseline.py` and `evals/load_test.py` stop at startup if the GPUs are busy.
- **Reservations can take a node mid-job:** a new reservation cancelled running jobs on 2026-11-02 (`CANCELLED by 0`). Check `scontrol show reservation` before pinning a node.
- **Slurm allocates whole nodes:** a job requesting 1 GPU or 1 CPU still gets all 8 GPUs and 192 CPUs (seen on jobs 52127, 52142, and 52227). Partial nodes can't be combined, so a job should use every GPU it holds. Memory is the one exception: it's allocated as requested.
- **Spreading across nodes:** Qwen3.5-4B uses one GPU per server, so inference can run as independent per-GPU replicas behind a load balancer (`lb_proxy.py` from earlier work). Docker images are per node, so sandboxes on each node need their own images.
- **Storage:** `/fsx` is shared and nearly full (about 340 GB free of 43 TB on 2026-11-01). Check free space before large downloads, set retention for checkpoints and trajectories, and keep them out of git. Budget about 200 GB for this project, mostly checkpoints.
- **`/fsx` can be too full for checkpoints even when `df` shows free space:** on 2026-11-04 every storage target had about 1-4 GB free with about 90 GB free overall, and real model weights failed with `No space left on device` in every layout tried. Test writes with random data, because zeros compress away and appear to succeed. Checkpoints go on `/home/cs769_dhruv` instead, a separate filesystem visible from compute nodes (512 TB, 470 TB free). `/home/<user>` is a link back to `/fsx`, so it doesn't help.
- **Nodes without `/fsx`:** `ip-10-0-176-117` had no `/fsx` mount on 2026-11-04, and its jobs fail instantly with no log. Check for it before pinning a node.
- **Containers:** Docker works on compute nodes for members of the `docker` group, including this account (checked on `ip-10-0-129-171`). Enroot is also installed.
- **Docker image storage is per node, not on `/fsx`:** the root is `/opt/sagemaker/docker/data-root`, on a 500 GB volume shared with other users (279 GB free on the node checked). Some nodes keep Docker on the small root disk instead, so check before picking one.
- **SWE-bench images don't all fit:** earlier runs measured about 2 GB per Multilingual image, or about 600 GB for the full set. Verified images are larger per image when compressed (about 1.3 GB vs 0.6 GB), so expect it not to fit either. Pull images in a sliding window, which needs about 150 GB free. EvalScope's docs say about 130 GB for Verified, but don't rely on that.
- **Docker Hub limit:** logged in as `dhruvsavot`, pulls are limited to 200 per hour per account (measured 2026-11-02; anonymous is 100 per hour per IP). The login lives in the shared home directory, so it works on compute nodes. Check with `scripts/docker_hub_login.sh --check`.
- **NEVER stop someone else's processes.** This has no exceptions. It covers their containers and any other processes, on any node, even when they hold GPUs or disk we want.
- **Creating our own data doesn't need permission. Deleting someone else's data does.**
- **Always ask Dhruv before deleting anything from a node that isn't provably ours.** Standing approval (2026-11-07): remove images and containers we can prove are ours, by our `cs769.runner` label, our own records of what we pulled, or a pull time inside one of our own jobs on that node, without asking each time. Anything else, including anything unlabelled whose origin is unclear, still needs asking first. The runner's automatic cleanup during a run is covered too.
- **Docker is shared:** other people's containers run on this daemon. Never run broad cleanup such as `docker system prune`.

## Working conventions

- Ask before long or expensive cluster jobs, and before anything that deletes checkpoints, trajectories, or results.
- Surface negative results and failed runs. Don't drop them from reports.
- Reward, grading, or split changes make earlier results non-comparable, so record them with a new version.
- **Validation success must match the RL reward** (Dhruv, 2026-11-25). If training uses a shaped reward, such as test-level partial credit, score validation on that reward as well as on binary resolution, and choose checkpoints on binary resolution, because that's what the test suites grade. RL v9 trained on partial credit but was validated only on binary resolution. Partly fixed runs rose while full solves fell, and validation couldn't see what the reward was optimizing (report §11.4, lessons 6–7). Partial credit from SWE-bench-style tests grades the final patch, so it isn't a process reward.

## Open questions

1. **Hugging Face:** the account is still to come from Dhruv. Are the datasets public or private?

## Decisions

- **2026-11-05:** the project's limit is 3 nodes at any one time, set by Dhruv. It replaces the earlier allowance of whatever is free. The 5 nodes running when this was set were allowed to finish, with no new ones added until we're under the limit.
- **2026-11-01:** training and validation repos don't overlap with test repos.
- **2026-11-02:** BIRD is dropped. The benchmarks are SWE-bench Verified and Multilingual only.
- **2026-11-02:** the base-model baseline uses a 250-step limit in both harnesses, stock EvalScope without the old behaviour patches, and a 2-hour limit per job. Trained models must use the same limits.
- **2026-11-02:** the baseline may use two 8-GPU nodes, replacing the earlier one-node, 10-GPU limit, and should finish within 6 hours.
- **2026-11-02:** the runner may prune build cache entries it created, by ID, because OpenHands' cache would otherwise fill the disk.
- **2026-11-01:** success means the model's gain over base Qwen3.5-4B. Comparing against other models is dropped.
- **2026-11-02:** from now on, tests run in EvalScope only. OpenHands' baseline stays on record, but it isn't part of later evaluation. This replaces the two-track plan below.
- **2026-11-02:** benchmarks run in two tracks, EvalScope and OpenHands. Neither harness gets tuned, because that would pollute the results. This replaces the earlier plan to tune OpenCode.
- **2026-11-01:** Slurm hands out whole nodes, which rules out the original plan to combine partial nodes.
- **2026-11-01:** training data must be public or synthetic.
- **2026-11-01:** EvalScope is the primary harness, chosen to keep harness gains out of the results.
- **2026-11-01:** datasets stay outside the repo in one umbrella folder, and are published to Hugging Face.

## References

- MAI-Thinking-1, for the agent loop and async RL infrastructure: https://microsoft.ai/pdf/mai-thinking-1.pdf
- Agentic RL overview, including AgentGym-RL: https://cameronrwolfe.substack.com/p/agentic-rl
- EvalScope SWE-bench guide: https://evalscope.readthedocs.io/en/latest/third_party/swe_bench.html
