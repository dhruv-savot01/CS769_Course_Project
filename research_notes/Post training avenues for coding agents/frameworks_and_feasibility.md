# Frameworks and Feasibility for Post-Training Qwen3.5-4B as a Coding Agent in 12 Days

All repository facts below were read on 2026-11-02 from GitHub HEAD, the GitHub, Docker Hub and Hugging Face APIs, or the linked pages, unless another date is given. Numbers labelled "assignment" are the cluster measurements supplied with this task. No local cluster data was accessed.

## Which frameworks support multi-turn, tool-calling RL with long trajectories and containerized environments?

### Takeaway
Six frameworks could plausibly train Qwen3.5-4B, and prime-rl is the only one found that documents this exact model together with vLLM, Slurm, SFT and a bash harness. However, its SWE recipes depend on Prime's hosted sandboxes and image registry, so the local Docker path needs a one-day test. No public run of Qwen3.5-4B on SWE tasks was found in any framework.

### Cited Findings

**Comparison table (metadata from the GitHub API, 2026-11-02)**

| Framework | License | Latest release; last push | Stars | Qwen3.5 status | Inference engine | Weight sync | Multi-node | SWE and container evidence |
|---|---|---|---|---|---|---|---|---|
| [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl) | Apache-2.0 | v0.10.0, 2026-10-13; 2026-11-02 | 2.2k | Native, and its [docs use `Qwen/Qwen3.5-4B` as the VLM example](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/advanced.md) | [vLLM 0.32.0 pin](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/pyproject.toml) | [NCCL by default, filesystem for LoRA](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/advanced.md) | [Slurm built in](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/scaling.md) | [SWE configs exist](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/examples/advanced/qwen3-30b-a3b/swe.toml); [`docker` runtime exists](https://github.com/PrimeIntellect-ai/verifiers/blob/main/docs/runtimes.md) |
| [slime](https://github.com/THUDM/slime) | Apache-2.0 | v0.4.0, 2026-10-09; 2026-10-27 | 8.8k | [Has `scripts/models/qwen3.5-4B.sh`](https://github.com/THUDM/slime/blob/main/scripts/models/qwen3.5-4B.sh) and HF conversion in both directions | SGLang | [Disk or delta over shared storage, or IPC](https://github.com/THUDM/slime/blob/main/docs/en/advanced/delta-weight-sync.md) | Ray | [Coding-agent example](https://github.com/THUDM/slime/blob/main/examples/coding_agent_rl/README.md), using Sunabako rather than Docker |
| [vime](https://github.com/vllm-project/vime) (slime fork by the vLLM project) | Apache-2.0 | created 2026-05-11; 2026-11-02 | 496 | [Inherited from slime](https://github.com/vllm-project/vime) | vLLM | Not checked | Ray | Agentic examples listed, not read |
| [SkyRL](https://github.com/NovaSky-AI/SkyRL) | Apache-2.0 | skyrl-v0.4.0, 2026-10-01; 2026-11-02 | 2.5k | [Scripts for 9B and 35B (FP8 examples)](https://github.com/NovaSky-AI/SkyRL/tree/main/examples/train/fp8); 4B not verified | [vLLM 0.32.0 pin](https://github.com/NovaSky-AI/SkyRL/blob/main/pyproject.toml) | [vLLM native HTTP weight sync and pause](https://vllm.ai/blog/2026-05-28-native-rl-apis) | Ray | [Harbor integration with `docker` as a sandbox type](https://github.com/NovaSky-AI/SkyRL/blob/main/docs/content/docs/harbor/index.mdx); [fully async mode](https://github.com/NovaSky-AI/SkyRL/blob/main/docs/content/docs/tutorials/fully_async.mdx) |
| [verl](https://github.com/verl-project/verl) (moved from volcengine) | Apache-2.0 | v0.9.1, 2026-09-20; 2026-11-02 | 24k | [README lists Qwen3.5](https://github.com/verl-project/verl); [27B FSDP GRPO script pins vLLM 0.18.0](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_qwen3_5_27b_fsdp.sh) | vLLM, SGLang | Built in, details not read | Ray | [Tool agent loop](https://github.com/verl-project/verl/tree/main/examples/tutorial/agent_loop_get_started); sandboxes come from [uni-agent](https://github.com/verl-project/uni-agent) (712 stars, pushed 2026-11-02) |
| [rLLM](https://github.com/rllm-org/rllm) | Apache-2.0 | v0.3.0-pre, 2026-04-30; 2026-10-16 | 5.9k | Not verified (uses verl or Tinker as backend) | Via verl | Via backend | Via verl | [Docker sandboxes and a token-capturing gateway](https://github.com/rllm-org/rllm); [`swesmith_builder.py` and a Harbor SWE example, which trains on the Tinker backend](https://github.com/rllm-org/rllm/blob/main/examples/harbor_swe/README.md); [fully async lives under `experimental` with a verl patch](https://github.com/rllm-org/rllm/tree/main/rllm/experimental/fully_async) |
| [AReaL](https://github.com/areal-project/AReaL) (moved from inclusionAI) | Apache-2.0 | v2.1.0, 2026-08-25; 2026-11-02 | 5.9k | Not verified | Own proxy; engines not checked | [Separate weight-update service in 2.0](https://github.com/areal-project/AReaL) | Yes (scheduling spec) | [SWE example, but it needs a separate AReaL-SWEAgent checkout and an AEnvironment sandbox service](https://github.com/areal-project/AReaL/blob/main/examples/swe/README.md) |
| [NeMo RL](https://github.com/NVIDIA-NeMo/RL) | Apache-2.0 | [v0.7.0, 2026-07-25 per README](https://github.com/NVIDIA-NeMo/RL); 2026-11-02 | 2.1k | [Dense Qwen3.5 GRPO recipe for 9B on Megatron](https://github.com/NVIDIA-NeMo/RL) | vLLM | Not checked | Ray | NeMo Gym; [ProRL Agent server uses rootless Singularity with Slurm](https://arxiv.org/html/2603.18815v1) |
| [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | Apache-2.0 | Release not checked; 2026-10-05 | 10k | [Qwen3.5 VLM support since 2026/4](https://github.com/OpenRLHF/OpenRLHF) | vLLM | Not checked | Ray | Multi-turn agent examples; no SWE example found in README |
| [ART](https://github.com/OpenPipe/ART) | Apache-2.0 | v0.5.23, 2026-10-26; 2026-10-26 | 10.8k | [Should work if Unsloth or vLLM supports it](https://github.com/OpenPipe/ART) | vLLM | [LoRA reload; inference is blocked during training](https://github.com/OpenPipe/ART) | Not stated | None found |
| [Unsloth](https://github.com/unslothai/unsloth) | Apache-2.0 | v0.1.913-beta, 2026-10-30; 2026-11-02 | 79k | [Fine-tuning guide covers 4B](https://unsloth.ai/docs/models/qwen3.5/fine-tune.md) | None for RL loops | n/a | [Multi-GPU guide exists](https://unsloth.ai/docs/models/qwen3.5/fine-tune.md) | SFT only for this purpose |
| [TRL](https://github.com/huggingface/trl) | Apache-2.0 | v1.17.1, 2026-10-30; 2026-11-02 | 20k | Not verified | n/a | n/a | n/a | Not checked; no multi-turn loop verified |
| [Tinker](https://thinkingmachines.ai/tinker/) | SDK Apache-2.0; service is hosted and paid | [SDK pushed 2026-11-02](https://github.com/thinking-machines-lab/tinker) | 785 | [Lineup includes Qwen3.5 large models](https://tinker-docs.thinkingmachines.ai/tinker/models/); 4B not confirmed | Hosted | Hosted | Hosted | [Local Tinker-API backends exist in SkyRL](https://github.com/NovaSky-AI/SkyRL) and [verl-recipe](https://github.com/verl-project/verl) |

**prime-rl details**
- Its entrypoints cover RL, SFT, eval and a vLLM server with `/update_weights`, and [`uv run sft` shares loaders and checkpoints with RL, with `messages` datasets and per-message loss masks](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/training.md).
- A [`bash` harness exists with `edit` and `compaction` on by default, and both can be switched off](https://github.com/PrimeIntellect-ai/verifiers/blob/main/verifiers/v1/harnesses/bash/harness.py). Its system prompt differs from EvalScope's.
- Its docs describe [`docker` as for "local testing" and `prime` as "built for high-concurrency evaluation and RL training"; `TaskData.image` allows per-task images; `docker` supports isolated scoring and network policy; a `custom` runtime plugin is possible](https://github.com/PrimeIntellect-ai/verifiers/blob/main/docs/runtimes.md).
- Its [SWE catalog in prime-envs includes `r2e_gym`, `scaleswe`, `openswe`, `multiswe`, and a `swesmith_env` directory, with a "Prime images" availability column](https://github.com/PrimeIntellect-ai/prime-envs/blob/main/environments/swe/README.md). The [`deep_swe` README uses Prime-registry images and a private verifier image](https://github.com/PrimeIntellect-ai/prime-envs/blob/main/environments/swe/deep_swe/README.md).
- **Test-leak trap:** the [stock Qwen3-30B SWE config runs online eval on `swebench-verified`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/examples/advanced/qwen3-30b-a3b/swe.toml). The [rLLM Harbor SWE example also pulls `harbor:swebench-verified` automatically](https://github.com/rllm-org/rllm/blob/main/examples/harbor_swe/README.md).

**slime details**
- The [coding-agent example defaults to 3 training, 3 inference and 2 sandbox nodes with 8 GPUs each, a 64-trajectory batch, 200 updates, 168 concurrent agents and a 131,072-token context, and it requires native GDN in Megatron and a patched PRoot for Sunabako](https://github.com/THUDM/slime/blob/main/examples/coding_agent_rl/README.md).
- [slime lists downstream forks Dressage, Miles, vime and Relax](https://github.com/THUDM/slime).

**vLLM weight APIs**
- [vLLM's native weight transfer offers NCCL and IPC backends, the HTTP endpoints need `VLLM_SERVER_DEV_MODE=1`, and SkyRL and prime-rl use or validated these APIs (published 2026-05-28)](https://vllm.ai/blog/2026-05-28-native-rl-apis).
- [The latest vLLM releases are v0.32.0 (2026-10-18) and v0.33.0rc3 (2026-11-02)](https://github.com/vllm-project/vllm/releases).

**Published coding-agent RL runs, for scale**

| Run | Model | Compute | Data and batch | Result on SWE-bench Verified (context only) |
|---|---|---|---|---|
| [DeepSWE](https://www.together.ai/blog/deepswe) | Qwen3-32B | 64 H100s, 6 days, Kubernetes | About 4.5k R2E-Gym tasks; 64 tasks x 8 = 512 containers per iteration | 42.2% Pass@1; validation 23% to 42% over 200 steps |
| [ProRL Agent](https://arxiv.org/html/2603.18815v1) | Qwen3-4B-Instruct | 32 H100s, Singularity | 293 SWE-Gym tasks; batch 32 x 8 rollouts; DAPO | 14.8 to 21.2 |
| [Golubev et al.](https://arxiv.org/abs/2508.03501) | Qwen2.5-72B | Not read | Rejection fine-tuning, then DAPO | 11% to 20% (RFT) to 39% (RL) |
| [SWE-smith](https://arxiv.org/abs/2504.21798) | SWE-agent-LM-32B | Not read | [5k expert trajectories](https://github.com/SWE-bench/SWE-smith/blob/main/docs/getting_started/assets.md) | 40.2% Pass@1 |
| [SkyRL-Agent](https://arxiv.org/abs/2511.16108) | SA-SWE-32B | Not read | Not read | 39.4% Pass@1 |

- [SkyRL-Agent's abstract lists a Qwen3-32B figure of 24.4%, though it does not clearly say this is the untrained baseline](https://arxiv.org/abs/2511.16108).

### Inferences
- **Ranking for this project (my judgment):**
  1. prime-rl with a custom SWE-Gym or SWE-smith taskset on the `docker` runtime. It has the most complete single stack and the fewest moving parts: no Ray, and vLLM matches the current serving engine.
  2. SkyRL with Harbor on Docker, as the fallback if prime-rl's Docker runtime fails at concurrency. It needs SWE tasks converted to Harbor directories, and its Harbor quick start uses Daytona or Modal rather than Docker.
  3. A hand-written loop (see the simple-designs question).
- **Not recommended within 12 days:**
  - slime or vime: Megatron conversion and multi-role clusters. The proof point also needs Sunabako setup with SSH, reflink storage and a patched PRoot.
  - AReaL: an extra sandbox service must be deployed.
  - ART: LoRA, with blocking inference.
  - Tinker: paid, hosted, and 4B unconfirmed.
- rLLM has the strongest SWE pedigree, but its latest release is a six-month-old pre-release, and its distributed fully-async path is marked experimental and needs a verl patch. DeepSWE itself ran on Kubernetes at 64 GPUs, which is not this cluster.
- Any stock recipe must be inspected for test-suite eval sources and for test-repo overlap in tasksets such as R2E-Gym, or the project's most important rule is broken. Prefer writing the taskset rather than reusing one.

### Gaps
- No public issue or report was found of anyone running Qwen3.5-4B on SWE tasks, in any framework. All support claims here are "code exists", not "run proven".
- Issue trackers were not systematically read, because of the call budget. Open issue counts are high across projects (SkyRL 577, slime 561), but these counts include pull requests and do not indicate which bugs apply.
- It is unverified whether prime-rl's Docker backend holds up at about 100 concurrent containers. Its own docs do not claim that it does.
- Weight-sync details for vime, verl, OpenRLHF and NeMo RL were not read.
- TRL's Qwen3.5 support and Tinker's 4B availability were not confirmed. My Tinker lineup check showed only the first entries.

## Does training `Qwen3_5ForConditionalGeneration` text-only require special handling?

### Takeaway
Yes, in three places: the class and key names for text-only loading, the checkpoint format that must come back out, and the training code path, which differs by framework. The lowest-risk plan keeps the original multimodal checkpoint layout and replaces only the text weights.

### Cited Findings
- [Config is `Qwen3_5ForConditionalGeneration`, `qwen3_5`, 32 layers, hidden 2560, FFN 9216, 16 heads, vocab 248,320; layer types alternate three `linear_attention` layers with one `full_attention` layer in the portion read](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json).
- [Safetensors total is 4,659,865,088 parameters, nearly all BF16, including the vision encoder; the HF sha is 851bf6e, matching the project's pin](https://huggingface.co/Qwen/Qwen3.5-4B).
- The [model card describes Gated DeltaNet linear attention blocks alternating with gated attention blocks, and says vLLM's `--language-model-only` skips the vision encoder and frees memory for KV cache](https://huggingface.co/Qwen/Qwen3.5-4B).
- [`AutoModelForCausalLM` maps `qwen3_5` to `Qwen3_5ForCausalLM`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/auto/modeling_auto.py).
- [`Qwen3_5ForCausalLM` uses `Qwen3_5TextConfig`, ignores `mtp.*` and `model.visual.*` on load, uses keys under `model.`, and ties `lm_head` to `model.embed_tokens`, while `Qwen3_5ForConditionalGeneration` ties to `model.language_model.embed_tokens`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py).
- [vLLM HEAD registers both classes, and its text class maps `model.language_model.` to `model.` and drops `mtp.`](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5.py).
- [prime-rl's trainer runs only its own model implementations. It finds the language model at `model.language_model`, freezes vision by default, and for truly text-only checkpoints reads `language_model_only: true` in `config.json`, but vLLM does not read that field, so `inference.vllm.language_model_only = true` must also be set](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/advanced.md).
- [prime-rl says to monitor trainer-inference mismatch through `mismatch_kl` metrics, since model kernels and parallelism can cause numerical differences](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/advanced.md).
- [slime has `--save-hf` to export HF format from Megatron](https://github.com/THUDM/slime/blob/main/slime/utils/arguments.py).
- [Unsloth's guide covers vision and text fine-tuning of the family, including 4B](https://unsloth.ai/docs/models/qwen3.5/fine-tune.md).

### Inferences
- **Recommended checkpoint rule:** after training, write a full checkpoint with the original `config.json`, the same `model.language_model.*` key prefix and the original vision tensors, plus tokenizer and chat template files. Then the trained model and base model load through the same class with the same vLLM flags, which supports the "same harness" requirement.
- Training can use the text class, but saving directly from `Qwen3_5ForCausalLM` changes both the architecture name and the key prefix. It may still serve, but it is a needless difference from the base model.
- Test this on day 1: export an untrained checkpoint through the chosen framework, serve it on vLLM 0.30.0, and compare logprobs against the base model on a fixed prompt. This one test catches key-mapping, tying and dtype errors.
- Framework pins differ from the project's serving version (0.32.0 for prime-rl and SkyRL against 0.30.0). Training can use its own environment, but the final evaluation should stay on the project's pinned serving version and only exchange HF checkpoints.
- Linear-attention layers are not ordinary attention. Any framework that uses its own reimplementation, such as prime-rl or Megatron, can differ numerically from vLLM, so measured KL mismatch is a required training metric rather than a nice-to-have.

### Gaps
- The checkpoint-serving section of prime-rl's training docs was not retrieved, so the exact export format is unverified.
- Whether `--language-model-only` exists in vLLM 0.30.0 was not checked. The model card only names main or nightly builds, and the card appears to predate 0.30.0, so that requirement is probably stale.
- The value of `tie_word_embeddings` in this checkpoint was not read.

## What are typical memory, batch size, throughput and GPU split for a roughly 4B model on trajectories of many tens of thousands of tokens?

### Takeaway
A single 64k-token sequence should fit on one H100 with activation checkpointing and chunked logits, and 131k should fit with context parallelism or offloading, so 2 to 3 learner GPUs are likely enough. These are calculations from the model's dimensions, not measurements, because no published learner throughput exists for this model on long trajectories.

### Cited Findings
- [Unsloth reports 10 GB VRAM for Qwen3.5-4B BF16 LoRA, and says full fine-tuning uses 4x more](https://unsloth.ai/docs/models/qwen3.5/fine-tune.md), which implies about 40 GB at unstated, likely short, context.
- [prime-rl's rule of thumb: batch at least 64 (64 is the practical floor, 128 to 512 for quick ablations, 1024+ in production) and group size at least 8, because a group that all succeeds or all fails gives no signal](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/training.md).
- [prime-rl's defaults include activation checkpointing, AC offloading, optimizer CPU offload and LM-head chunking at 8192; context parallelism must divide the attention head count, and hybrid linear-attention models like Qwen3.5 are handled](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/scaling.md).
- [Unsloth attributes much of its long-context gain to chunked cross-entropy, because whole-sequence logits dominate peak memory](https://unsloth.ai/docs/blog/500k-context-length-fine-tuning.md).
- **Published GPU splits:**
  - [prime-rl documents 6 inference and 2 trainer GPUs on an 8-GPU node as its worked example](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/scaling.md).
  - [Its Qwen3-30B SWE config uses 2 train nodes and 2 inference nodes, a 131,072 sequence length, batch 512, group 8, staleness 16, learning rate 1e-6](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/examples/advanced/qwen3-30b-a3b/swe.toml).
  - [slime's 27B example uses 24 training GPUs (TP4, PP3, CP2) and 24 inference GPUs at 131k with batch 64](https://github.com/THUDM/slime/blob/main/examples/coding_agent_rl/README.md).
  - [slime's Qwen3.5-9B async example uses one 8-GPU node with TP2, CP2 and a 128k limit](https://github.com/THUDM/slime/blob/main/examples/fully_async/run-qwen3.5-9B-fully_async.sh) (on math data).
- [A third-party report on prime-rl 0.6.0 says GLM-5 trained on SWE at up to 131k with 256-rollout batches and step times under five minutes on 28 H200 nodes](https://www.marktechpost.com/2026/06/23/prime-intellect-releases-prime-rl-0-6-0-to-train-trillion-parameter-moe-models-on-agentic-rl-workloads/). This comes from a search snippet; the page itself returned 403.
- [DeepSWE masked trajectories that hit max context, max steps or a 20-minute generation timeout, and capped test runs at 5 minutes instead of the official 30](https://www.together.ai/blog/deepswe).

### Inferences
Memory arithmetic, from [the config and parameter count](https://huggingface.co/Qwen/Qwen3.5-4B):

| Item | BF16 | FP32 |
|---|---|---|
| Weights (4.66B parameters) | 9.3 GB | 18.6 GB |
| Gradients | 9.3 GB | 18.6 GB |
| AdamW moments | 18.6 GB | 37.3 GB |
| **Total model state, one GPU** | **37 GB** | **75 GB** |
| Boundary activations with full checkpointing, 64k tokens (32 x 64k x 2560) | 10.5 GB | 21 GB |
| Same at 131k tokens | 21.5 GB | 43 GB |
| Un-chunked logits, 64k tokens (64k x 248,320) | 31.8 GB | 63.6 GB |

- BF16 state of 37 GB matches Unsloth's roughly 40 GB figure, a useful cross-check.
- On a single 80 GB H100, FP32 state does not fit with activations unless the optimizer is offloaded or split. With FSDP across 2 GPUs, BF16 state is about 19 GB per GPU and FP32 about 37 GB per GPU.
- Logit chunking is mandatory at this length. Computing logits only on assistant tokens reduces it further.
- Scaling slime's 27B layout by parameter count (24 GPUs / 7) gives about 3.5 GPUs at 131k, which agrees with the 2 to 4 learner GPUs estimated above.
- **Learner throughput assumption:** 5k to 20k tokens per second per GPU (my assumption; unmeasured). A batch of 64 trajectories at 50k tokens is 3.2M tokens, which takes 80 seconds at 20k and 5.3 minutes at 5k on 2 GPUs. Both are short relative to the roughly 14 minutes needed to collect that batch, so the learner should not be the bottleneck.
- **Inference GPUs:** at the [assignment-measured 32 agents per H100](#what-is-the-expected-rollouts-per-hour-on-8-to-16-h100s), 96 agents need only 3 GPUs. A split of 5 inference and 3 learner GPUs is a good starting point for one node. Published 1:1 splits come from much larger models, where the learner is the bottleneck.
- Measure on day 1 with one forward-backward at 64k and 131k tokens, which replaces this entire estimate.

### Gaps
- No published tokens-per-second figure for Qwen3.5 training was found. prime-rl has a benchmarking section, but no reported number for this model.
- Vision encoder size was not subtracted. It is small relative to the total, so the arithmetic is slightly high.
- Actual per-trajectory token counts are not known from public sources; the task states "many tens of thousands".

## What is the expected rollouts-per-hour on 8 to 16 H100s, and what are the trajectories, updates and total days?

### Takeaway
Expect about 270 usable rollouts per hour per node, within a range of about 130 to 610. Four days of RL would then yield about 26k rollouts and 400 batch-64 updates on 8 GPUs, or twice that on 16. That is about a quarter to a half of the rollouts behind DeepSWE's 200-step result, so a real gain is plausible but not assured, and SFT should be the safe first deliverable.

### Cited Findings
- Assignment measurements: 214 requests per minute at 32 replayed agents on one H100, p95 latency 5 s, a median of 8 to 18 minutes per task on loaded nodes, and about 80 steps per task.
- [ProRL Agent measured 0.37 instances per second on 8 H100s with Qwen3-14B and 0.42 s average shell-action time](https://arxiv.org/html/2603.18815v1), which is 167 instances per hour per GPU. Concurrency and steps per instance are not stated.
- [DeepSWE: 512 containers per iteration and validation growth over 200 steps, implying at least about 102k rollouts for those steps, with "millions" of trajectories across all runs](https://www.together.ai/blog/deepswe).
- [Direct Docker use overloaded the Docker API and crashed the daemon for DeepSWE before it moved to Kubernetes](https://www.together.ai/blog/deepswe).
- [SkyRL's docs warn that stragglers stall synchronous pipelines, and that in fully async mode throughput trades off against staleness](https://github.com/NovaSky-AI/SkyRL/blob/main/docs/content/docs/tutorials/fully_async.mdx).
- [prime-rl's default `max_staleness` is 8, and tokens staler than that are masked from the loss](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/training.md).
- [DAPO-style training filters out prompts with 0% or 100% resolved ratio](https://arxiv.org/html/2603.18815v1).

### Inferences

**Inference ceiling.** 214 requests per minute over 80 steps is 2.7 tasks per minute, or **160 rollouts per hour per GPU**. It closely matches ProRL's 167 despite the different model and tasks, though that agreement may be partly coincidence.

**A correction to "environment time dominates".** 32 agents at 214 requests per minute means one step every 9 seconds per agent, or 12 minutes for 80 steps, which matches the measured 8 to 18 minutes. With p95 latency of 5 s inside that 9 s cycle, inference queueing may be a large share of the step at 32 agents per GPU. The binding limit in the plan below is still sandbox capacity (CPU, memory, disk, Docker daemon), because 6 inference GPUs could carry 960 rollouts per hour, well above what one node's sandboxes can produce. Whether time is spent in the model or in tools should be measured, not assumed.

**Rollout estimate per node (192 CPUs, 96 agents needs 3 GPUs at the tested load).** Yield is the fraction that reaches training after crashes, timeouts and sync pauses; it and the concurrency values are assumptions.

| Scenario | Sandboxes per node | Minutes per rollout | Yield | Usable rollouts per hour per node |
|---|---|---:|---:|---:|
| Low | 64 | 18 | 0.6 | 128 |
| **Mid** | **96** | **15** | **0.7** | **269** |
| High | 128 | 10 | 0.8 | 614 |

**Four-day RL run, 96 hours, no interruptions**

| Setup | Scenario | Rollouts | Updates at batch 64 | Updates at batch 256 | Updates at batch 512 | Collection time per batch-64 |
|---|---|---:|---:|---:|---:|---:|
| 8 GPUs (1 node) | Low | 12k | 192 | 48 | 24 | 30 min |
| 8 GPUs (1 node) | **Mid** | **26k** | **403** | **101** | **50** | **14 min** |
| 8 GPUs (1 node) | High | 59k | 921 | 230 | 115 | 6 min |
| 16 GPUs (2 nodes) | Low | 25k | 384 | 96 | 48 | 15 min |
| 16 GPUs (2 nodes) | **Mid** | **52k** | **807** | **202** | **101** | **7 min** |
| 16 GPUs (2 nodes) | High | 118k | 1,843 | 461 | 230 | 3 min |

- The second node mainly adds sandbox capacity and Docker disk rather than needed GPUs.
- Job interruptions would scale these down directly. A 70% availability factor turns the 8-GPU mid case into about 18k rollouts.

**Comparison to published runs.** DeepSWE's 200-step result used about 102k rollouts, so the mid cases are 25% (8 GPUs) and 50% (16 GPUs) of that, on a model one-eighth the size. ProRL's closest analog (Qwen3-4B class) gained 6.4 points on only 293 tasks with 256 rollouts per step, but its step count is not stated. Those two runs are context for what a gain might look like; neither predicts this project's number.

**Zero-signal waste matters more than raw throughput.** With binary rewards and group size 8, a group gives no signal if all 8 outcomes match. If the task pass rate is p, the chance that all fail is (1-p)^8:

| Pass rate p | Groups with all failures |
|---:|---:|
| 5% | 66% |
| 10% | 43% |
| 20% | 17% |
| 30% | 6% |

At a 10% pass rate, a batch of 64 (8 groups) yields only about 4.6 useful groups per update. Screening training tasks on the base model to keep those with a 20% to 80% pass rate raises the share of useful groups from about 57% (at p = 10%) to 83% or more, and doing this on training tasks is allowed under the project's rules. This is the highest-leverage cheap step, and the one the curriculum should begin with.

**Calendar (12 days, deadline about 2026-11-15)**

| Dates | Work | Compute |
|---|---|---|
| Nov 3-4 | Exclusion list, taskset, framework go/no-go, checkpoint round-trip test, memory test | Short jobs |
| Nov 5 | Pilot and task screening: 500 to 1,000 base-model rollouts | 2 to 4 hours on one node |
| Nov 5-7 | Rejection-sampled SFT: about 3,000 rollouts, then train and validate | About 11 hours plus 2 to 4 hours (mid case) |
| Nov 7-11 | RL, 4 days, validating every 12 to 24 hours on about 100 to 200 tasks | 1 to 2 nodes |
| Nov 12 | Choose a checkpoint on validation only | Hours |
| Nov 12-14 | One preselected trained checkpoint on both suites in both harnesses: 1,600 task runs, about 4 hours at 384 gross per hour before image handling and failures, so realistically 1 to 2 days | Shared; coordinate |
| Nov 15 | Margin and write-up | None |

Base model evaluation on the same harnesses must be finished separately, and this calendar has no slack for a framework change after Nov 5.

### Gaps
- No public source reports rollouts per hour for Docker-based SWE RL at this scale on this class of hardware, other than ProRL's table, which does not state concurrency.
- Node RAM, Docker daemon concurrency and pull time are not public; they must come from the project's own measurements.
- Training tasks may differ from the measured SWE-bench workload. pandas and MONAI may take longer in both build and test time.
- Whether base Qwen3.5-4B's pass rate on SWE-Gym or SWE-smith is near any value in the table above is unknown until the pilot.

## What are the simplest designs for building a reliable loop in days, and which training tasks and Docker images are available?

### Takeaway
Build in three layers, each usable on its own: rejection-sampled SFT, then synchronous RL, then asynchronous RL only if time allows. Start with SWE-smith Python tasks, because they need one image per repo (about 1.4 GB each) where SWE-Gym needs one per task (about 2.6 GB average, about 6 TB in total), which will not fit on a 500 GB shared disk without constant churn.

### Cited Findings

**SWE-Gym**
- [2,438 tasks, MIT on Hugging Face, last modified 2025-05-10; fields include `patch`, `test_patch`, `FAIL_TO_PASS`, `PASS_TO_PASS`](https://huggingface.co/datasets/SWE-Gym/SWE-Gym). The [GitHub repo is Apache-2.0](https://github.com/SWE-Gym/SWE-Gym).
- [Task counts per repo: pandas 737, MONAI 374, moto 343, mypy 257, dvc 225, dask 145, modin 107, pydantic 83, conan 75, hydra 66, bokeh 26](https://huggingface.co/datasets/SWE-Gym/SWE-Gym).
- [Pre-built per-instance images are on Docker Hub under the `xingyaoww/sweb.eval.x86_64.` prefix](https://github.com/SWE-Gym/SWE-Gym), with names like [`xingyaoww/sweb.eval.x86_64.pandas-dev_s_pandas-53375`](https://hub.docker.com/r/xingyaoww/sweb.eval.x86_64.pandas-dev_s_pandas-53375).
- Sampled image sizes, from the Docker Hub API with one image per repo, so weak evidence: [pandas 2.90 GB, MONAI 5.95, modin 3.01, bokeh 2.42, dask 1.88, hydra 1.64, pydantic 1.47, dvc 1.37, moto 1.17, conan 1.06, mypy 1.03 GB compressed, all pushed December 2024](https://hub.docker.com/u/xingyaoww).
- [Hub repo counts per prefix sum to 2,401, compared with 2,438 tasks, so about 37 tasks may lack images (pandas 722 of 737, dvc 219 of 225, and so on)](https://hub.docker.com/u/xingyaoww). The name filter is a prefix count, so this is approximate. The namespace also has [4,694 `sweb.eval` repos in all](https://hub.docker.com/u/xingyaoww), so it holds more than SWE-Gym, and a training job must select images only from its own task list.
- [OpenHands' SWE-Gym builder warns of 5 to 6 TB of disk, and says rollouts are not yet supported there, only image building](https://github.com/OpenHands/benchmarks/blob/main/benchmarks/swegym/README.md).
- [SWE-Gym-Lite has 230 tasks](https://huggingface.co/datasets/SWE-Gym/SWE-Gym-Lite); [OpenHands-SFT-Trajectories has 491 rows](https://huggingface.co/datasets/SWE-Gym/OpenHands-SFT-Trajectories).

**SWE-smith**
- [The viewer shows 59,136 rows and 222 image names; the same page's card says 50,137 tasks from 128 repos, and says it is no longer actively updated in favor of `SWE-smith-[lang]` datasets](https://huggingface.co/datasets/SWE-bench/SWE-smith). These numbers conflict within the source.
- [Per-language datasets: py 50,908, go 8,212, java 7,470, js 6,073, rs 5,311, cpp 5,123, ts 5,032 rows; php shows 1 row in the viewer](https://huggingface.co/SWE-bench).
- [One Docker image per repo; the repo mentions 250+ environments and a `download_images.py` script; SkyRL is named for GRPO-style RL](https://github.com/SWE-bench/SWE-smith).
- [Python images are at `jyangballin/swesmith.x86_64.*`, 294 repositories in that namespace](https://hub.docker.com/u/jyangballin). [15 sampled images ranged from 1.29 to 1.48 GB compressed, averaging 1.36 GB; one checked was pushed July 2025](https://hub.docker.com/u/jyangballin). [Non-Python images use `swebench/swesmith.x86_64.*`](https://huggingface.co/datasets/SWE-bench/SWE-smith-go).
- [The training guide recommends a subset, such as `.pr_` instances with 2 to 5 fail-to-pass tests, and documents rejection-sampled fine-tuning](https://swesmith.com/guides/train_swe_agent/).
- [SWE-smith-trajectories has 76,002 rows](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories), while the [docs say 5k expert trajectories](https://github.com/SWE-bench/SWE-smith/blob/main/docs/getting_started/assets.md). The source does not explain the gap.
- [The namespace includes `pallets_1776_flask`](https://hub.docker.com/u/jyangballin).

**Other public task sources found (outside the project's current list)**
- [XiaomiMiMo/MiMo-V2.6-RL-oss: Apache-2.0, `code` config of 2,602 tasks with executable tests, images at `xiaomimimo/mimo-v2.6-rl-oss`, code images with anti-hack preprocessing as of 2026-10-19](https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss). [Three sampled tags were 0.42, 0.76 and 3.3 GB](https://hub.docker.com/r/xiaomimimo/mimo-v2.6-rl-oss).
- [prime-envs lists R2E-Gym-Subset-Verified, Scale-SWE-Verified and OpenSWE, and a validation column for gold-patch checks](https://github.com/PrimeIntellect-ai/prime-envs/blob/main/environments/swe/README.md).

**Sandbox alternatives to Docker**
- [ProRL Agent uses rootless Singularity with native Slurm integration](https://arxiv.org/html/2603.18815v1).
- [Sunabako, with PRoot, extracts images from shared storage to local reflink cache, with bounded cache size](https://github.com/THUDM/slime/blob/main/examples/coding_agent_rl/README.md).

**Reward integrity precedents**
- [Prime's DeepSWE taskset captures the committed diff and grades it in a separate pristine verifier container](https://github.com/PrimeIntellect-ai/prime-envs/blob/main/environments/swe/deep_swe/README.md).
- [MiMo ships anti-hack cleanup in its code images](https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss).

### Inferences

**Disk and pull math (calculated from the samples above)**

| Source | Images | Average compressed size | Total without layer sharing | Hours of pull quota at 200/hour | Tasks in a 150 GB window |
|---|---:|---:|---:|---:|---|
| SWE-Gym, all | About 2,401 | 2.6 GB (task-weighted) | About 6.3 TB | 12 | About 58 |
| SWE-Gym, without pandas and MONAI | About 1,306 | 1.5 GB (task-weighted) | About 1.9 TB | 6.5 | About 100 |
| SWE-smith Python, after filtering | Up to 222 | 1.36 GB | Up to 300 GB | 1.1 | **Thousands, from about 110 repos** |

- The 6.3 TB figure matches OpenHands' independently stated 5 to 6 TB. Layer sharing lowers actual disk use and unpacking raises it.
- pandas and MONAI account for about 69% of SWE-Gym's disk. MONAI at about 6 GB may be a poor fit for the first runs, though that is from a single sample.
- The pull limit is not the bottleneck for SWE-Gym in the mid case: 269 rollouts per hour with groups of 8 is about 34 tasks per hour, per node. The 88 GB per hour of churn is the actual problem.
- Multiple nodes share the 200-per-hour account limit and each needs its own copies.

**Recommended task plan**
1. Train mainly on SWE-smith Python after filtering repos against the exclusion list. `pallets/flask` looks like a Verified repo, so filtering is required, beyond the `caddyserver/caddy` case already known. Pre-pull a fixed set of about 100 repos per node.
2. Hold out SWE-Gym (for example a subset of small-image repos such as moto, mypy, conan and hydra) for validation and transfer, since real issues differ from synthetic bugs. SWE-smith's published success used RFT on its own tasks and then real-world evaluation, so synthetic-only training has precedent. It also has a known risk: an injected bug may be easier than a real issue.
3. Add non-Python SWE-smith tasks only if Multilingual gains matter enough to justify the extra integration. The Multilingual suite has 9 languages, while training on Python alone may not transfer. Filter by repo first, and treat this as the first extension.

**Three-layer design**

| Layer | What it does | Days to build (estimate) | What it gives if everything later fails |
|---|---|---:|---|
| 0. Rollout and grader | Track-A-equivalent `bash` loop (same prompt, one tool, same submission format) against vLLM, clean-container grading, trajectory logging with exact token ids, exclusion check | 1.5 to 2 | Pass-rate data and the screened task list |
| 1. Rejection-sampled SFT | Keep successful rollouts on training tasks, deduplicate, drop test-edit cases, train on assistant turns (`uv run sft` with `messages`, or Unsloth FFT), re-roll, repeat once | 1 to 2 | A defensible trained checkpoint; [RFT alone moved another base model from 11% to 20%](https://arxiv.org/abs/2508.03501) |
| 2. Synchronous RL | Prime-rl or a small custom trainer: collect a batch, update with a leave-one-out baseline ([DeepSWE's GRPO++](https://www.together.ai/blog/deepswe)), swap weights | 1 to 2 | True RL result; [masks stragglers by timeout](https://www.together.ai/blog/deepswe) |
| 3. Asynchronous RL | In-flight weight updates with a staleness cap | Only if the framework provides it reliably | Roughly more updates per hour |

- Asynchronous mode matters less here than it does for large clusters. With a collection time of 14 minutes per batch and a learner time of a few minutes, the synchronous design wastes about 20% to 30% of generation at most, and prime-rl gives async at no extra cost if its stack works.
- **Using framework bash-harness:** turn off `edit` and `compaction`, replace the system prompt with EvalScope's, and match the submission sentinel. Otherwise the policy trains on a different interface from Track A. Keep trajectory tokens exact, since the prefix-growth assumption breaks with any context rewriting.
- **Go/no-go gate on Nov 4:** 32 concurrent containers through prime-rl's Docker runtime, 8 complete rollouts, one update, and one checkpoint round trip. If it fails, fall back to Layer 0's own rollout code feeding prime-rl's or Unsloth's SFT, then a small custom GRPO trainer on HF `Qwen3_5ForCausalLM` with file-based vLLM reloads. Do not spend more than a day on any one framework.
- **Docker safety:** cap container starts and concurrent Docker calls with a semaphore, as DeepSWE's daemon crash shows. Label containers per run and clean up only those, in keeping with the shared-daemon rule. Enroot or Singularity are the fallback if the daemon cannot cope.
- **Budgets for training may be tighter than evaluation, as long as this is disclosed.** A 100- to 150-step cap and a short test timeout reduce stragglers, as [DeepSWE did with 5 minutes](https://www.together.ai/blog/deepswe). Masking timed-out trajectories rather than treating them as failures is also its precedent. The tradeoff is that the policy never practices the last 100 of the 250 steps it is allowed in evaluation.

### Gaps
- Whether SWE-smith tasks fetch branches from GitHub `swesmith/*` mirrors at run time, or whether images contain everything, was not verified. It affects sandbox network settings.
- SWE-Gym's and SWE-smith's compatibility with EvalScope's grading format was not verified. Fail-to-pass and pass-to-pass fields are shared, and test command specs need checking.
- The full SWE-smith repo list was not intersected with the two test suites here. This must be a machine check in the build.
- MiMo repo overlap with test suites was not checked. Its repo column could not be read from the viewer statistics.
- The provenance of SWE-smith's expert trajectories, and any license constraints that come with it, were not established. They also use SWE-agent's tool interface rather than Track A's single `bash`, so they would need conversion, which is why self-generated rollouts are preferred.
- Whether vLLM returns exact token ids and logprobs on the chat route with tool parsers was not confirmed for 0.30.0. rLLM and prime-rl handle this in their own layers, and a custom loop must check it.

## What do these frameworks do about checkpoint storage and retention under limited disk?

### Takeaway
Retention is opt-in almost everywhere and the defaults are not safe to assume, so set it explicitly. With 131 GB free on `/fsx`, one resumable checkpoint with optimizer state is roughly 28 to 75 GB, so keep resumable state on node-local disk (one or two copies) and put only 9.3 GB HF exports on `/fsx`.

### Cited Findings
- **prime-rl:** [checkpointing is off by default to save disk; `--ckpt.interval`, `--ckpt.keep-last` and `--ckpt.keep-interval` control it; trainer state is FSDP-sharded DCP with optimizer, and inference stores nothing](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/training.md). [One example uses `interval = 10`, `keep_last = 1`, `keep_interval = 200`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/examples/extra/vlm/rl-qwen3.5.toml).
- **verl:** [`save_freq: -1` by default and `max_actor_ckpt_to_keep: null`](https://github.com/verl-project/verl/blob/main/verl/trainer/config/ppo_trainer.yaml), meaning no retention limit is set.
- **slime:** [`--save-hf`, `--no-save-optim`, and disk sync directories that are cleaned unless `--update-weight-disk-keep-files` is set](https://github.com/THUDM/slime/blob/main/slime/utils/arguments.py). [Its fully async example points checkpoints at `/tmp` with `--save-interval 9999`](https://github.com/THUDM/slime/blob/main/examples/fully_async/run-qwen3.5-9B-fully_async.sh). [Delta sync sends only changed weight bytes over shared storage](https://github.com/THUDM/slime/blob/main/docs/en/advanced/delta-weight-sync.md).
- **SkyRL:** [config has `hf_save_interval` and `async_dist_ckpt_save`, and an option to keep optimizer state on node-local disk](https://github.com/NovaSky-AI/SkyRL/blob/main/skyrl/train/config/config.py).
- **Sunabako:** [`image_cache_max_bytes` and `image_cache_min_free_bytes` bound its image cache](https://github.com/THUDM/slime/blob/main/examples/coding_agent_rl/README.md).
- **ART:** [saves a new LoRA each iteration to a local directory](https://github.com/OpenPipe/ART).
- Project facts: 131 GB free on the shared file system (assignment).

### Inferences

**Size per checkpoint** (from the 4.66B parameter count)

| Checkpoint | Size |
|---|---:|
| HF export, BF16 | 9.3 GB |
| LoRA adapter | Under 1 GB (estimate) |
| Resumable with BF16 optimizer state | About 28 GB |
| Resumable with FP32 weights and optimizer state | About 56 GB, up to 75 GB with gradients or extra state |

**Proposed retention plan**
- Resumable: `keep_last = 1` to 2 on node-local disk, every 25 to 50 updates. Copy the most recent to `/fsx` only at planned stop points, because node-local data is lost if the job moves to another node. Note that the node-local disk is the 500 GB Docker volume shared with others, so this also competes with images.
- HF exports on `/fsx`: 6 to 10 validation-selected milestones at 9.3 GB is 56 to 93 GB, which leaves too little room. Keep at most about 5 (47 GB), and delete only with team confirmation as project rules require.
- Weight transfer: use NCCL rather than disk for frequent updates, which avoids a 9.3 GB write per update. A file-based fallback should write to node-local disk or `/dev/shm` and overwrite in place.
- Trajectories: 50k rollouts x 50k tokens is 2.5B tokens, or about 10 GB of text and 20 GB of ids and logprobs before compression, and perhaps 10 GB compressed. That holds only if each rollout is stored once, as its final conversation. Logging the full prompt at every turn multiplies this by about 40, which would fill the disk.
- A total `/fsx` budget of about 60 to 70 GB (checkpoints plus trajectories) is feasible with 131 GB free, but it leaves little margin if other users or baseline runs also write there. Add a free-space check before each write.

### Gaps
- SkyRL's retention limit setting was not confirmed; my search of its config only found the save-interval and async options.
- AReaL, OpenRLHF, NeMo RL, TRL and Unsloth retention settings were not read.
- Local NVMe availability other than the shared Docker volume is not public and needs checking on the cluster.
