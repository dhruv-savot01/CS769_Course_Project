# CS769 Course Project: Long-Horizon RL for Coding Agents

Post-training **Qwen3.5-4B** with long-horizon agentic reinforcement learning to improve it as a software-engineering agent, evaluated on **SWE-bench Verified** and **SWE-bench Multilingual** in a minimal, bash-only agent harness (EvalScope). The project's success measure is the trained model's gain over base Qwen3.5-4B in the same harness, budgets and settings.

The full history (every experiment, every decision with its reasoning, negative results, infrastructure incidents) is in **[`results/PROJECT_REPORT.md`](results/PROJECT_REPORT.md)**.

## Results

Final model: **RL v8 update 5** (RL v7 updates 0-25, then RL v8 updates 0-5; 32 optimizer steps in total). All numbers are over the full suites in EvalScope's agentic SWE-bench harness (one `bash` tool, 250 steps, 2 h per task, 30 min per command, 16 GB / 4 CPU sandbox, sampling T 0.6 / top-p 0.95 / top-k 20). Crashes and unfinished tasks count as failures; gains are paired bootstrap 95% CIs over tasks.

| Benchmark | Base Qwen3.5-4B | RL v7 update 25 | **RL v8 update 5 (final)** | Final vs base |
|---|---|---|---|---|
| SWE-bench Verified (500) | 32.8% | 51.8% | **54.6%** | **+21.8** (+17.4 to +26.2) |
| SWE-bench Multilingual (300) | 15.3% | 36.7% | **37.7%** | **+22.3** (+17.0 to +27.7) |
| Held-out multi-language set (293) | 6.5% | – | **13.3%** | **+6.8** (+3.1 to +10.6) |
| SWE-Bench ProMax (170) | 14.7% | 16.5% | not run | +1.8 for update 25 (−2.4 to +5.9) |

- **Held-out set (`heldout_ml_v1`):** 293 tasks from Multi-SWE-bench and SWE-bench Pro, about 40 per language across C, C++, Go, Java, JavaScript, Python, Rust and TypeScript. It includes no task from a SWE-bench test repo or from any repo used in training.
  - The gain comes from Multi-SWE-bench: +9.4 pts (+4.2 to +14.6).
  - Both models solve 0 of the 80 SWE-bench Pro tasks.
  - The biggest per-language gain is Rust: 1 → 11 of 40.
- **What changed:** most of the gain comes from reliability. The trained model rarely loops, and it nearly always submits a patch, where base often ran out of steps or submitted nothing.
- **What didn't work:** every SFT run on teacher or self-generated traces scored below base or below the RL model, because it brought back the looping that RL removes. The report covers those runs, along with RL variants with partial-credit rewards and multi-step clipped updates.

See the report's Limitations section (§11.2) for validity caveats. Among them:
- EvalScope's grading was never checked against the official SWE-bench grader.
- The test images were not scrubbed of future git history (identical for base and trained models).
- The held-out graders were validated on one task each.

## Repository layout

| Path | Contents |
|---|---|
| `evals/` | Evaluation pipeline. `baseline.py` is the multi-node scheduler that serves the model with vLLM and runs EvalScope (and OpenHands) jobs. `swe_image.py` and `grade_image_task.py` hold the image-based task suites and their graders (SWE-rebench, R2E-Gym, ProMax, Multi-SWE-bench, SWE-bench Pro). Also: `node_worker.py` (work queue), `summarize.py`, `paired_bootstrap.py`, `failure_modes.py`. |
| `training/` | `trainer.py` (SFT and the RL learner), `rl_loop.py` (RL coordinator: rollouts, examples, learner, pool), `rl_examples.py` (rewards, leave-one-out advantages, loop gate). |
| `data/` | Builders for training and validation data, RL pools and held-out sets. `exclusions.json` is the machine-checked list of test repos and instances that training may never touch. |
| `configs/` | Run configurations: baseline and test runs, validation, screening, `rl_v*.json`, held-out runs, and task lists under `configs/tasks/`. |
| `scripts/` | Slurm and queue helpers (`node_worker.sbatch`, `score_kept.sh`, `queue_val50.sh`, `serve_two_models.sh`, ...). |
| `results/` | `PROJECT_REPORT.md` (full write-up), `baseline.md`, `post_training_log.md` (chronological lab log), `test_runs.md` (every test-suite run), and the examiner reviews of the report. |
| `research_notes/` | Literature surveys and diagnoses written during the project. |
| `CLAUDE.md` | Project rules: held-out-data policy, harness decisions and cluster constraints. |

Datasets, checkpoints and run directories are not in the repo. Datasets live under a separate data root (default `/fsx/dhruv.savot/CS769_Datasets`), and runs and checkpoints live under `/home/cs769_dhruv/runs/`.

## Key commands

```bash
# Base-model baseline / test run (EvalScope; see configs/baseline.json, configs/test_v2_evalscope.json)
sbatch scripts/baseline.sbatch

# Score a checkpoint on the validation sets (50 tasks x 3 runs, Python and non-Python)
scripts/queue_val50.sh <name> <policy dir>

# SFT (restart resumes from <out>/latest)
DATA=/path/to/data OUT=/path/to/out sbatch -w <node> scripts/train.sbatch

# RL coordinator (example: RL v8 from RL v7 update 25)
python training/rl_loop.py --root <run dir> --config configs/rl_v8_stage2.json --pool <pool.txt> \
  --start-policy <rl-v7/kept/update_25> --colocate-learner --max-tokens 48000

# Paired bootstrap between two runs on the same tasks
python evals/paired_bootstrap.py --tasks <task list> --model <run dir> --base <run dir>
```

Work runs through a file-based queue on held nodes (`evals/node_worker.py`; items are JSON files in `<runs>/workqueue/pending`).

**Pinned components:**
- Qwen3.5-4B at revision `851bf6e`;
- vLLM 0.30.0 with `--tool-call-parser qwen3_coder --reasoning-parser qwen3`;
- EvalScope 1.14.1 with `swebench==4.1.0`.

## Rules followed

- The SWE-bench test suites were never used for training, reward shaping, prompts or checkpoint selection. Training and validation repos don't overlap test repos.
- Every test-suite run was approved in advance and is logged in `results/test_runs.md`: 5 runs in total, plus 2 ProMax runs.
- Checkpoints were chosen on validation sets held out from the training sources.
