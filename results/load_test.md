# Serving load test

Job 53836 on `ip-10-0-151-158`, 2026-11-02, one GPU, 3 minutes per point. Raw numbers are in `load_test.json`. Each agent replayed a real conversation from SWE-Gym run `smoke4` at the run's sampling settings, with 512 output tokens per request and a 1 to 8 second simulated tool delay.

| Setting | Agents per GPU | Requests/min | Output tokens/s | p95 latency | Peak KV cache | Peak queue | Errors |
|---|---|---|---|---|---|---|---|
| Default, 1 replica | 8 | 64.3 | 549 | 3.2 s | 2.6% | 0 | 0 |
| Default, 1 replica | 16 | 122.3 | 1,044 | 3.8 s | 4.8% | 0 | 0 |
| Default, 1 replica | 32 | 213.7 | 1,823 | 5.1 s | 13.2% | 0 | 0 |
| `--max-num-batched-tokens 32768` | 8 | 64.0 | 546 | 3.2 s | 2.5% | 0 | 0 |
| `--max-num-batched-tokens 32768` | 16 | 122.0 | 1,041 | 3.9 s | 5.9% | 0 | 0 |
| `--max-num-batched-tokens 32768` | 32 | 213.7 | 1,823 | 5.1 s | 13.2% | 0 | 0 |
| 2 replicas | 8 | 48.7 | 415 | 5.9 s | 6.6% | 0 | 0 |
| 2 replicas | 16 | 89.3 | 762 | 6.4 s | 12.8% | 0 | 0 |
| 2 replicas | 32 | 161.3 | 1,377 | 8.3 s | 22.8% | 0 | 0 |

**Chosen:** the default, one replica per GPU. Two replicas were about 25% slower, and the larger batch limit made no measurable difference.

**Limits of this test:** the highest load tested didn't saturate a GPU, so its true capacity is unknown. Conversations reached at most 101 turns, so the longest real runs will have longer prompts than these. Earlier attempts (jobs 53493 and 53786) produced no valid data and were discarded: a replay bug caused 400 errors, then the GPUs on the assigned node were already in use.
