"""Peak GPU memory of one RL training sequence at several lengths, to choose the training window (2026-11-12).

Uses the trainer's own sequence_loss on one GPU, with the model in FP32 as in training. With --offload, the activations
saved for the backward pass wait in CPU memory (torch.autograd.graph.save_on_cpu), which trades speed for memory.
  python training/mem_test.py --example <shard.jsonl> --lengths 40000,64000,96000 [--offload]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trainer import sequence_loss  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--example', required=True, help='a shard; its longest example is used, cut to each length')
    p.add_argument('--model', default='/fsx/dhruv.savot/CS769_Models/Qwen3.5-4B')
    p.add_argument('--lengths', default='40000,64000,96000')
    p.add_argument('--offload', action='store_true')
    a = p.parse_args()
    device = 'cuda:0'
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float32, attn_implementation='sdpa').to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    model.train()
    rows = [json.loads(l) for l in open(a.example)]
    longest = max(rows, key=lambda r: len(r['input_ids']))
    base_ids = longest['input_ids']
    while len(base_ids) < max(int(x) for x in a.lengths.split(',')):
        base_ids = base_ids + longest['input_ids']  # Repeated to reach the length; memory depends on length, not content.
    for n in (int(x) for x in a.lengths.split(',')):
        ids = base_ids[:n]
        example = {'input_ids': ids, 'train_positions': list(range(n // 2, n))}
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            if a.offload:
                with torch.autograd.graph.save_on_cpu(pin_memory=True):
                    loss, _, _ = sequence_loss(model, example, device)
            else:
                loss, _, _ = sequence_loss(model, example, device)
            (loss / len(example['train_positions'])).backward()
            torch.cuda.synchronize()
            result = {'tokens': n, 'ok': True, 'nll': round(loss.item() / len(example['train_positions']), 5), 'peak_gb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), 'seconds': round(time.time() - t0, 1)}
        except torch.cuda.OutOfMemoryError:
            result = {'tokens': n, 'ok': False, 'peak_gb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), 'seconds': round(time.time() - t0, 1)}
        model.zero_grad(set_to_none=True)
        loss = None
        print(json.dumps({**result, 'offload': a.offload}), flush=True)


if __name__ == '__main__':
    main()
