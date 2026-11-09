"""One weighted-sequence trainer for both SFT and RL.

Input is a directory of shards. Each example has token ids, the positions the model is trained on
(what it generated, never tool output), and a weight: 1 for SFT, the advantage for RL.

Run with torchrun, one process per GPU. Weights stay in FP32 because a 1e-5 update is lost to rounding
in BF16. See OffloadedAdamW for how the optimizer still fits next to long conversations.
"""
import argparse
import json
import math
import os
import random
import shutil
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModelForImageTextToText


class OffloadedAdamW:
    """AdamW whose moments wait in CPU memory and visit the GPU one parameter at a time for the update.

    On the GPU they'd take memory that long conversations need, and computing on the CPU is much slower.
    All ranks apply the same update, so weights stay identical.
    """

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.lr, self.betas, self.eps = params, lr, betas, eps
        self.m = [torch.zeros_like(p, device='cpu') for p in params]  # noqa
        self.v = [torch.zeros_like(p, device='cpu') for p in params]
        self.t = 0

    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.betas
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for i, p in enumerate(self.params):
            g = p.grad
            m = self.m[i].to(p.device).mul_(b1).add_(g, alpha=1 - b1)
            v = self.v[i].to(p.device).mul_(b2).addcmul_(g, g, value=1 - b2)
            p.addcdiv_(m, v.div(c2).sqrt_().add_(self.eps), value=-self.lr / c1)
            self.m[i].copy_(m)
            self.v[i].copy_(v)

    def state(self):
        return {'m': self.m, 'v': self.v, 't': self.t}

    def load_broadcast(self, path, rank, device):
        """Rank 0 reads the saved state and sends it to the other GPUs, so the file is read once, not once per GPU."""
        saved = torch.load(path, map_location='cpu', weights_only=True) if rank == 0 else None
        t = torch.tensor([saved['t'] if saved else 0], device=device)
        dist.broadcast(t, src=0)
        self.t = int(t.item())
        for i in range(len(self.params)):
            for name, store in (('m', self.m), ('v', self.v)):
                buf = saved[name][i].to(device) if saved else torch.empty_like(store[i], device=device)
                dist.broadcast(buf, src=0)
                store[i].copy_(buf)


@torch.no_grad()
def sync_grads(params, clip):
    """Sum gradients over GPUs in place, one parameter at a time to avoid a second copy of them all, then clip."""
    total = torch.zeros(1, device=params[0].device, dtype=torch.float64)
    for q in params:
        if q.grad is None:
            q.grad = torch.zeros_like(q)
        dist.all_reduce(q.grad, op=dist.ReduceOp.SUM)
        total += q.grad.double().pow(2).sum()
    norm = total.sqrt().item()
    if not math.isfinite(norm):
        raise SystemExit(f'gradient norm is {norm}')
    if clip and norm > clip:
        for q in params:
            q.grad.mul_(clip / norm)
    return norm


def load_examples(path, max_tokens, truncate=False):
    """With truncate, a long example keeps its first max_tokens tokens (RL: the reward still applies to them)."""
    examples, dropped = [], 0
    for shard in sorted(Path(path).glob('*.jsonl')):
        for line in open(shard):
            e = json.loads(line)
            # No trained tokens happens when a run's first turn starts past the point it was cut.
            if truncate and len(e['input_ids']) > max_tokens:
                e['input_ids'] = e['input_ids'][:max_tokens]
                e['train_positions'] = [i for i in e['train_positions'] if i < max_tokens]
            if len(e['input_ids']) > max_tokens or not e['train_positions']:
                dropped += 1
            else:
                examples.append(e)
    return examples, dropped


def sequence_loss(model, example, device):
    """Summed negative log-likelihood on trained positions. The head runs only there, which saves most of the memory."""
    ids = torch.tensor(example['input_ids'], device=device).unsqueeze(0)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    # A token at position i is predicted from position i - 1. Logits for a whole conversation take about 20 GB,
    # so they're computed in chunks and recomputed for the backward pass.
    targets = torch.tensor(example['train_positions'], device=device)

    def chunk_logp(h, t):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model.lm_head(h)
        return torch.log_softmax(logits.float(), dim=-1).gather(1, t.unsqueeze(1)).squeeze(1)
    picked = torch.cat([checkpoint(chunk_logp, hidden[targets[i:i + 1024] - 1], ids[0, targets[i:i + 1024]], use_reentrant=False)
                        for i in range(0, targets.numel(), 1024)])
    return -picked.sum(), targets.numel(), picked.detach().exp().mean().item()


def batches(examples, rank, world, tokens_per_step, seed):
    """Group examples into steps of about tokens_per_step trained tokens, and deal each step to GPUs.

    Attention cost grows with the square of length, so that's what gets balanced. The slowest GPU sets the step's time.
    """
    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    group, count = [], 0
    for i in order:
        group.append(i)
        count += len(examples[i]['train_positions'])
        if count >= tokens_per_step:
            loads, own = [0] * world, [[] for _ in range(world)]
            for j in sorted(group, key=lambda j: -len(examples[j]['input_ids'])):
                r = loads.index(min(loads))
                own[r].append(j)
                loads[r] += len(examples[j]['input_ids']) ** 2
            yield own[rank], count
            group, count = [], 0
    # An incomplete last step is dropped, so every rank takes the same number of steps.


def save_export(model, source, out, rank, must_succeed=False):
    """A complete Hugging Face model directory that vLLM can serve, in BF16 like the original.

    /fsx can fill up because other people use it too. A long run carries on through a failed save, and RL, which
    needs each export to continue, waits for space instead.
    """
    if rank != 0:
        return
    tmp = Path(str(out) + '.tmp')
    state = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
    for attempt in range(12 if must_succeed else 1):
        try:
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            # Small files, because each /fsx storage target may have under 1 GB free. vLLM reads shards as usual.
            model.save_pretrained(tmp, state_dict=state, safe_serialization=True, max_shard_size='250MB')
            for f in Path(source).iterdir():
                if f.is_file() and not f.name.endswith('.safetensors') and f.name != 'model.safetensors.index.json':
                    shutil.copy(f, tmp / f.name)  # Includes the source's config, since training changes neither.
            shutil.rmtree(out, ignore_errors=True)
            tmp.rename(out)
            return
        except Exception as error:
            print(f'could not save {out}: {error!r}', flush=True)
            shutil.rmtree(tmp, ignore_errors=True)
            if must_succeed:
                time.sleep(300)
    if must_succeed:
        raise SystemExit(f'gave up saving {out}')


def rl_step(model, params, opt, examples, a, rank, world, device):
    """One policy-gradient step over a whole update's rollouts, so that every rollout's advantage counts once."""
    loads, own = [0] * world, []
    for i in sorted(range(len(examples)), key=lambda i: -len(examples[i]['input_ids'])):
        r = loads.index(min(loads))
        loads[r] += len(examples[i]['input_ids'])
        if r == rank:
            own.append(i)
    count = sum(len(e['train_positions']) for e in examples)
    for i in own:
        try:
            loss, _, _ = sequence_loss(model, examples[i], device)
            (examples[i]['weight'] * loss / count).backward()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f'rank {rank}: out of memory on a {len(examples[i]["input_ids"])}-token sequence, skipped', flush=True)
        loss = None
    torch.cuda.empty_cache()  # Room for the gradient all-reduce, which failed when memory ran out.
    norm = sync_grads(params, a.grad_clip)
    opt.lr = a.lr
    opt.step()
    for q in params:
        q.grad = None
    return norm


def learner(model, params, opt, a, rank, world, device):
    """Hold the model and Adam's state between updates, so RL doesn't reset the optimizer each time."""
    root = Path(a.learner_dir)
    k = int(os.environ.get('RL_FIRST_UPDATE', 0))
    saved = root / 'learner_state'
    if (saved / 'optim.pt').exists():  # Jobs get killed: carry on with the optimizer state saved last time.
        opt.load_broadcast(saved / 'optim.pt', rank, device)
        if rank == 0:
            print(f'loaded optimizer state from {saved}', flush=True)
    while True:
        # Rank 0 decides, since ranks can see a shared file at slightly different times.
        ready = root / f'update_{k}' / 'examples' / 'READY'
        state = torch.tensor([2 if (root / 'STOP').exists() else int(ready.exists())], device=device)
        dist.broadcast(state, src=0)
        if state.item() == 2:
            break
        if state.item() == 0:
            time.sleep(10)
            continue
        t0 = time.time()
        examples, dropped = load_examples(ready.parent, a.max_tokens, truncate=True)
        norm = rl_step(model, params, opt, examples, a, rank, world, device) if examples else 0.0
        save_export(model, a.model, root / f'update_{k}' / 'policy', rank, must_succeed=True)
        dist.barrier()
        if rank == 0:
            (root / f'update_{k}' / 'learner.json').write_text(json.dumps({'examples': len(examples), 'dropped': dropped, 'grad_norm': norm, 'seconds': round(time.time() - t0)}))
            print(f'update {k}: {len(examples)} examples, grad norm {norm:.3f}, {time.time() - t0:.0f} s', flush=True)
            if k % 5 == 0:
                # Full-precision weights and optimizer state, so a killed job resumes where it was. The exported
                # policy above is BF16 and would lose updates this small.
                tmp = saved.with_name(saved.name + '.tmp')
                shutil.rmtree(tmp, ignore_errors=True)
                (tmp / 'model').mkdir(parents=True)
                model.save_pretrained(tmp / 'model', state_dict={n: v.detach().cpu() for n, v in model.state_dict().items()},
                                      safe_serialization=True, max_shard_size='2GB')
                for f in Path(a.model).iterdir():
                    if f.is_file() and not f.name.endswith('.safetensors') and f.name != 'model.safetensors.index.json':
                        shutil.copy(f, tmp / 'model' / f.name)
                torch.save(opt.state(), tmp / 'optim.pt')
                (tmp / 'update.json').write_text(json.dumps({'update': k}))
                shutil.rmtree(saved, ignore_errors=True)
                tmp.rename(saved)
        dist.barrier()
        k += 1


def one_step(model, params, opt, a, rank, world, device):
    """One RL step as its own process, for running on the rollout node between rollout rounds.

    Full-precision weights and Adam's state go to --state-dir after the step and come back before the next, so
    nothing is lost by exiting: BF16 exports alone would round away updates of 1e-6.
    """
    update = Path(a.one_step)
    state = Path(a.state_dir)
    if (state / 'optim.pt').exists():
        opt.load_broadcast(state / 'optim.pt', rank, device)
    t0 = time.time()
    examples, dropped = load_examples(update / 'examples', a.max_tokens)
    norm = rl_step(model, params, opt, examples, a, rank, world, device) if examples else 0.0
    save_export(model, a.model if not (state / 'model').exists() else state / 'model', update / 'policy', rank, must_succeed=True)
    if rank == 0:
        tmp = state.with_name(state.name + '.tmp')
        shutil.rmtree(tmp, ignore_errors=True)
        (tmp / 'model').mkdir(parents=True)
        model.save_pretrained(tmp / 'model', state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                              safe_serialization=True, max_shard_size='2GB')
        for f in Path(a.model if not (state / 'model').exists() else state / 'model').iterdir():
            if f.is_file() and not f.name.endswith('.safetensors') and f.name != 'model.safetensors.index.json':
                shutil.copy(f, tmp / 'model' / f.name)
        torch.save(opt.state(), tmp / 'optim.pt')
        shutil.rmtree(state, ignore_errors=True)
        tmp.rename(state)
        (update / 'learner.json').write_text(json.dumps({'examples': len(examples), 'dropped': dropped, 'grad_norm': norm, 'seconds': round(time.time() - t0)}))
        print(f'{update.name}: {len(examples)} examples, grad norm {norm:.3f}, {time.time() - t0:.0f} s', flush=True)
    dist.barrier()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--lr-warmup-steps', type=int, default=20)
    p.add_argument('--epochs', type=float, default=1.0)
    p.add_argument('--tokens-per-step', type=int, default=160000, help='trained tokens per optimizer step, over all GPUs')
    p.add_argument('--max-tokens', type=int, default=48000)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--beta2', type=float, default=0.999)
    p.add_argument('--eps', type=float, default=1e-8)
    p.add_argument('--save-epochs', default='0.5,1')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max-steps', type=int, default=0, help='stop early, for smoke tests')
    p.add_argument('--resume-every', type=int, default=20, help='overwrite <out>/latest this often, in steps')
    p.add_argument('--one-step', default='', help='RL: train once on <update dir>/examples, export <update dir>/policy, and exit')
    p.add_argument('--state-dir', default='', help='with --one-step: full-precision weights and optimizer state between steps')
    p.add_argument('--learner-dir', default='', help='RL: wait for <dir>/update_N/examples/READY, take one step on them, export <dir>/update_N/policy')
    a = p.parse_args()

    # Saving to a nearly full /fsx can be slow, and the other GPUs wait for it at a barrier.
    dist.init_process_group('nccl', timeout=timedelta(hours=3))
    rank, world = dist.get_rank(), dist.get_world_size()
    device = f'cuda:{os.environ.get("LOCAL_RANK", 0)}'
    torch.cuda.set_device(device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # Nodes get taken mid-run, so a restart picks up from the last save. Adam's state isn't kept, so it warms up again.
    latest = out / 'latest'
    start_step = json.loads((latest / 'step.json').read_text())['step'] if (latest / 'step.json').exists() and not (a.learner_dir or a.one_step) else 0
    source = latest if start_step else a.model
    if a.one_step and (Path(a.state_dir) / 'model').exists():
        source = Path(a.state_dir) / 'model'  # Full precision, from the step before.
    model = AutoModelForImageTextToText.from_pretrained(source, dtype=torch.float32, attn_implementation='sdpa').to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    for name, param in model.named_parameters():
        param.requires_grad_(not any(k in name for k in ('visual', 'vision')))
    params = [q for q in model.parameters() if q.requires_grad]
    model.train()
    opt = OffloadedAdamW(params, a.lr, betas=(0.9, a.beta2), eps=a.eps)
    if a.one_step:
        one_step(model, params, opt, a, rank, world, device)
        dist.destroy_process_group()
        return
    if a.learner_dir:
        learner(model, params, opt, a, rank, world, device)
        dist.destroy_process_group()
        return

    examples, dropped = load_examples(a.data, a.max_tokens)
    total_trained = sum(len(e['train_positions']) for e in examples)
    steps_per_epoch = max(1, total_trained // a.tokens_per_step)
    total_steps = int(steps_per_epoch * a.epochs)
    saves = {max(1, int(float(s) * steps_per_epoch)): s for s in a.save_epochs.split(',')}
    if rank == 0:
        (out / 'run.json').write_text(json.dumps({**vars(a), 'examples': len(examples), 'dropped_too_long': dropped,
                                                  'trained_tokens': total_trained, 'steps_per_epoch': steps_per_epoch,
                                                  'world': world}, indent=1))
        print(f'{len(examples)} examples ({dropped} too long), {total_trained} trained tokens, {steps_per_epoch} steps per epoch', flush=True)

    step, started, epoch = 0, time.time(), 0
    log = open(out / 'train_log.jsonl', 'a') if rank == 0 else None
    while step < total_steps:
        for own, count in batches(examples, rank, world, a.tokens_per_step, a.seed + epoch):
            if step < start_step:  # Same seed, same order, so these are the steps already done.
                step += 1
                continue
            t0 = time.time()
            nll, tokens, conf = 0.0, 0, []
            for i in own:
                try:
                    loss, n, c = sequence_loss(model, examples[i], device)
                    # Divide by the step's token count so the gradient is an average over all GPUs.
                    (examples[i].get('weight', 1.0) * loss / count).backward()
                except torch.cuda.OutOfMemoryError:
                    # One long sequence shouldn't end a long run. Its partial gradient is a small part of the step.
                    loss = None
                    torch.cuda.empty_cache()
                    print(f'rank {rank}: out of memory on a {len(examples[i]["input_ids"])}-token sequence, skipped', flush=True)
                    continue
                nll, tokens = nll + loss.item(), tokens + n
                conf.append(c)
                del loss
            t1 = time.time()
            norm = sync_grads(params, a.grad_clip)
            opt.lr = a.lr * min(1.0, (step + 1 - start_step) / a.lr_warmup_steps)
            t2 = time.time()
            opt.step()
            t3 = time.time()
            for q in params:
                q.grad = None
            step += 1

            stat = torch.tensor([nll, tokens], device=device, dtype=torch.float64)
            dist.all_reduce(stat, op=dist.ReduceOp.SUM)
            if rank == 0:
                row = {'step': step, 'of': total_steps, 'nll_per_token': stat[0].item() / max(stat[1].item(), 1), 'grad_norm': norm,
                       'lr': opt.lr, 'step_s': round(time.time() - t0, 1), 'model_s': round(t1 - t0, 1), 'sync_s': round(t2 - t1, 1), 'adam_s': round(t3 - t2, 1), 'sequences': len(own), 'elapsed_h': round((time.time() - started) / 3600, 3),
                       'gpu_gb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}
                log.write(json.dumps(row) + '\n')
                log.flush()
                print(row, flush=True)
            if step in saves:
                save_export(model, a.model, out / f'epoch_{saves[step]}', rank)
                dist.barrier()
            if step % a.resume_every == 0:
                save_export(model, a.model, latest, rank)
                if rank == 0 and latest.exists():
                    (latest / 'step.json').write_text(json.dumps({'step': step}))
                dist.barrier()
            if step >= total_steps or (a.max_steps and step >= a.max_steps):
                break
        if a.max_steps and step >= a.max_steps:
            break
        epoch += 1
    if a.max_steps:
        save_export(model, a.model, out / 'smoke_export', rank)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
