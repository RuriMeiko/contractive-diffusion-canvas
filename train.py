"""Train a LoopDiff or AR model on pooled maze data.

  python train.py --model loop --out ckpt/loop.pt
  python train.py --model ar --layers 4 --out ckpt/ar4.pt
"""
from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import torch

from common import ar_batch, ar_loss, loop_batch, loop_loss
from data import make_pool
from models import ARModel, LoopDiff, n_params

TRAIN_SIZES = (4, 5)  # 9x9 and 11x11 grids


def get_pools(path="pools/train.npz", count=200_000):
    if os.path.exists(path):
        z = np.load(path)
        return {n: {k[len(f"{n}_"):]: z[k] for k in z.files if k.startswith(f"{n}_")} for n in TRAIN_SIZES}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pools, flat = {}, {}
    for n in TRAIN_SIZES:
        t = time.time()
        pools[n] = make_pool(n, count, seed=n)
        print(f"pool n={n}: {count} samples in {time.time() - t:.0f}s", flush=True)
        for k, v in pools[n].items():
            if k != "n":
                flat[f"{n}_{k}"] = v
    np.savez(path, **flat)
    return pools


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["loop", "ar"], required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--r-choices", default="1,2,3,4,5,6,7,8", help="core iterations sampled per step")
    ap.add_argument("--warm-prob", type=float, default=0.5, help="prob. of a warm-start pre-step")
    ap.add_argument("--r-prev-choices", default="", help="iterations of the warm-start pre-step (default: r-choices)")
    ap.add_argument("--compile", default="", help="torch.compile backend, e.g. 'tpu' or 'inductor'")
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--radius", type=int, default=0, help="LoopDiff local attention radius (0 = global)")
    args = ap.parse_args()
    r_choices = [int(x) for x in args.r_choices.split(",")]
    r_prev_choices = [int(x) for x in args.r_prev_choices.split(",")] if args.r_prev_choices else r_choices

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = args.device
    pools = get_pools()
    model = (LoopDiff(d=args.d, radius=args.radius) if args.model == "loop" else ARModel(d=args.d, n_layers=args.layers)).to(dev)
    print(f"{args.model}: {n_params(model) / 1e6:.2f}M params", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    warm = min(500, args.steps // 10)

    def lr_at(s):
        if s < warm:
            return args.lr * s / warm
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, args.steps - warm))))

    loop_fn, ar_fn = loop_loss, ar_loss
    if args.compile:
        loop_fn = torch.compile(loop_loss, backend=args.compile, dynamic=False)
        ar_fn = torch.compile(ar_loss, backend=args.compile, dynamic=False)
    # static AR length per maze size, so every batch of a size has one shape
    ar_len = {n: n_ * n_ + 2 + int((p["moves"] >= 0).sum(1).max())
              for n, p in pools.items() for n_ in [2 * n + 1]}

    def save(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"args": vars(args), "state": {k: v.cpu() for k, v in model.state_dict().items()}}, path)

    t0, ema = time.time(), None
    for step in range(1, args.steps + 1):
        n = TRAIN_SIZES[int(rng.integers(len(TRAIN_SIZES)))]
        pool = pools[n]
        idx = rng.integers(0, len(pool["k"]), size=args.bs)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        with torch.autocast(torch.device(dev).type, dtype=torch.bfloat16):
            if args.model == "loop":
                r = int(rng.choice(r_choices))
                r_prev = int(rng.choice(r_prev_choices)) if rng.random() < args.warm_prob else 0
                loss = loop_fn(model, *loop_batch(pool, idx, dev, rng), r=r, r_prev=r_prev)
            else:
                loss = ar_fn(model, *ar_batch(pool, idx, dev, rng, fixed_len=ar_len[n] if args.compile else None))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == 1:  # .item() syncs the device: do it rarely
            ema = loss.item() if ema is None else 0.8 * ema + 0.2 * loss.item()
        if step % 250 == 0:
            el = time.time() - t0
            print(f"step {step} loss {ema:.4f} lr {lr_at(step):.2e} {step / el:.1f} it/s "
                  f"{step * args.bs / el:.0f} samples/s eta {(args.steps - step) * el / step / 60:.0f}m", flush=True)
        if args.save_every and step % args.save_every == 0:
            save(args.out)
    save(args.out)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
