"""Evaluate checkpoints on fresh mazes.

  python evaluate.py --loop ckpt/loop.pt --ar ckpt/ar4.pt ckpt/ar8.pt --count 500

Reports exact-match accuracy (the unique shortest path) per maze size, for plain
pathfinding and for replanning (a wall appears mid-route; committed prefix is fixed).
For LoopDiff it sweeps test-time compute: S denoising steps x r core iterations.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from common import ar_generate, coords, loop_generate
from data import make_pool
from models import ARModel, LoopDiff

SIZES = (4, 5, 7, 10)  # grids 9, 11 (trained) / 15, 21 (extrapolation)
LOOP_CONFIGS = [  # (S denoise steps, r core iterations per step, remask)
    (8, 1, True), (8, 2, True), (8, 4, True), (8, 8, True), (8, 16, True),
    (1, 8, True), (4, 8, True), (16, 8, True), (32, 8, True),
    (16, 8, False),
]
LOCAL_CONFIGS = [  # local-attention cores need many iterations to propagate across the maze
    (1, 16, True), (1, 32, True), (1, 64, True), (1, 128, True), (1, 256, True),
    (8, 16, True), (8, 32, True), (16, 32, True), (8, 32, False),
]


def test_pools(count):
    cache = f"pools/test_{count}.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        out = {}
        for n in SIZES:
            for kind in ("plain", "replan"):
                pre = f"{n}_{kind}_"
                out[(n, kind)] = {k[len(pre):]: z[k] for k in z.files if k.startswith(pre)}
        return out
    out, flat = {}, {}
    for n in SIZES:
        for kind, frac in (("plain", 0.0), ("replan", 1.0)):
            p = make_pool(n, count, replan_frac=frac, seed=10_000 + n * 7 + int(frac))
            p.pop("n")
            out[(n, kind)] = p
            for k, v in p.items():
                flat[f"{n}_{kind}_{k}"] = v
    np.savez(cache, **flat)
    return out


def load(path, dev):
    """torch .pt from train.py, or .npz + .json from jax_train.py (evaluated in fp32,
    matching the JAX trainer's fp32 RMSNorm)."""
    if path.endswith(".npz"):
        a = json.load(open(path[:-4] + ".json"))
        state = {k: torch.from_numpy(v.copy()) for k, v in np.load(path).items()}
        bf16 = False
    else:
        ck = torch.load(path, map_location="cpu")
        a, state, bf16 = ck["args"], ck["state"], True
    heads = a.get("heads", 6)
    m = LoopDiff(d=a["d"], heads=heads, radius=a.get("radius", 0)) if a["model"] == "loop" else ARModel(d=a["d"], heads=heads, n_layers=a["layers"])
    m.load_state_dict(state)
    m.bf16 = bf16
    return m.to(dev).eval()


def eval_loop(model, pool, S, r, remask, dev, chunk=None):
    G = pool["types"].shape[1]
    chunk = chunk or (250 if G <= 15 else 100)
    ok = []
    for i in range(0, len(pool["k"]), chunk):
        idx = np.arange(i, min(i + chunk, len(pool["k"])))
        B = len(idx)
        types = torch.from_numpy(pool["types"][idx].reshape(B, -1)).long().to(dev)
        target = torch.from_numpy(pool["target"][idx].reshape(B, -1)).long().to(dev)
        clamp = torch.from_numpy(pool["clamp"][idx].reshape(B, -1)).to(dev)
        rows, cols = coords(G, B, dev, offset=False, rng=None)
        with torch.autocast(torch.device(dev).type, dtype=torch.bfloat16, enabled=model.bf16):
            canvas = loop_generate(model, types, clamp, rows, cols, S=S, r=r, remask=remask)
        ok.append((canvas == target).all(1).cpu())
    return torch.cat(ok).float().mean().item()


def eval_ar(model, pool, dev, chunk=None):
    G = pool["types"].shape[1]
    chunk = chunk or (250 if G <= 11 else 100 if G <= 15 else 40)  # sequences grow ~G^2
    ok = []
    for i in range(0, len(pool["k"]), chunk):
        idx = np.arange(i, min(i + chunk, len(pool["k"])))
        with torch.autocast(torch.device(dev).type, dtype=torch.bfloat16, enabled=model.bf16):
            ok.append(ar_generate(model, pool, idx, dev))
    return float(np.concatenate(ok).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", nargs="*", default=[])
    ap.add_argument("--ar", nargs="*", default=[])
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--quick", action="store_true", help="one loop config, for smoke tests")
    args = ap.parse_args()
    dev = args.device
    pools = test_pools(args.count)
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    configs = [(8, 8, True)] if args.quick else LOOP_CONFIGS
    for path in args.loop:
        m = load(path, dev)
        cfgs = configs if not m.radius or args.quick else LOCAL_CONFIGS
        for (n, kind), pool in pools.items():
            for S, r, remask in cfgs:
                t = time.time()
                acc = eval_loop(m, pool, S, r, remask, dev)
                key = f"{os.path.basename(path)}|{2*n+1}|{kind}|S{S}r{r}{'' if remask else '-noremask'}"
                res[key] = acc
                print(f"{key}: {acc:.3f} ({time.time() - t:.1f}s)", flush=True)
            json.dump(res, open(args.out, "w"), indent=1)
    for path in args.ar:
        m = load(path, dev)
        for (n, kind), pool in pools.items():
            t = time.time()
            acc = eval_ar(m, pool, dev)
            key = f"{os.path.basename(path)}|{2*n+1}|{kind}|greedy"
            res[key] = acc
            print(f"{key}: {acc:.3f} ({time.time() - t:.1f}s)", flush=True)
            json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
