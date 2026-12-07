"""TPU-native trainer (JAX/optax) for the same LoopDiff / AR models as models.py.

Everything per step runs inside one compiled XLA program: on-device batch sampling from
pools that live in HBM, forward, backward, global-norm clip, AdamW. `lax.scan` runs K
steps per call so the host only dispatches once every K steps. The recurrent depth r is
a *traced* value (one graph per maze size): the 4 gradient iterations always run and are
masked with `where` when r < 4; the r - 4 no-grad iterations use a dynamic fori_loop.

Parameters use PyTorch's state_dict names and layouts (Linear weight = [out, in]), so a
checkpoint exported here loads straight into models.py for evaluation (in fp32).

  python jax_train.py --model loop --steps 20000 --bs 1024 --out ckpt/loop_jax
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

from data import DELTAS, N_TYPES, START, WALL

F32, BF16 = jnp.float32, jnp.bfloat16
EPS = float(np.finfo(np.float32).eps)  # = torch nn.RMSNorm(eps=None) in fp32
MASK = 2
MAX_POS = 24
SEP, MOVE0, EOS, PAD = N_TYPES, N_TYPES + 1, N_TYPES + 5, N_TYPES + 6
AR_VOCAB = N_TYPES + 1 + 4 + 2
SHARD = lambda x: x  # set in main(): constrain per-example arrays to the data-parallel mesh axis


# ----------------------------------------------------------------------------- params
def _linear(key, out_f, in_f, bias=False):
    k1, k2 = jax.random.split(key)
    bound = 1.0 / math.sqrt(in_f)  # torch default (kaiming_uniform a=sqrt(5))
    p = {"weight": jax.random.uniform(k1, (out_f, in_f), F32, -bound, bound)}
    if bias:
        p["bias"] = jax.random.uniform(k2, (out_f,), F32, -bound, bound)
    return p


def _block(key, d):
    ks = jax.random.split(key, 4)
    inter = 8 * d // 3
    return {"n1": {"weight": jnp.ones(d)}, "n2": {"weight": jnp.ones(d)},
            "qkv": _linear(ks[0], 3 * d, d), "o": _linear(ks[1], d, d),
            "up": _linear(ks[2], 2 * inter, d), "down": _linear(ks[3], d, inter)}


def init_loop(key, d, n_prelude=1, n_core=2, n_coda=1):
    ks = iter(jax.random.split(key, 16))
    return {"emb_type": {"weight": jax.random.normal(next(ks), (N_TYPES, d))},
            "emb_canvas": {"weight": jax.random.normal(next(ks), (3, d))},
            "prelude": [_block(next(ks), d) for _ in range(n_prelude)],
            "adapter": _linear(next(ks), d, 2 * d),
            "core": [_block(next(ks), d) for _ in range(n_core)],
            "coda": [_block(next(ks), d) for _ in range(n_coda)],
            "norm": {"weight": jnp.ones(d)},
            "head": _linear(next(ks), 2, d, bias=True)}


def init_ar(key, d, n_layers):
    ks = iter(jax.random.split(key, n_layers + 3))
    return {"emb": {"weight": jax.random.normal(next(ks), (AR_VOCAB, d))},
            "blocks": [_block(next(ks), d) for _ in range(n_layers)],
            "norm": {"weight": jnp.ones(d)},
            "head": _linear(next(ks), AR_VOCAB, d, bias=True)}


def flatten_torch(p, prefix=""):
    """pytree -> {torch_state_dict_name: np.array}"""
    out = {}
    if isinstance(p, dict):
        for k, v in p.items():
            out.update(flatten_torch(v, f"{prefix}{k}."))
    elif isinstance(p, list):
        for i, v in enumerate(p):
            out.update(flatten_torch(v, f"{prefix}{i}."))
    else:
        out[prefix[:-1]] = np.asarray(p, dtype=np.float32)
    return out


# ----------------------------------------------------------------------------- model
def lin(x, p):
    y = jnp.einsum("...i,oi->...o", x.astype(BF16), p["weight"].astype(BF16), preferred_element_type=F32)
    return y + p["bias"] if "bias" in p else y


def rms(x, p):
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + EPS) * p["weight"]


def rope2d(x, rows, cols, base=100.0):
    hd = x.shape[-1]
    q = hd // 4
    freqs = base ** (-jnp.arange(q, dtype=F32) / q)
    out = []
    for part, pos in ((x[..., : hd // 2], rows), (x[..., hd // 2:], cols)):
        ang = pos.astype(F32)[:, None, :, None] * freqs
        cos, sin = jnp.cos(ang), jnp.sin(ang)
        a, b = part[..., :q], part[..., q:]
        out += [a * cos - b * sin, a * sin + b * cos]
    return jnp.concatenate(out, -1)


def local_mask(rows, cols, radius):
    dist = jnp.abs(rows[:, :, None] - rows[:, None, :]) + jnp.abs(cols[:, :, None] - cols[:, None, :])
    return (dist <= radius)[:, None]


def block(p, x, rows, cols, heads, causal=False, lm=None):
    B, L, D = x.shape
    hd = D // heads
    qkv = lin(rms(x, p["n1"]), p["qkv"]).reshape(B, L, 3, heads, hd).transpose(2, 0, 3, 1, 4)
    q, k, v = rope2d(qkv[0], rows, cols), rope2d(qkv[1], rows, cols), qkv[2]
    s = jnp.einsum("bhqd,bhkd->bhqk", q.astype(BF16), k.astype(BF16), preferred_element_type=F32) / math.sqrt(hd)
    if causal:
        s = jnp.where(jnp.tril(jnp.ones((L, L), bool)), s, -1e30)
    if lm is not None:
        s = jnp.where(lm, s, -1e30)
    a = jax.nn.softmax(s, -1)
    y = jnp.einsum("bhqk,bhkd->bhqd", a.astype(BF16), v.astype(BF16), preferred_element_type=F32)
    x = x + lin(y.transpose(0, 2, 1, 3).reshape(B, L, D), p["o"])
    g, u = jnp.split(lin(rms(x, p["n2"]), p["up"]), 2, -1)
    return x + lin(jax.nn.silu(g) * u, p["down"])


def core(p, s, e, rows, cols, heads, lm=None):
    x = lin(jnp.concatenate([s, e], -1), p["adapter"])
    for bp in p["core"]:
        x = block(bp, x, rows, cols, heads, lm=lm)
    return x


def encode(p, types, canvas, rows, cols, heads, lm=None):
    e = p["emb_type"]["weight"][types] + p["emb_canvas"]["weight"][canvas]
    for bp in p["prelude"]:
        e = block(bp, e, rows, cols, heads, lm=lm)
    return e


def loop_step(p, types, canvas, rows, cols, state, r, heads, grad_iters=4, radius=0):
    """Torch LoopDiff.step with traced r: r - grad_iters no-grad iterations (dynamic loop),
    then grad_iters iterations of which only the last min(r, grad_iters) are applied."""
    lm = local_mask(rows, cols, radius) if radius else None
    e = encode(p, types, canvas, rows, cols, heads, lm)
    p_ng, e_ng = jax.lax.stop_gradient(p), jax.lax.stop_gradient(e)
    s = jax.lax.fori_loop(0, jnp.maximum(r - grad_iters, 0),
                          lambda i, s: core(p_ng, s, e_ng, rows, cols, heads, lm), state)
    s = jax.lax.stop_gradient(s)
    n_active = jnp.minimum(r, grad_iters)
    step_fn = jax.checkpoint(lambda s: core(p, s, e, rows, cols, heads, lm))
    for i in range(grad_iters):
        s = jnp.where(i >= grad_iters - n_active, step_fn(s), s)
    h = s
    for bp in p["coda"]:
        h = block(bp, h, rows, cols, heads, lm=lm)
    return lin(rms(h, p["norm"]), p["head"])


def warm_state(p, types, canvas, rows, cols, state, r_prev, heads, radius=0):
    """No-grad pre-step on a noisier canvas (r_prev = 0 leaves the initial state)."""
    lm = local_mask(rows, cols, radius) if radius else None
    p = jax.lax.stop_gradient(p)
    e = encode(p, types, canvas, rows, cols, heads, lm)
    return jax.lax.stop_gradient(jax.lax.fori_loop(0, r_prev, lambda i, s: core(p, s, e, rows, cols, heads, lm), state))


def loop_loss(p, key, types, target, clamp, rows, cols, heads, d, radius=0, r_min=1, r_max=8, grad_iters=4):
    B, L = types.shape
    ks = jax.random.split(key, 8)
    pred = (types != WALL) & ~clamp
    t = jax.random.uniform(ks[0], (B, 1)) * 0.95 + 0.05
    masked = pred & (jax.random.uniform(ks[1], (B, L)) < t)
    flipped = pred & ~masked & (jax.random.uniform(ks[2], (B, L)) < 0.1)
    canvas = jnp.where(flipped, 1 - target, target)
    canvas = jnp.where(masked, MASK, canvas)
    state = SHARD(jax.random.normal(ks[3], (B, L, d)) * 0.02)
    r = jax.random.randint(ks[4], (), r_min, r_max + 1)
    r_prev = jnp.where(jax.random.uniform(ks[5]) < 0.5, jax.random.randint(ks[6], (), r_min, r_max + 1), 0)
    prev = jnp.where(pred & (jax.random.uniform(ks[7], (B, L)) < 0.3), MASK, canvas)
    state = warm_state(p, types, prev, rows, cols, state, r_prev, heads, radius)
    logits = loop_step(p, types, canvas, rows, cols, state, r, heads, grad_iters, radius)
    ce = optax.softmax_cross_entropy_with_integer_labels(logits, target)
    w = (masked | flipped).astype(F32) + 0.1 * (pred & ~masked & ~flipped).astype(F32)
    return (ce * w).sum() / w.sum()


def ar_loss(p, key, tokens, rows, cols, lmask, heads):
    x = p["emb"]["weight"][tokens]
    for bp in p["blocks"]:
        x = block(bp, x, rows, cols, heads, causal=True)
    logits = lin(rms(x, p["norm"]), p["head"])[:, :-1]
    ce = optax.softmax_cross_entropy_with_integer_labels(logits, tokens[:, 1:])
    m = lmask[:, :-1].astype(F32)
    return (ce * m).sum() / m.sum()


# ----------------------------------------------------------------------------- data
def ar_arrays(pool):
    """Vectorised version of common.ar_batch for a whole pool (no offsets)."""
    types = pool["types"]
    N, G, _ = types.shape
    L0 = G * G
    mv = pool["moves"].astype(np.int64)
    lens = (mv >= 0).sum(1)
    M = int(lens.max())
    mv = mv[:, :M]
    T = L0 + 2 + M
    flat = types.reshape(N, -1).astype(np.int64)
    s = (flat == START).argmax(1)
    sr, sc = s // G, s % G
    dr = np.where(mv >= 0, np.array([d[0] for d in DELTAS])[np.maximum(mv, 0)], 0)
    dc = np.where(mv >= 0, np.array([d[1] for d in DELTAS])[np.maximum(mv, 0)], 0)
    pr, pc = sr[:, None] + dr.cumsum(1), sc[:, None] + dc.cumsum(1)
    tok = np.full((N, T), PAD, np.int16)
    rows = np.zeros((N, T), np.int16)
    cols = np.zeros((N, T), np.int16)
    tok[:, :L0] = flat
    rows[:, :L0] = np.arange(G).repeat(G)
    cols[:, :L0] = np.tile(np.arange(G), G)
    tok[:, L0] = SEP
    rows[:, L0], cols[:, L0] = sr, sc
    tok[:, L0 + 1: L0 + 1 + M] = np.where(mv >= 0, MOVE0 + mv, PAD)
    valid = mv >= 0
    rows[:, L0 + 1: L0 + 1 + M] = np.where(valid, pr, 0)
    cols[:, L0 + 1: L0 + 1 + M] = np.where(valid, pc, 0)
    ar_ = np.arange(N)
    tok[ar_, L0 + 1 + lens] = EOS
    last = np.maximum(lens - 1, 0)
    rows[ar_, L0 + 1 + lens] = np.where(lens > 0, pr[ar_, last], sr)
    cols[ar_, L0 + 1 + lens] = np.where(lens > 0, pc[ar_, last], sc)
    pos = np.arange(T)[None]
    k = pool["k"].astype(np.int64)[:, None]
    lmask = (pos >= L0 + k) & (pos <= L0 + lens[:, None])
    return {"tokens": tok, "rows": rows, "cols": cols, "lmask": lmask}


def offsets(key, B, G):
    if MAX_POS <= G:
        return jnp.zeros((B, 1), jnp.int32), jnp.zeros((B, 1), jnp.int32)
    o = jax.random.randint(key, (B, 2), 0, MAX_POS - G + 1)
    return o[:, :1], o[:, 1:]


# ----------------------------------------------------------------------------- train
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["loop", "ar"], required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--k", type=int, default=50, help="train steps per compiled call (lax.scan)")
    ap.add_argument("--pools", default="pools/train.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--radius", type=int, default=0, help="local attention radius (0 = global)")
    ap.add_argument("--r-min", type=int, default=1)
    ap.add_argument("--r-max", type=int, default=8)
    ap.add_argument("--grad-iters", type=int, default=4)
    args = ap.parse_args()
    print("devices:", jax.devices(), flush=True)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    mesh = Mesh(np.array(jax.devices()), ("data",))
    data_sh, rep = NamedSharding(mesh, P("data")), NamedSharding(mesh, P())
    assert args.bs % len(jax.devices()) == 0, "batch must split evenly over devices"
    global SHARD
    SHARD = lambda x: jax.lax.with_sharding_constraint(x, data_sh)

    z = np.load(args.pools)
    sizes = sorted({int(k.split("_")[0]) for k in z.files})
    pools = {n: {k[len(f"{n}_"):]: z[k] for k in z.files if k.startswith(f"{n}_")} for n in sizes}

    key = jax.random.key(args.seed)
    key, kinit = jax.random.split(key)
    if args.model == "loop":
        params = init_loop(kinit, args.d)
        dev_data = {n: {k: jax.device_put(p[k].reshape(len(p["k"]), -1).astype(np.int32 if k != "clamp" else bool))
                        for k in ("types", "target", "clamp")} for n, p in pools.items()}
    else:
        params = init_ar(kinit, args.d, args.layers)
        dev_data = {n: {k: jax.device_put(v.astype(np.int32 if v.dtype != bool else bool))
                        for k, v in ar_arrays(p).items()} for n, p in pools.items()}
    params = jax.device_put(params, rep)
    dev_data = jax.device_put(dev_data, rep)
    n_params = sum(x.size for x in jax.tree.leaves(params))
    print(f"{args.model}: {n_params / 1e6:.2f}M params, sizes {sizes}", flush=True)

    warm = min(500, args.steps // 10)
    sched = optax.join_schedules([optax.linear_schedule(0.0, args.lr, warm),
                                  optax.cosine_decay_schedule(args.lr, max(1, args.steps - warm), alpha=0.1)], [warm])
    tx = optax.chain(optax.clip_by_global_norm(1.0),
                     optax.adamw(sched, b1=0.9, b2=0.95, weight_decay=0.1))
    opt_state = jax.device_put(tx.init(params), rep)

    def make_chunk(n):
        G = 2 * n + 1
        data = dev_data[n]
        N = data[next(iter(data))].shape[0]
        gr = jnp.arange(G).repeat(G)[None]
        gc = jnp.tile(jnp.arange(G), G)[None]

        def one_step(carry, key):
            params, opt_state = carry
            k1, k2, k3 = jax.random.split(key, 3)
            idx = jax.random.randint(k1, (args.bs,), 0, N)
            orow, ocol = SHARD(offsets(k2, args.bs, G)[0]), SHARD(offsets(k2, args.bs, G)[1])
            if args.model == "loop":
                b = {k: SHARD(v[idx]) for k, v in data.items()}
                fn = lambda p: loop_loss(p, k3, b["types"], b["target"], b["clamp"],
                                         gr + orow, gc + ocol, args.heads, args.d, args.radius,
                                         args.r_min, args.r_max, args.grad_iters)
            else:
                b = {k: SHARD(v[idx]) for k, v in data.items()}
                fn = lambda p: ar_loss(p, k3, b["tokens"], b["rows"] + orow, b["cols"] + ocol,
                                       b["lmask"], args.heads)
            loss, grads = jax.value_and_grad(fn)(params)
            updates, opt_state = tx.update(grads, opt_state, params)
            return (optax.apply_updates(params, updates), opt_state), loss

        @partial(jax.jit, donate_argnums=(0, 1))
        def chunk(params, opt_state, key):
            (params, opt_state), losses = jax.lax.scan(one_step, (params, opt_state), jax.random.split(key, args.k))
            return params, opt_state, losses.mean()

        return chunk

    chunks = {n: make_chunk(n) for n in sizes}
    rng = np.random.default_rng(args.seed)

    def save():
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        np.savez(args.out + ".npz", **flatten_torch(jax.device_get(params)))
        meta = {"model": args.model, "d": args.d, "layers": args.layers, "heads": args.heads,
                "trainer": "jax", "steps": step, "bs": args.bs, "devices": len(jax.devices()), "radius": args.radius,
                "r_min": args.r_min, "r_max": args.r_max}
        json.dump(meta, open(args.out + ".json", "w"))

    step, t0, losses, t_last = 0, time.time(), [], None
    while step < args.steps:
        n = sizes[int(rng.integers(len(sizes)))]
        key, sub = jax.random.split(key)
        params, opt_state, loss = chunks[n](params, opt_state, sub)
        step += args.k
        losses.append(loss)
        if step == args.k * len(sizes) * 2:  # both sizes compiled: start the throughput clock
            jax.block_until_ready(loss)
            t_last, s_last = time.time(), step
            print(f"compiled + warmup in {t_last - t0:.0f}s", flush=True)
        if step % 500 == 0:
            l = float(jnp.stack(losses[-10:]).mean())
            msg = f"step {step} loss {l:.4f} lr {float(sched(step)):.2e}"
            if t_last:
                el = time.time() - t_last
                sps = (step - s_last) * args.bs / el
                msg += f" | {(step - s_last) / el:.1f} it/s {sps:,.0f} samples/s eta {(args.steps - step) * args.bs / sps / 60:.1f}m"
            print(msg, flush=True)
        if args.save_every and step % args.save_every == 0:
            save()
    save()
    print(f"saved {args.out}.npz  total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
