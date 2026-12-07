"""Graph Canvas Reasoner: one looped, *local* model for many structured problems.

Every problem is a graph with typed edges. Each node holds an input token and an output
"canvas" slot (masked at the start). A shared recurrent core does message passing only
between neighbours, so information moves a bounded distance per iteration: the model has
to learn an iterative algorithm, and harder/bigger instances are solved by iterating
longer. Cost is O(nodes x degree) per iteration (no all-pairs attention).

Task families (one set of weights for all of them):
  maze  : open cells of a maze, edges up/down/left/right -> mark the unique shortest path
  add   : digits of a, b and the sum slots, edges a_i/b_i <-> s_i, s_i <-> s_{i+-1} -> sum digits
  deps  : random DAG of tasks, pred/succ edges -> mark every prerequisite of the target

  python canvas.py train --steps 20000 --bs 512 --out ckpt/canvas
  python canvas.py eval  --ckpt ckpt/canvas
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import deque
from functools import partial
from multiprocessing import Pool

import numpy as np

from data import gen_maze, unique_shortest_path

# ----------------------------------------------------------------------------- vocab
# node input tokens
N_FREE, N_START, N_GOAL = 1, 2, 3
N_ADIG, N_BDIG, N_SUM = 10, 20, 30          # + digit for a/b
N_DEP, N_TARGET = 40, 41
N_PAD = 50
NODE_VOCAB = 51
# edge types (0 = no edge / padding)
E_PAD, E_SELF, E_UP, E_DOWN, E_LEFT, E_RIGHT = 0, 1, 2, 3, 4, 5
E_A, E_B, E_TO_SUM, E_LOWER, E_HIGHER = 6, 7, 8, 9, 10
E_PRED, E_SUCC = 11, 12
EDGE_VOCAB = 13
K = 9                    # max neighbours per node (incl. self)
N_CLASSES = 10           # output digits; binary tasks use classes 0/1
C_MASK, C_NA = 10, 11    # canvas: 0..9 decided, 10 masked, 11 not an output node
CANVAS_VOCAB = 12


def _pack(node, nbrs, target):
    """node: [L] tokens; nbrs: list of [(j, etype)] per node; target: [L] (-1 = no output)."""
    L = len(node)
    nb = np.zeros((L, K), np.int32)
    nt = np.zeros((L, K), np.int8)
    for i, lst in enumerate(nbrs):
        lst = [(i, E_SELF)] + lst
        assert len(lst) <= K, len(lst)
        for k, (j, t) in enumerate(lst):
            nb[i, k], nt[i, k] = j, t
    return np.asarray(node, np.int8), nb, nt, np.asarray(target, np.int8)


def gen_maze_task(rng, n):
    while True:
        open_ = gen_maze(n, rng, 0.1)
        a, b = rng.choice(n * n, size=2, replace=False)
        src = (2 * (a // n) + 1, 2 * (a % n) + 1)
        dst = (2 * (b // n) + 1, 2 * (b % n) + 1)
        P = unique_shortest_path(open_, src, dst)
        if P is not None and len(P) >= 5:
            break
    cells = [tuple(c) for c in np.argwhere(open_)]
    idx = {c: i for i, c in enumerate(cells)}
    on_path = set(P)
    node, nbrs, target = [], [], []
    for (r, c) in cells:
        node.append(N_START if (r, c) == src else N_GOAL if (r, c) == dst else N_FREE)
        lst = []
        for (dr, dc), t in (((-1, 0), E_UP), ((1, 0), E_DOWN), ((0, -1), E_LEFT), ((0, 1), E_RIGHT)):
            if (r + dr, c + dc) in idx:
                lst.append((idx[(r + dr, c + dc)], t))
        nbrs.append(lst)
        target.append(1 if (r, c) in on_path else 0)
    return _pack(node, nbrs, target)


def gen_add_task(rng, n):
    a = rng.integers(0, 10, n)
    b = rng.integers(0, 10, n)
    s, carry = [], 0
    for i in range(n):  # index 0 = least significant
        v = a[i] + b[i] + carry
        s.append(v % 10)
        carry = v // 10
    s.append(carry)
    A = lambda i: i
    B = lambda i: n + i
    S = lambda i: 2 * n + i
    node = [N_ADIG + d for d in a] + [N_BDIG + d for d in b] + [N_SUM] * (n + 1)
    nbrs = [[(S(i), E_TO_SUM)] for i in range(n)] + [[(S(i), E_TO_SUM)] for i in range(n)]
    for i in range(n + 1):
        lst = []
        if i < n:
            lst += [(A(i), E_A), (B(i), E_B)]
        if i > 0:
            lst.append((S(i - 1), E_LOWER))
        if i < n:
            lst.append((S(i + 1), E_HIGHER))
        nbrs.append(lst)
    target = [-1] * (2 * n) + s
    return _pack(node, nbrs, target)


def gen_deps_task(rng, V, window=6, max_out=6):
    while True:
        parents = [[] for _ in range(V)]
        outdeg = np.zeros(V, int)
        for j in range(1, V):
            lo = max(0, j - window)
            cands = [i for i in range(lo, j) if outdeg[i] < max_out]
            if not cands:
                continue
            k = min(len(cands), int(rng.integers(1, 3)))
            for i in rng.choice(cands, size=k, replace=False):
                parents[j].append(int(i))
                outdeg[i] += 1
        t = int(rng.integers(V // 2, V))
        anc, q = {t}, deque([t])
        while q:
            u = q.popleft()
            for p in parents[u]:
                if p not in anc:
                    anc.add(p)
                    q.append(p)
        if len(anc) >= 3 and len(anc) < V:
            break
    perm = rng.permutation(V)  # hide the topological order
    children = [[] for _ in range(V)]
    for j in range(V):
        for p in parents[j]:
            children[p].append(j)
    node, nbrs, target = [0] * V, [None] * V, [0] * V
    for u in range(V):
        pu = int(perm[u])
        node[pu] = N_TARGET if u == t else N_DEP
        nbrs[pu] = [(int(perm[p]), E_PRED) for p in parents[u]] + [(int(perm[c]), E_SUCC) for c in children[u]]
        target[pu] = 1 if u in anc else 0
    return _pack(node, nbrs, target)


GENS = {"maze": gen_maze_task, "add": gen_add_task, "deps": gen_deps_task}
TRAIN_SIZES = {"maze": [4, 5], "add": list(range(2, 13)), "deps": list(range(8, 33))}
TEST_SIZES = {"maze": [5, 7, 10, 15, 20], "add": [12, 24, 48, 96], "deps": [32, 64, 128, 256, 512]}


def _gen_chunk(args):
    task, sizes, count, seed = args
    rng = np.random.default_rng(seed)
    return [GENS[task](rng, int(rng.choice(sizes))) for _ in range(count)]


def make_set(task, sizes, count, seed, procs=12, pad_to=None):
    chunk = (count + procs - 1) // procs
    jobs = [(task, sizes, min(chunk, count - i * chunk), seed * 7919 + i) for i in range(procs) if count > i * chunk]
    with Pool(len(jobs)) as p:
        items = [x for part in p.map(_gen_chunk, jobs) for x in part]
    L = pad_to or max(len(x[0]) for x in items)
    N = len(items)
    node = np.full((N, L), N_PAD, np.int8)
    nb = np.tile(np.arange(L, dtype=np.int32)[None, :, None], (N, 1, K)) * 0
    nb[:, :, 0] = np.arange(L)
    nt = np.zeros((N, L, K), np.int8)
    nt[:, :, 0] = E_SELF
    tg = np.full((N, L), -1, np.int8)
    for i, (a, b, c, d) in enumerate(items):
        n = len(a)
        node[i, :n], nb[i, :n], nt[i, :n], tg[i, :n] = a, b, c, d
    return {"node": node, "nbr": nb, "etype": nt, "target": tg}


# ----------------------------------------------------------------------------- model (JAX)
def _jax():
    import jax
    import jax.numpy as jnp
    return jax, jnp


def init_params(key, d, heads, n_prelude=1, n_core=2, n_coda=1):
    jax, jnp = _jax()
    hd = d // heads
    inter = 8 * d // 3
    keys = iter(jax.random.split(key, 64))

    def lin(o, i, bias=False):
        b = 1 / math.sqrt(i)
        p = {"w": jax.random.uniform(next(keys), (i, o), minval=-b, maxval=b)}
        if bias:
            p["b"] = jnp.zeros(o)
        return p

    def block():
        return {"n1": jnp.ones(d), "n2": jnp.ones(d), "q": lin(d, d), "k": lin(d, d), "v": lin(d, d), "o": lin(d, d),
                "ek": jax.random.normal(next(keys), (EDGE_VOCAB, heads, hd)) * 0.02,
                "ev": jax.random.normal(next(keys), (EDGE_VOCAB, heads, hd)) * 0.02,
                "up": lin(2 * inter, d), "down": lin(d, inter)}

    return {"emb_node": jax.random.normal(next(keys), (NODE_VOCAB, d)) * 0.5,
            "emb_canvas": jax.random.normal(next(keys), (CANVAS_VOCAB, d)) * 0.5,
            "prelude": [block() for _ in range(n_prelude)], "adapter": lin(d, 2 * d),
            "core": [block() for _ in range(n_core)], "coda": [block() for _ in range(n_coda)],
            "norm": jnp.ones(d), "head": lin(N_CLASSES, d, bias=True)}


def model_fns(heads):
    jax, jnp = _jax()
    BF = jnp.bfloat16

    def lin(x, p):
        y = jnp.dot(x.astype(BF), p["w"].astype(BF), preferred_element_type=jnp.float32)
        return y + p["b"] if "b" in p else y

    def rms(x, w):
        return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6) * w

    def gather(x, nbr):  # x [B,L,...], nbr [B,L,K] -> [B,L,K,...]
        return jax.vmap(lambda xb, nb: xb[nb])(x, nbr)

    def block(p, x, nbr, et):
        B, L, D = x.shape
        hd = D // heads
        h = rms(x, p["n1"])
        q = lin(h, p["q"]).reshape(B, L, heads, hd)
        k = gather(lin(h, p["k"]).reshape(B, L, heads, hd), nbr) + p["ek"][et]   # [B,L,K,H,hd]
        v = gather(lin(h, p["v"]).reshape(B, L, heads, hd), nbr) + p["ev"][et]
        s = jnp.einsum("blhd,blkhd->blkh", q, k) / math.sqrt(hd)
        s = jnp.where((et != E_PAD)[..., None], s, -1e30)
        a = jax.nn.softmax(s, axis=2)
        y = jnp.einsum("blkh,blkhd->blhd", a, v).reshape(B, L, D)
        x = x + lin(y, p["o"])
        g, u = jnp.split(lin(rms(x, p["n2"]), p["up"]), 2, -1)
        return x + lin(jax.nn.silu(g) * u, p["down"])

    def encode(p, node, canvas, nbr, et):
        e = p["emb_node"][node] + p["emb_canvas"][canvas]
        for bp in p["prelude"]:
            e = block(bp, e, nbr, et)
        return e

    def core(p, s, e, nbr, et):
        x = lin(jnp.concatenate([s, e], -1), p["adapter"])
        for bp in p["core"]:
            x = block(bp, x, nbr, et)
        return x

    def readout(p, s, nbr, et):
        h = s
        for bp in p["coda"]:
            h = block(bp, h, nbr, et)
        return lin(rms(h, p["norm"]), p["head"])

    return block, encode, core, readout


# ----------------------------------------------------------------------------- train
def train(args):
    jax, jnp = _jax()
    import optax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    devs = jax.devices()
    print("devices:", devs, flush=True)
    mesh = Mesh(np.array(devs), ("data",))
    dsh, rep = NamedSharding(mesh, P("data")), NamedSharding(mesh, P())
    SH = lambda x: jax.lax.with_sharding_constraint(x, dsh)
    tasks = args.tasks.split(",")
    pads = {"maze": 64, "add": 40, "deps": 32}
    data = {}
    for i, t in enumerate(tasks):
        t0 = time.time()
        cache = f"pools/canvas_{t}_{args.pool}.npz"
        if os.path.exists(cache):
            z = np.load(cache)
            ds = {k: z[k] for k in z.files}
        else:
            ds = make_set(t, TRAIN_SIZES[t], args.pool, seed=100 + i, pad_to=pads[t])
            os.makedirs("pools", exist_ok=True)
            np.savez(cache, **ds)
        data[t] = jax.device_put({k: v.astype(np.int32) for k, v in ds.items()}, rep)
        print(f"{t}: {ds['node'].shape} in {time.time() - t0:.0f}s", flush=True)

    block, encode, core, readout = model_fns(args.heads)
    params = jax.device_put(init_params(jax.random.key(args.seed), args.d, args.heads), rep)
    print(f"params: {sum(x.size for x in jax.tree.leaves(params)) / 1e6:.2f}M", flush=True)
    warm = min(500, args.steps // 10)
    sched = optax.join_schedules([optax.linear_schedule(0.0, args.lr, warm),
                                  optax.cosine_decay_schedule(args.lr, max(1, args.steps - warm), alpha=0.1)], [warm])
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, b1=0.9, b2=0.95, weight_decay=0.05))
    opt = jax.device_put(tx.init(params), rep)
    G = args.grad_iters

    def loss_fn(p, key, node, nbr, et, tg):
        B, L = node.shape
        ks = jax.random.split(key, 6)
        out = tg >= 0
        t = jax.random.uniform(ks[0], (B, 1)) * 0.95 + 0.05
        masked = out & (jax.random.uniform(ks[1], (B, L)) < t)
        flipped = out & ~masked & (jax.random.uniform(ks[2], (B, L)) < 0.1)
        rnd = jax.random.randint(ks[3], (B, L), 0, N_CLASSES)
        canvas = jnp.where(out, jnp.where(masked, C_MASK, jnp.where(flipped, rnd, tg)), C_NA)
        r = jax.random.randint(ks[4], (), args.r_min, args.r_max + 1)
        e = encode(p, node, canvas, nbr, et)
        s = SH(jax.random.normal(ks[5], (B, L, args.d)) * 0.02)
        pn, en = jax.lax.stop_gradient(p), jax.lax.stop_gradient(e)
        s = jax.lax.stop_gradient(jax.lax.fori_loop(0, jnp.maximum(r - G, 0), lambda i, s: core(pn, s, en, nbr, et), s))
        stepf = jax.checkpoint(lambda s: core(p, s, e, nbr, et))
        for i in range(G):
            s = jnp.where(i >= G - jnp.minimum(r, G), stepf(s), s)
        logits = readout(p, s, nbr, et)
        ce = optax.softmax_cross_entropy_with_integer_labels(logits, jnp.maximum(tg, 0))
        w = (masked | flipped).astype(jnp.float32) + 0.1 * (out & ~masked & ~flipped).astype(jnp.float32)
        return (ce * w).sum() / jnp.maximum(w.sum(), 1.0)

    def make_chunk(t):
        d = data[t]
        N = d["node"].shape[0]

        def one(carry, key):
            p, o = carry
            k1, k2 = jax.random.split(key)
            idx = jax.random.randint(k1, (args.bs,), 0, N)
            b = {k: SH(v[idx]) for k, v in d.items()}
            l, g = jax.value_and_grad(loss_fn)(p, k2, b["node"], b["nbr"], b["etype"], b["target"])
            u, o = tx.update(g, o, p)
            return (optax.apply_updates(p, u), o), l

        @partial(jax.jit, donate_argnums=(0, 1))
        def chunk(p, o, key):
            (p, o), ls = jax.lax.scan(one, (p, o), jax.random.split(key, args.k))
            return p, o, ls.mean()
        return chunk

    chunks = {t: make_chunk(t) for t in tasks}
    key = jax.random.key(args.seed + 1)
    rng = np.random.default_rng(args.seed)
    hist = {t: [] for t in tasks}
    step, t0, tc = 0, time.time(), None

    def save():
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        flat = {"/".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in path): np.asarray(v, np.float32)
                for path, v in jax.tree_util.tree_leaves_with_path(jax.device_get(params))}
        np.savez(args.out + ".npz", **flat)
        json.dump({"d": args.d, "heads": args.heads, "steps": step, "tasks": tasks,
                   "r_min": args.r_min, "r_max": args.r_max}, open(args.out + ".json", "w"))

    while step < args.steps:
        t = tasks[int(rng.integers(len(tasks)))]
        key, sub = jax.random.split(key)
        params, opt, l = chunks[t](params, opt, sub)
        hist[t].append(l)
        step += args.k
        if tc is None and all(hist.values()):
            jax.block_until_ready(l)
            tc, sc = time.time(), step
            print(f"compiled all tasks in {tc - t0:.0f}s", flush=True)
        if step % 500 == 0:
            msg = " ".join(f"{t}={float(jnp.stack(h[-5:]).mean()):.4f}" for t, h in hist.items() if h)
            if tc:
                el = time.time() - tc
                msg += f" | {(step - sc) * args.bs / max(el, 1e-9):,.0f} samples/s eta {(args.steps - step) * el / max(step - sc, 1) / 60:.1f}m"
            print(f"step {step} {msg}", flush=True)
        if args.save_every and step % args.save_every == 0:
            save()
    save()
    print("saved", args.out, flush=True)


# ----------------------------------------------------------------------------- eval
def load_params(path):
    _, jnp = _jax()
    meta = json.load(open(path + ".json"))
    z = np.load(path + ".npz")
    tree = {}
    for k in z.files:
        parts = k.split("/")
        cur = tree
        for pa in parts[:-1]:
            cur = cur.setdefault(pa, {})
        cur[parts[-1]] = jnp.asarray(z[k])

    def fix(x):  # dicts keyed "0","1",... back to lists
        if isinstance(x, dict):
            if x and all(k.isdigit() for k in x):
                return [fix(x[str(i)]) for i in range(len(x))]
            return {k: fix(v) for k, v in x.items()}
        return x
    return fix(tree), meta


def evaluate(args):
    jax, jnp = _jax()
    params, meta = load_params(args.ckpt)
    _, encode, core, readout = model_fns(meta["heads"])
    checkpoints = [int(x) for x in args.iters.split(",")]
    res = {}

    @partial(jax.jit, static_argnums=(5,))
    def advance(p, s, e, nbr, et, n):
        return jax.lax.fori_loop(0, n, lambda i, s: core(p, s, e, nbr, et), s)

    enc = jax.jit(encode)
    rd = jax.jit(readout)
    tasks = args.tasks.split(",") if args.tasks else meta["tasks"]
    for t in tasks:
        for size in TEST_SIZES[t]:
            ds = make_set(t, [size], args.count, seed=9000 + size)
            out = ds["target"] >= 0
            node, nbr, et = (jnp.asarray(ds[k].astype(np.int32)) for k in ("node", "nbr", "etype"))
            accs, halts, prev, stable = {}, None, None, None
            B, L = node.shape
            canvas = jnp.where(jnp.asarray(out), C_MASK, C_NA)
            e = enc(params, node, canvas, nbr, et)
            s = jnp.asarray(np.random.default_rng(0).standard_normal((B, L, meta["d"])).astype(np.float32) * 0.02)
            done_at = np.full(B, -1)
            pred_halt = np.zeros((B, L), np.int64)
            it = 0
            t0 = time.time()
            step = 4
            last_pred, same = None, np.zeros(B, int)
            while it < checkpoints[-1]:
                s = advance(params, s, e, nbr, et, step)
                it += step
                pred = np.asarray(rd(params, s, nbr, et).argmax(-1))
                if last_pred is not None:  # adaptive halting: canvas unchanged for 3 readouts
                    unchanged = (pred == last_pred).all(1)
                    same = np.where(unchanged, same + 1, 0)
                    newly = (same >= 3) & (done_at < 0)
                    done_at[newly] = it
                    pred_halt[newly] = pred[newly]
                last_pred = pred
                if it in checkpoints:
                    ok = ((pred == ds["target"]) | ~out).all(1)
                    accs[it] = float(ok.mean())
            pred_halt[done_at < 0] = last_pred[done_at < 0]
            done_at[done_at < 0] = it
            ok_h = ((pred_halt == ds["target"]) | ~out).all(1)
            key = f"{t}|{size}"
            res[key] = {"acc": accs, "halt_acc": float(ok_h.mean()), "halt_iters": float(done_at.mean()), "nodes": L}
            print(f"{key:10s} nodes={L:5d} " + " ".join(f"r{k}={v:.2f}" for k, v in accs.items())
                  + f" | adaptive: acc={ok_h.mean():.2f} @ {done_at.mean():.0f} iters ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(args.ckpt + "_eval.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--tasks", default="maze,add,deps")
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--r-min", type=int, default=8)
    ap.add_argument("--r-max", type=int, default=40)
    ap.add_argument("--grad-iters", type=int, default=4)
    ap.add_argument("--pool", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--out", default="ckpt/canvas")
    ap.add_argument("--ckpt", default="ckpt/canvas")
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--iters", default="8,16,32,64,128,256,512")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)
