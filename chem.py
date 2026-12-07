"""MVP-B: looped local reasoner + verifier vs same-size AR on chemical equation balancing.

Graph: species nodes (reactant / product) and element nodes; edge species<->element carries the
atom count (and, element->species, the side). Output: one coefficient per species (classes 1..12).
Targets are the minimal positive integer solution; only reactions whose solution space is 1-D
are generated, so "balanced" <=> "correct" after dividing by the gcd, and 0 is never a class.

Verifier feedback is structured: every element node gets a token computed from the current
canvas -- unknown (an adjacent coefficient is masked) / balanced / excess-small / excess-large /
deficit-small / deficit-large -- so the next round can fix things locally.

  python chem.py train-canvas --out ckpt/chem_canvas
  python chem.py train-ar --mode parsed --out ckpt/chem_ar_parsed   (or --mode raw)
  python chem.py eval --canvas ckpt/chem_canvas --ar ckpt/chem_ar_parsed ckpt/chem_ar_raw
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from fractions import Fraction
from functools import partial, reduce
from multiprocessing import Pool

import numpy as np

import canvas as C

# ----------------------------------------------------------------------------- vocab (extends canvas)
CMAX = 12
N_REACT, N_PROD, N_ELEM = 60, 61, 62            # N_ELEM is replaced by a feedback token below
F_UNK, F_BAL, F_POS_S, F_POS_L, F_NEG_S, F_NEG_L = 63, 64, 65, 66, 67, 68
NMAX = 6                                        # max atoms of one element in one species
E_S2E = 13                                      # species->element, count 1..6  -> 13..18
E_E2S_R, E_E2S_P = 19, 25                       # element->species (reactant 19..24, product 25..30)


def configure():
    """Widen canvas.py's vocab for this task (globals are read at call time)."""
    C.N_CLASSES = CMAX + 1          # classes 0..12, 0 never a target and masked at decode
    C.C_MASK, C.C_NA = CMAX + 1, CMAX + 2
    C.CANVAS_VOCAB = CMAX + 3
    C.NODE_VOCAB = 69
    C.EDGE_VOCAB = 31


ELEMS = ["H", "C", "N", "O", "S", "P", "Na", "K", "Cl", "Fe", "Cu", "Ca", "Mg", "Al", "Zn", "Br"]


# ----------------------------------------------------------------------------- generation
def nullspace_int(A):
    """Integer basis of the right null space of integer matrix A (list of rows), via exact RREF."""
    M = [[Fraction(x) for x in row] for row in A]
    rows, cols = len(M), len(M[0])
    piv, r = [], 0
    for c in range(cols):
        p = next((i for i in range(r, rows) if M[i][c] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        M[r] = [x / M[r][c] for x in M[r]]
        for i in range(rows):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        piv.append(c)
        r += 1
        if r == rows:
            break
    free = [c for c in range(cols) if c not in piv]
    basis = []
    for f in free:
        v = [Fraction(0)] * cols
        v[f] = Fraction(1)
        for i, pc in enumerate(piv):
            v[pc] = -M[i][f]
        den = reduce(lambda a, b: a * b // math.gcd(a, b), [x.denominator for x in v], 1)
        iv = [int(x * den) for x in v]
        g = reduce(math.gcd, [abs(x) for x in iv if x], 0) or 1
        basis.append([x // g for x in iv])
    return basis


def signed_matrix(species, n_react, n_el):
    A = [[0] * len(species) for _ in range(n_el)]
    for s, comp in enumerate(species):
        sign = 1 if s < n_react else -1
        for e, cnt in comp.items():
            A[e][s] = sign * cnt
    return A


def _distinct_ok(species, n_el):
    if any(not sp or len(sp) > 4 for sp in species):
        return False
    if len({tuple(sorted(x.items())) for x in species}) < len(species):
        return False
    deg = [sum(e in sp for sp in species) for e in range(n_el)]
    return min(deg) >= 2 and max(deg) <= C.K - 1


def construct(rng, m, n_el, n_react, tries=30):
    """Constructive balanced reaction: draw coefficients first, then for every element choose the
    species containing it and solve the last atom count so that element balances exactly."""
    c = [int(x) for x in rng.choice([1, 1, 2, 2, 3, 4, 5, 6], size=m)]
    species = [dict() for _ in range(m)]
    R, P = list(range(n_react)), list(range(n_react, m))
    for e in range(n_el):
        for _ in range(tries):
            kr = int(rng.integers(1, min(3, len(R)) + 1))
            kp = int(rng.integers(1, min(3, len(P)) + 1))
            sr = [int(x) for x in rng.choice(R, kr, replace=False)]
            sp = [int(x) for x in rng.choice(P, kp, replace=False)]
            last = sp[-1] if rng.random() < 0.5 else sr[-1]
            cnt = {s_: int(rng.integers(1, 4)) for s_ in sr + sp if s_ != last}
            lhs = sum(c[s_] * cnt[s_] for s_ in sr if s_ != last)
            rhs = sum(c[s_] * cnt[s_] for s_ in sp if s_ != last)
            need = (lhs - rhs) if last in sp else (rhs - lhs)
            if need > 0 and need % c[last] == 0 and 1 <= need // c[last] <= NMAX:
                cnt[last] = need // c[last]
                for s_, n_ in cnt.items():
                    species[s_][e] = n_
                break
        else:
            return None
    return species


def gen_reaction(rng, m, n_el, kind="unique", max_tries=400):
    """kind: 'unique' (1-D positive solution), 'under' (>=2-D solution space), 'contra' (no solution).
    Returns (species list of {elem: count}, n_react, coeffs or None, bad_element or None)."""
    for _ in range(max_tries):
        n_react = int(rng.integers(1, m))
        species = construct(rng, m, n_el, n_react)
        if species is None or not _distinct_ok(species, n_el):
            continue
        ns = nullspace_int(signed_matrix(species, n_react, n_el))
        if kind == "under":
            if len(ns) >= 2:
                return species, n_react, None, None
            continue
        if len(ns) != 1:
            continue
        v = ns[0]
        if all(x < 0 for x in v):
            v = [-x for x in v]
        if not all(x > 0 for x in v) or max(v) > CMAX:
            continue
        if kind == "unique":
            return species, n_react, v, None
        # contradiction: add a new element to one product species only -> no positive solution
        bad = n_el
        s_ = int(rng.integers(n_react, m))
        species = [dict(x) for x in species]
        species[s_][bad] = int(rng.integers(1, 3))
        return species, n_react, None, bad
    return None


def to_graph(species, n_react, n_el, coeffs):
    m = len(species)
    node = [N_REACT if s < n_react else N_PROD for s in range(m)] + [N_ELEM] * n_el
    nbrs = []
    for s, comp in enumerate(species):
        nbrs.append([(m + e, E_S2E + cnt - 1) for e, cnt in comp.items()])
    for e in range(n_el):
        lst = []
        for s, comp in enumerate(species):
            if e in comp:
                base = E_E2S_R if s < n_react else E_E2S_P
                lst.append((s, base + comp[e] - 1))
        nbrs.append(lst)
    target = (list(coeffs) if coeffs is not None else [-1] * m) + [-1] * n_el
    return C._pack(node, nbrs, target)


def formula(comp, names):
    return "".join(names[e] + (str(c) if c > 1 else "") for e, c in sorted(comp.items()))


def _chunk(args):
    m_range, el_range, count, seed, kind = args
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        m = int(rng.integers(m_range[0], m_range[1] + 1))
        # a 1-D solution space needs rank m-1 <= #elements; 'under' needs fewer elements
        n_el = max(2, m - 2) if kind == "under" else int(rng.integers(max(2, m - 1), m + 1))
        r = gen_reaction(rng, m, n_el, kind)
        if r is None:
            continue
        species, n_react, v, bad = r
        n_el_total = n_el + (1 if bad is not None else 0)
        names = list(rng.permutation(ELEMS)[:n_el_total])
        out.append({"species": species, "n_react": n_react, "coeffs": v, "bad": bad, "n_el": n_el_total, "names": names})
    return out


def make_reactions(m_range, el_range, count, seed, kind="unique", procs=12):
    chunk = (count + procs - 1) // procs
    jobs = [(m_range, el_range, min(chunk, count - i * chunk), seed * 104729 + i, kind)
            for i in range(procs) if count > i * chunk]
    with Pool(len(jobs)) as p:
        return [x for part in p.map(_chunk, jobs) for x in part]


def pack_graphs(rx, pad_to=None):
    items = [to_graph(r["species"], r["n_react"], r["n_el"], r["coeffs"]) for r in rx]
    L = pad_to or max(len(x[0]) for x in items)
    N = len(items)
    node = np.full((N, L), C.N_PAD, np.int32)
    nb = np.zeros((N, L, C.K), np.int32)
    nb[:, :, 0] = np.arange(L)
    nt = np.zeros((N, L, C.K), np.int32)
    nt[:, :, 0] = C.E_SELF
    tg = np.full((N, L), -1, np.int32)
    for i, (a, b, c, d) in enumerate(items):
        n = len(a)
        node[i, :n], nb[i, :n], nt[i, :n], tg[i, :n] = a, b, c, d
    return {"node": node, "nbr": nb, "etype": nt, "target": tg}


# ----------------------------------------------------------------------------- verifier feedback (JAX)
def feedback_tokens(node, nbr, et, canvas):
    """Element nodes get a token from the signed imbalance sum_s side_s * count * coeff_s."""
    import jax.numpy as jnp
    is_e2s = (et >= E_E2S_R) & (et < E_E2S_P + 4)
    cnt = jnp.where(et >= E_E2S_P, et - E_E2S_P + 1, et - E_E2S_R + 1)
    side = jnp.where(et >= E_E2S_P, -1, 1)
    cv = jnp.take_along_axis(canvas, nbr.reshape(nbr.shape[0], -1), axis=1).reshape(nbr.shape)
    known = (cv >= 1) & (cv <= CMAX)
    imb = jnp.sum(jnp.where(is_e2s & known, side * cnt * cv, 0), -1)
    unk = jnp.any(is_e2s & ~known, -1)
    tok = jnp.where(imb == 0, F_BAL,
          jnp.where(imb > 0, jnp.where(imb <= 2, F_POS_S, F_POS_L), jnp.where(imb >= -2, F_NEG_S, F_NEG_L)))
    tok = jnp.where(unk, F_UNK, tok)
    return jnp.where(node == N_ELEM, tok, node)


def balanced_np(rx, coeffs):
    A = np.array(signed_matrix(rx["species"], rx["n_react"], rx["n_el"]))
    return bool((A @ np.asarray(coeffs) == 0).all()) and all(c > 0 for c in coeffs)


# ----------------------------------------------------------------------------- canvas training
TRAIN_M, TRAIN_EL = (3, 6), (2, 4)
TEST = [((3, 6), None, "train-size"), ((7, 8), None, "m7-8"), ((9, 10), None, "m9-10"), ((11, 12), None, "m11-12")]


def train_canvas(args):
    configure()
    import jax
    import jax.numpy as jnp
    import optax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    mesh = Mesh(np.array(jax.devices()), ("data",))
    dsh, rep = NamedSharding(mesh, P("data")), NamedSharding(mesh, P())
    SH = lambda x: jax.lax.with_sharding_constraint(x, dsh)
    t0 = time.time()
    rx = make_reactions(TRAIN_M, TRAIN_EL, args.pool, seed=1)
    ds = pack_graphs(rx, pad_to=12)
    print(f"pool {ds['node'].shape} in {time.time() - t0:.0f}s, devices {jax.devices()}", flush=True)
    data = jax.device_put(ds, rep)
    _, encode, core, readout = C.model_fns(args.heads)
    params = jax.device_put(C.init_params(jax.random.key(args.seed), args.d, args.heads), rep)
    sched = optax.join_schedules([optax.linear_schedule(0.0, args.lr, 500),
                                  optax.cosine_decay_schedule(args.lr, max(1, args.steps - 500), alpha=0.1)], [500])
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, b1=0.9, b2=0.95, weight_decay=0.05))
    opt = jax.device_put(tx.init(params), rep)
    G = args.grad_iters
    N = ds["node"].shape[0]

    def loss_fn(p, key, node0, nbr, et, tg):
        B, L = node0.shape
        ks = jax.random.split(key, 6)
        out = tg >= 0
        t = jax.random.uniform(ks[0], (B, 1)) * 0.95 + 0.05
        masked = out & (jax.random.uniform(ks[1], (B, L)) < t)
        flipped = out & ~masked & (jax.random.uniform(ks[2], (B, L)) < 0.15)
        rnd = jax.random.randint(ks[3], (B, L), 1, CMAX + 1)
        canvas = jnp.where(out, jnp.where(masked, C.C_MASK, jnp.where(flipped, rnd, tg)), C.C_NA)
        node = feedback_tokens(node0, nbr, et, canvas)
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

    def one(carry, key):
        p, o = carry
        k1, k2 = jax.random.split(key)
        idx = jax.random.randint(k1, (args.bs,), 0, N)
        b = {k: SH(v[idx]) for k, v in data.items()}
        l, g = jax.value_and_grad(loss_fn)(p, k2, b["node"], b["nbr"], b["etype"], b["target"])
        u, o = tx.update(g, o, p)
        return (optax.apply_updates(p, u), o), l

    @partial(jax.jit, donate_argnums=(0, 1))
    def chunk(p, o, key):
        (p, o), ls = jax.lax.scan(one, (p, o), jax.random.split(key, args.k))
        return p, o, ls.mean()

    key = jax.random.key(args.seed + 1)
    step, tc = 0, None
    while step < args.steps:
        key, sub = jax.random.split(key)
        params, opt, l = chunk(params, opt, sub)
        step += args.k
        if tc is None:
            jax.block_until_ready(l)
            tc, sc = time.time(), step
            print(f"compiled in {tc - t0:.0f}s", flush=True)
        if step % 500 == 0:
            el = time.time() - tc
            print(f"step {step} loss {float(l):.4f} | {(step - sc) * args.bs / max(el, 1e-9):,.0f} samples/s "
                  f"eta {(args.steps - step) * el / max(step - sc, 1) / 60:.1f}m", flush=True)
    save_tree(params, args.out, {"d": args.d, "heads": args.heads, "steps": step, "kind": "canvas"})
    print("saved", args.out, flush=True)


def save_tree(params, out, meta):
    import jax
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    flat = {"/".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in path): np.asarray(v, np.float32)
            for path, v in jax.tree_util.tree_leaves_with_path(jax.device_get(params))}
    np.savez(out + ".npz", **flat)
    json.dump(meta, open(out + ".json", "w"))


# ----------------------------------------------------------------------------- AR baseline
# tokens: 0 PAD, 1 BOS, 2 SEP(species), 3 ARROW, 4 EOS, 5 REACT, 6 PROD, 7..20 E0..E13, 21..26 CNT1..6,
#         27..38 COEF1..12, 39.. raw characters
T_PAD, T_BOS, T_SEP, T_ARROW, T_EOS, T_R, T_P, T_E0, T_CNT1, T_COEF1, T_CHAR0 = 0, 1, 2, 3, 4, 5, 6, 7, 21, 27, 39
CHARS = sorted(set("".join(ELEMS) + "0123456789+-> "))
AR_VOCAB = T_CHAR0 + len(CHARS)


def ar_tokens(r, mode):
    """Problem tokens (no answer). 'parsed': side + (element id, count) pairs per species (element
    ids renamed by first appearance, same information the canvas graph gets); 'raw': characters."""
    m, nr = len(r["species"]), r["n_react"]
    if mode == "parsed":
        ids, seen = [T_BOS], {}
        for s, comp in enumerate(r["species"]):
            ids.append(T_R if s < nr else T_P)
            for e, c in sorted(comp.items()):
                ids += [T_E0 + seen.setdefault(e, len(seen)), T_CNT1 + c - 1]
            ids.append(T_SEP)
        return ids + [T_ARROW]
    txt = " + ".join(formula(s, r["names"]) for s in r["species"][:nr]) + " -> " + \
          " + ".join(formula(s, r["names"]) for s in r["species"][nr:])
    return [T_BOS] + [T_CHAR0 + CHARS.index(ch) for ch in txt] + [T_ARROW]


def ar_arrays(rx, mode, T=None):
    seqs = []
    for r in rx:
        q = ar_tokens(r, mode)
        a = [T_COEF1 + c - 1 for c in r["coeffs"]] + [T_EOS] if r["coeffs"] is not None else []
        seqs.append((q, a))
    T = T or max(len(q) + len(a) for q, a in seqs)
    N = len(seqs)
    tok = np.zeros((N, T), np.int32)
    lmask = np.zeros((N, T), bool)
    qlen = np.zeros(N, np.int32)
    for i, (q, a) in enumerate(seqs):
        s = (q + a)[:T]
        tok[i, :len(s)] = s
        lmask[i, len(q) - 1: len(q) - 1 + len(a)] = True  # positions predicting the answer tokens
        qlen[i] = len(q)
    return {"tokens": tok, "lmask": lmask, "qlen": qlen}


def train_ar(args):
    import jax
    import jax.numpy as jnp
    import optax
    import jax_train as J
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    J.AR_VOCAB = AR_VOCAB
    mesh = Mesh(np.array(jax.devices()), ("data",))
    dsh, rep = NamedSharding(mesh, P("data")), NamedSharding(mesh, P())
    SH = lambda x: jax.lax.with_sharding_constraint(x, dsh)
    t0 = time.time()
    configure()
    rx = make_reactions(TRAIN_M, TRAIN_EL, args.pool, seed=1)  # same reactions as the canvas model
    ds = ar_arrays(rx, args.mode)
    T = ds["tokens"].shape[1]
    print(f"AR-{args.mode}: {ds['tokens'].shape} in {time.time() - t0:.0f}s", flush=True)
    data = jax.device_put({k: ds[k] for k in ("tokens", "lmask")}, rep)
    params = jax.device_put(J.init_ar(jax.random.key(args.seed), args.d, args.layers), rep)
    print(f"params {sum(x.size for x in jax.tree.leaves(params)) / 1e6:.2f}M", flush=True)
    sched = optax.join_schedules([optax.linear_schedule(0.0, args.lr, 500),
                                  optax.cosine_decay_schedule(args.lr, max(1, args.steps - 500), alpha=0.1)], [500])
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, b1=0.9, b2=0.95, weight_decay=0.05))
    opt = jax.device_put(tx.init(params), rep)
    N = ds["tokens"].shape[0]
    pos = jnp.arange(T)[None]

    def one(carry, key):
        p, o = carry
        idx = jax.random.randint(key, (args.bs,), 0, N)
        tok, lm = SH(data["tokens"][idx]), SH(data["lmask"][idx])
        rows = SH(jnp.broadcast_to(pos, tok.shape))
        l, g = jax.value_and_grad(J.ar_loss)(p, None, tok, rows, jnp.zeros_like(rows), lm, args.heads)
        u, o = tx.update(g, o, p)
        return (optax.apply_updates(p, u), o), l

    @partial(jax.jit, donate_argnums=(0, 1))
    def chunk(p, o, key):
        (p, o), ls = jax.lax.scan(one, (p, o), jax.random.split(key, args.k))
        return p, o, ls.mean()

    key = jax.random.key(args.seed + 1)
    step = 0
    while step < args.steps:
        key, sub = jax.random.split(key)
        params, opt, l = chunk(params, opt, sub)
        step += args.k
        if step % 500 == 0:
            print(f"step {step} loss {float(l):.4f} ({time.time() - t0:.0f}s)", flush=True)
    save_tree(params, args.out, {"d": args.d, "heads": args.heads, "layers": args.layers, "mode": args.mode,
                                 "kind": "ar", "T": int(T)})
    print("saved", args.out, flush=True)


# ----------------------------------------------------------------------------- evaluation
def evaluate(args):
    configure()
    import jax
    import jax.numpy as jnp
    res = {}
    params, meta = C.load_params(args.canvas)
    _, encode, core, readout = C.model_fns(meta["heads"])
    enc, rd = jax.jit(encode), jax.jit(readout)
    fb = jax.jit(feedback_tokens)

    @partial(jax.jit, static_argnums=(5,))
    def advance(p, s, e, nbr, et, n):
        return jax.lax.fori_loop(0, n, lambda i, s: core(p, s, e, nbr, et), s)

    def probs_of(s, nbr, et):
        lg = rd(params, s, nbr, et)
        lg = lg.at[..., 0].set(-1e9)  # coefficient 0 is never allowed
        return jax.nn.softmax(lg, -1)

    def run_canvas(ds, rx, mode, r_round=16, rounds=6, draft=None):
        """mode: none | remask (blind, element tokens stay UNK) | feedback | feedback_remask."""
        node0, nbr, et, tg = (jnp.asarray(ds[k]) for k in ("node", "nbr", "etype", "target"))
        out = np.isin(ds["node"], [N_REACT, N_PROD])       # every species is an output slot
        out_j = jnp.asarray(out)
        B, L = node0.shape
        canvas = jnp.where(out_j, C.C_MASK, C.C_NA)
        solved = np.zeros(B, bool)
        iters = np.zeros(B, int)
        final = np.zeros((B, L), int)
        hist = []
        n_rounds = 1 if mode == "none" else rounds
        for rd_i in range(n_rounds):
            node = fb(node0, nbr, et, canvas) if mode.startswith("feedback") or rd_i == 0 else \
                jnp.where(node0 == N_ELEM, F_UNK, node0)
            e = enc(params, node, canvas, nbr, et)
            s = jnp.asarray(np.random.default_rng(rd_i).standard_normal((B, L, meta["d"])).astype(np.float32) * 0.02)
            n_it = (r_round * 4 if mode == "none" else r_round) if draft is None or rd_i else draft
            s = advance(params, s, e, nbr, et, n_it)
            pr = np.asarray(probs_of(s, nbr, et))
            pred = pr.argmax(-1)
            conf = pr.max(-1)
            hist.append(pred)
            for b in range(B):
                if solved[b]:
                    continue
                iters[b] += n_it
                cs = pred[b][out[b]]
                final[b] = pred[b]
                if balanced_np(rx[b], cs):
                    solved[b] = True
            if mode == "none" or solved.all():
                break
            cv = np.where(out, pred, int(C.C_NA))
            if mode in ("remask", "feedback_remask"):
                if mode == "remask":   # blind: remask the 30% least confident outputs
                    thr = np.array([np.quantile(conf[b][out[b]], 0.3) if out[b].any() else 0 for b in range(B)])
                    rem = out & (conf <= thr[:, None])
                else:                  # local: remask species touching an imbalanced element
                    tok = np.asarray(fb(node0, nbr, et, jnp.asarray(cv)))
                    bad_el = np.isin(tok, [F_POS_S, F_POS_L, F_NEG_S, F_NEG_L])
                    nb = np.asarray(nbr)
                    rem = np.zeros_like(out)
                    for b in range(B):
                        for i in np.flatnonzero(bad_el[b]):
                            rem[b, nb[b, i, 1:]] = True
                    rem &= out
                cv = np.where(rem, int(C.C_MASK), cv)
            canvas = jnp.asarray(cv)
        return solved, iters, final, hist

    def canonical_ok(rx, final, out):
        ok = []
        for r, f, o in zip(rx, final, out):
            cs = f[o]
            if r["coeffs"] is None or not balanced_np(r, cs):
                ok.append(False)
                continue
            g = reduce(math.gcd, [int(c) for c in cs])
            ok.append([int(c) // g for c in cs] == list(r["coeffs"]))
        return np.array(ok)

    # ---- 1. accuracy & feedback variants vs size
    for (mr, er, tag) in TEST:
        rx = make_reactions(mr, er, args.count, seed=500 + mr[0])
        ds = pack_graphs(rx)
        out = ds["target"] >= 0
        row = {}
        for mode in ("none", "remask", "feedback", "feedback_remask"):
            solved, iters, final, _ = run_canvas(ds, rx, mode)
            row[mode] = {"acc": float(canonical_ok(rx, final, out).mean()), "mean_iters": float(iters.mean())}
        res[f"canvas|{tag}"] = row
        print(f"canvas {tag:10s} " + "  ".join(f"{k}={v['acc']:.3f}@{v['mean_iters']:.0f}it" for k, v in row.items()), flush=True)
        for path in args.ar:
            res[f"{os.path.basename(path)}|{tag}"] = eval_ar(path, rx, args)
            print(f"  {os.path.basename(path)} {res[f'{os.path.basename(path)}|{tag}']}", flush=True)

    # ---- 2. ambiguity / contradiction localisation (same checkpoint)
    from sklearn.metrics import roc_auc_score
    rx_u = make_reactions((4, 7), (2, 5), args.count // 2, seed=901, kind="unique")
    rx_c = make_reactions((4, 7), (2, 5), args.count // 2, seed=902, kind="contra")
    rx_a = make_reactions((4, 7), (2, 5), args.count // 2, seed=903, kind="under")
    amb = {}
    for name, rxs in (("contra", rx_c), ("under", rx_a)):
        allrx = rx_u + rxs
        ds = pack_graphs(allrx)
        out = np.isin(ds["node"], [N_REACT, N_PROD])
        _, _, _, hist = run_canvas(ds, allrx, "feedback", r_round=8, rounds=6)
        H = np.stack(hist)                                     # [rounds, B, L]
        flips = (H[1:] != H[:-1]).mean(0)                      # per-node flip rate across rounds
        inst_score = np.array([flips[b][out[b]].mean() for b in range(len(allrx))])
        label = np.array([0] * len(rx_u) + [1] * len(rxs))
        amb[name] = {"instance_auroc_fliprate": float(roc_auc_score(label, inst_score))}
        if name == "contra":  # species containing the injected element should flip most
            ys, sc = [], []
            for b, r in enumerate(allrx[len(rx_u):]):
                bb = len(rx_u) + b
                for si, comp in enumerate(r["species"]):
                    ys.append(int(r["bad"] in comp))
                    sc.append(flips[bb][si])
            amb[name]["species_localisation_auroc"] = float(roc_auc_score(ys, sc)) if len(set(ys)) > 1 else None
        print(f"ambiguity {name}: {amb[name]}", flush=True)
    res["ambiguity"] = amb

    # ---- 3. review loop: fast draft -> clamp correct coefficients -> inpaint the rest
    rx = make_reactions((7, 8), (3, 6), args.count, seed=777)
    ds = pack_graphs(rx)
    out = ds["target"] >= 0
    node0, nbr, et = (jnp.asarray(ds[k]) for k in ("node", "nbr", "etype"))
    B, L = node0.shape
    review = {}
    for draft in (4, 8):
        canvas = jnp.where(jnp.asarray(out), C.C_MASK, C.C_NA)
        e = enc(params, fb(node0, nbr, et, canvas), canvas, nbr, et)
        s = advance(params, jnp.zeros((B, L, meta["d"])), e, nbr, et, draft)
        pred = np.asarray(probs_of(s, nbr, et)).argmax(-1)
        draft_ok = canonical_ok(rx, pred, out)
        keep = out & (pred == ds["target"])                   # oracle review clamps correct cells
        row = {"draft_acc": float(draft_ok.mean()), "clamped_frac": float(keep.sum() / out.sum())}
        for extra in (8, 16, 32):
            cv = jnp.asarray(np.where(keep, ds["target"], np.where(out, int(C.C_MASK), int(C.C_NA))))
            e2 = enc(params, fb(node0, nbr, et, cv), cv, nbr, et)
            s2 = advance(params, jnp.zeros((B, L, meta["d"])), e2, nbr, et, extra)
            p2 = np.asarray(probs_of(s2, nbr, et)).argmax(-1)
            p2 = np.where(keep, ds["target"], p2)
            row[f"after_{extra}it"] = float(canonical_ok(rx, p2, out).mean())
        review[f"draft{draft}"] = row
        print(f"review draft r={draft}: {row}", flush=True)
    for path in args.ar:
        review[os.path.basename(path)] = eval_ar(path, rx, args, review=True)
        print(f"  review {os.path.basename(path)}: {review[os.path.basename(path)]}", flush=True)
    res["review"] = review
    json.dump(res, open(args.out, "w"), indent=1)
    print("wrote", args.out, flush=True)


def eval_ar(path, rx, args, review=False):
    """Greedy accuracy, verifier-guided resampling (best of k), and (review) prefix-keep regeneration."""
    import jax
    import jax.numpy as jnp
    import jax_train as J
    J.AR_VOCAB = AR_VOCAB
    params, meta = C.load_params(path)
    mode = meta["mode"]
    qs = [ar_tokens(r, mode) for r in rx]
    m = [len(r["species"]) for r in rx]
    T = max(len(q) for q in qs) + max(m) + 2
    B = len(rx)

    @jax.jit
    def logits_fn(p, tok):
        x = p["emb"]["weight"][tok]
        rows = jnp.broadcast_to(jnp.arange(tok.shape[1])[None], tok.shape)
        for bp in p["blocks"]:
            x = J.block(bp, x, rows, jnp.zeros_like(rows), meta["heads"], causal=True)
        return J.lin(J.rms(x, p["norm"]), p["head"])

    def decode(prefix_coeffs=None, temp=0.0, seed=0):
        rng = np.random.default_rng(seed)
        tok = np.zeros((B, T), np.int32)
        cur = np.zeros(B, int)
        for b, q in enumerate(qs):
            tok[b, :len(q)] = q
            cur[b] = len(q)
            if prefix_coeffs is not None:
                for c in prefix_coeffs[b]:
                    tok[b, cur[b]] = T_COEF1 + c - 1
                    cur[b] += 1
        out = [list(prefix_coeffs[b]) if prefix_coeffs is not None else [] for b in range(B)]
        for _ in range(max(m)):
            lg = np.asarray(logits_fn(params, jnp.asarray(tok)))
            for b in range(B):
                if len(out[b]) >= m[b]:
                    continue
                l = lg[b, cur[b] - 1, T_COEF1:T_COEF1 + CMAX]
                if temp > 0:
                    pr = np.exp((l - l.max()) / temp)
                    c = int(rng.choice(CMAX, p=pr / pr.sum())) + 1
                else:
                    c = int(l.argmax()) + 1
                out[b].append(c)
                tok[b, cur[b]] = T_COEF1 + c - 1
                cur[b] += 1
        return out

    def correct(o):
        return np.array([r["coeffs"] is not None and o_ == list(r["coeffs"]) for r, o_ in zip(rx, o)])

    greedy = decode()
    g_ok = correct(greedy)
    res = {"greedy": float(g_ok.mean())}
    if review:
        prefix = []
        for r, o in zip(rx, greedy):
            k = 0
            while k < len(o) and o[k] == r["coeffs"][k]:
                k += 1
            prefix.append(o[:k])
        res["review_prefix_regen"] = float(correct(decode(prefix_coeffs=prefix)).mean())
        res["kept_frac"] = float(np.mean([len(p) / len(r["coeffs"]) for p, r in zip(prefix, rx)]))
        return res
    solved = g_ok.copy()
    for k in range(1, args.ar_k):
        if solved.all():
            break
        o = decode(temp=1.0, seed=k)
        bal = np.array([balanced_np(r, c) for r, c in zip(rx, o)])
        solved |= bal & correct(o)
    res[f"verifier_best_of_{args.ar_k}"] = float(solved.mean())
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train-canvas", "train-ar", "eval"])
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--mode", default="parsed", choices=["parsed", "raw"])
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--r-min", type=int, default=8)
    ap.add_argument("--r-max", type=int, default=32)
    ap.add_argument("--grad-iters", type=int, default=4)
    ap.add_argument("--pool", type=int, default=150000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="ckpt/chem_canvas")
    ap.add_argument("--canvas", default="ckpt/chem_canvas")
    ap.add_argument("--ar", nargs="*", default=[])
    ap.add_argument("--ar-k", type=int, default=6)
    ap.add_argument("--count", type=int, default=400)
    a = ap.parse_args()
    {"train-canvas": train_canvas, "train-ar": train_ar, "eval": evaluate}[a.cmd](a)
