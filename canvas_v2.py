"""Canvas v2 (Stage C): Dual Attention+Max-Pool Contractive Graph Reasoner with CPET.

Upgrades over canvas.py v1:
  1. Dual-channel local message passing (local softmax attention + edge-modulated max-pool)
     so multi-hop propagation (Bellman-Ford / dependency / call-cone reachability) does not
     suffer from softmax dilution at high degree or long chains.
  2. Contractive Gated State Update + RMS-bounded hidden state so 64-512 iterations never drift.
  3. CPET (Contractive Progressive Equilibrium Training): two-stage deep supervision with
     35% fully-masked starts, self-conditioned canvas refinement, and fixed-point contraction loss.
  4. `code_impact` task: real multi-file symbol call/return-type/adapter-barrier/test impact
     propagation with Clamp+Inpaint evaluation.

  python canvas_v2.py train --steps 16000 --bs 256 --out ckpt/canvas_v2
  python canvas_v2.py eval  --ckpt ckpt/canvas_v2 --count 300
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import deque
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from data import gen_maze, unique_shortest_path

# ----------------------------------------------------------------------------- vocab
# Node input tokens
N_FREE, N_START, N_GOAL = 1, 2, 3
N_ADIG, N_BDIG, N_SUM = 10, 20, 30
N_DEP, N_TARGET = 40, 41
N_CODE_FUNC = 42
N_CODE_CHG_SIG = 43
N_CODE_CHG_RET = 44
N_CODE_ADAPTER = 45
N_CODE_TEST = 46
N_CODE_REG = 47
N_PAD = 63
NODE_VOCAB = 64

# Edge types (0 = padding)
E_PAD, E_SELF = 0, 1
E_UP, E_DOWN, E_LEFT, E_RIGHT = 2, 3, 4, 5
E_A, E_B, E_TO_SUM, E_LOWER, E_HIGHER = 6, 7, 8, 9, 10
E_PRED, E_SUCC = 11, 12
E_CALLS, E_CALLED_BY, E_USES_RET, E_RET_TO, E_TEST_OF, E_TESTED_BY = 13, 14, 15, 16, 17, 18
E_TO_REG, E_FROM_REG, E_REG_REG = 19, 20, 21
EDGE_VOCAB = 24

K = 12                     # max neighbours per node (incl. self)
N_CLASSES = 10             # output classes 0..9
C_MASK, C_NA = 10, 11      # canvas: 0..9 decided, 10 masked, 11 non-output node
CANVAS_VOCAB = 12

# Code impact target classes
CI_OK = 0
CI_UPDATE_CALLSITE = 1
CI_UPDATE_BODY = 2
CI_UPDATE_ADAPTER = 3
CI_RUN_TEST = 4
CI_ROOT_CHANGE = 5


def _pack(node, nbrs, target):
    """Pack variable-size graph into fixed-degree arrays."""
    L = len(node)
    nb = np.zeros((L, K), np.int32)
    nt = np.zeros((L, K), np.int8)
    for i, lst in enumerate(nbrs):
        lst = [(i, E_SELF)] + lst
        assert len(lst) <= K, f"degree {len(lst)} exceeds K={K}"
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
    for i in range(n):
        v = int(a[i]) + int(b[i]) + carry
        s.append(v % 10)
        carry = v // 10
    s.append(carry)
    A = lambda i: i
    B = lambda i: n + i
    S = lambda i: 2 * n + i
    node = [N_ADIG + int(d) for d in a] + [N_BDIG + int(d) for d in b] + [N_SUM] * (n + 1)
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
        if 3 <= len(anc) < V:
            break
    perm = rng.permutation(V)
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


def compute_code_impact_targets(roles, call_edges, test_edges, root):
    """Exact deterministic ground-truth impact propagation for code_impact.

    roles: list[int] of node tokens (N_CODE_FUNC, N_CODE_ADAPTER, N_CODE_TEST,
           N_CODE_CHG_SIG, N_CODE_CHG_RET).
    call_edges: list[(caller, callee, edge_type)] where edge_type in (E_CALLS, E_USES_RET).
    test_edges: list[(test_node, target_node)] representing E_TEST_OF.
    root: index of the changed symbol.
    """
    V = len(roles)
    target = [CI_OK] * V
    target[root] = CI_ROOT_CHANGE

    # Reverse adjacency: callee -> list of (caller, etype)
    callers_of = [[] for _ in range(V)]
    for u, v, et in call_edges:
        callers_of[v].append((u, et))

    if roles[root] == N_CODE_CHG_SIG:
        for u, _et in callers_of[root]:
            target[u] = CI_UPDATE_ADAPTER if roles[u] == N_CODE_ADAPTER else CI_UPDATE_CALLSITE
    elif roles[root] == N_CODE_CHG_RET:
        q = deque([root])
        while q:
            v = q.popleft()
            for u, et in callers_of[v]:
                if et != E_USES_RET:
                    continue
                if roles[u] == N_CODE_ADAPTER:
                    target[u] = CI_UPDATE_ADAPTER
                elif target[u] == CI_OK:
                    target[u] = CI_UPDATE_BODY
                    q.append(u)

    # Behavioral call cone for tests: any non-test node transitively calling an affected symbol
    affected = {u for u in range(V) if target[u] in (CI_UPDATE_CALLSITE, CI_UPDATE_BODY, CI_UPDATE_ADAPTER, CI_ROOT_CHANGE)}
    touched = set(affected)
    q = deque(affected)
    while q:
        v = q.popleft()
        for u, _et in callers_of[v]:
            if roles[u] != N_CODE_TEST and u not in touched:
                touched.add(u)
                q.append(u)

    for t_node, sym in test_edges:
        if sym in touched:
            target[t_node] = CI_RUN_TEST
    return target


def gen_code_impact_task(rng, V):
    """Generate a layered call DAG with signature/return change + adapter barriers + tests."""
    max_deg = K - 1  # reserve slot 0 for E_SELF
    while True:
        n_tests = max(1, int(round(0.15 * V)))
        n_non_test = V - n_tests
        if n_non_test < 5:
            n_tests = 1
            n_non_test = V - 1

        roles = [N_CODE_ADAPTER if rng.random() < 0.12 else N_CODE_FUNC for _ in range(n_non_test)]
        roles += [N_CODE_TEST] * n_tests

        deg = [0] * V
        call_edges = []
        seen_pairs = set()
        for u in range(1, n_non_test):
            lo = max(0, u - 8)
            cands = [v for v in range(lo, u) if deg[v] < max_deg - 2 and (u, v) not in seen_pairs]
            if not cands:
                continue
            k = min(len(cands), int(rng.integers(1, 4)), max_deg - 2 - deg[u])
            if k <= 0:
                continue
            for v in rng.choice(cands, size=k, replace=False):
                v = int(v)
                if deg[u] >= max_deg - 2 or deg[v] >= max_deg - 2:
                    continue
                et = E_USES_RET if rng.random() < 0.5 else E_CALLS
                call_edges.append((u, v, et))
                seen_pairs.add((u, v))
                deg[u] += 1
                deg[v] += 1

        test_edges = []
        for t_idx in range(n_non_test, V):
            cands = [v for v in range(n_non_test) if deg[v] < max_deg]
            if not cands:
                continue
            k = min(len(cands), int(rng.integers(1, 3)), max_deg - deg[t_idx])
            if k <= 0:
                continue
            for v in rng.choice(cands, size=k, replace=False):
                v = int(v)
                test_edges.append((t_idx, v))
                deg[t_idx] += 1
                deg[v] += 1

        lower_funcs = [i for i in range(max(1, n_non_test // 2)) if roles[i] == N_CODE_FUNC]
        if not lower_funcs:
            lower_funcs = [i for i in range(n_non_test) if roles[i] == N_CODE_FUNC]
        if not lower_funcs:
            continue
        root = int(rng.choice(lower_funcs))
        roles[root] = N_CODE_CHG_SIG if rng.random() < 0.5 else N_CODE_CHG_RET

        target = compute_code_impact_targets(roles, call_edges, test_edges, root)
        if sum(1 for x in target if x > 0) >= 3:
            break

    perm = rng.permutation(V)
    node = [0] * V
    nbrs = [[] for _ in range(V)]
    p_target = [0] * V
    for u in range(V):
        pu = int(perm[u])
        node[pu] = roles[u]
        p_target[pu] = target[u]
    for u, v, et in call_edges:
        pu, pv = int(perm[u]), int(perm[v])
        rev = E_CALLED_BY if et == E_CALLS else E_RET_TO
        nbrs[pu].append((pv, et))
        nbrs[pv].append((pu, rev))
    for t_idx, v in test_edges:
        pt, pv = int(perm[t_idx]), int(perm[v])
        nbrs[pt].append((pv, E_TEST_OF))
        nbrs[pv].append((pt, E_TESTED_BY))
    return _pack(node, nbrs, p_target)


GENS = {
    "maze": gen_maze_task,
    "add": gen_add_task,
    "deps": gen_deps_task,
    "code_impact": gen_code_impact_task,
}
TRAIN_SIZES = {
    "maze": [4, 5],
    "add": list(range(2, 13)),
    "deps": list(range(8, 33)),
    "code_impact": list(range(12, 33)),
}
TEST_SIZES = {
    "maze": [5, 7, 10, 15, 20],
    "add": [12, 24, 48, 96],
    "deps": [32, 64, 128, 256, 512],
    "code_impact": [16, 32, 64, 128, 256],
}
PADS = {"maze": 64, "add": 40, "deps": 32, "code_impact": 32}


def _gen_chunk(args):
    task, sizes, count, seed = args
    rng = np.random.default_rng(seed)
    return [GENS[task](rng, int(rng.choice(sizes))) for _ in range(count)]


def make_set(task, sizes, count, seed, procs=8, pad_to=None):
    chunk = (count + procs - 1) // procs
    jobs = [(task, sizes, min(chunk, count - i * chunk), seed * 7919 + i) for i in range(procs) if count > i * chunk]
    if len(jobs) <= 1:
        items = _gen_chunk(jobs[0])
    else:
        with Pool(len(jobs)) as p:
            items = [x for part in p.map(_gen_chunk, jobs) for x in part]
    L = pad_to or max(len(x[0]) for x in items)
    N = len(items)
    node = np.full((N, L), N_PAD, np.int8)
    nb = np.zeros((N, L, K), np.int32)
    nb[:, :, 0] = np.arange(L, dtype=np.int32)[None, :]
    nt = np.zeros((N, L, K), np.int8)
    nt[:, :, 0] = E_SELF
    tg = np.full((N, L), -1, np.int8)
    for i, (a, b, c, d) in enumerate(items):
        n = len(a)
        node[i, :n], nb[i, :n], nt[i, :n], tg[i, :n] = a, b, c, d
    return {"node": node, "nbr": nb, "etype": nt, "target": tg}


# ----------------------------------------------------------------------------- model (PyTorch)
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        n = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (n * self.weight.float()).to(x.dtype)


class GraphCoreBlock(nn.Module):
    """Local graph block with dual Softmax Attention + Edge-Modulated Max-Pool channels."""

    def __init__(self, d: int, heads: int, edge_vocab: int = EDGE_VOCAB, use_maxpool: bool = True):
        super().__init__()
        assert d % heads == 0
        self.d = d
        self.heads = heads
        self.hd = d // heads
        self.use_maxpool = use_maxpool
        inter = 8 * d // 3

        self.norm1 = RMSNorm(d)
        self.norm2 = RMSNorm(d)
        self.qkv_proj = nn.Linear(d, 3 * d, bias=False)
        self.ek = nn.Parameter(torch.randn(edge_vocab, heads, self.hd) * 0.02)
        self.ev = nn.Parameter(torch.randn(edge_vocab, heads, self.hd) * 0.02)
        self.o_proj = nn.Linear(2 * d, d, bias=False)
        self.up_proj = nn.Linear(d, 2 * inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, x: torch.Tensor, nbr: torch.Tensor, et: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        K_deg = nbr.shape[2]
        h = self.norm1(x)
        q, k_all, v_all = self.qkv_proj(h).chunk(3, dim=-1)
        q = q.view(B, L, self.heads, self.hd)

        idx = nbr.reshape(B, L * K_deg).unsqueeze(-1).expand(-1, -1, D)
        k = torch.gather(k_all, 1, idx).view(B, L, K_deg, self.heads, self.hd) + self.ek[et]
        v = torch.gather(v_all, 1, idx).view(B, L, K_deg, self.heads, self.hd) + self.ev[et]

        valid = et != E_PAD
        scores = torch.einsum("blhd,blkhd->blkh", q, k) / math.sqrt(self.hd)
        scores = scores.masked_fill(~valid.unsqueeze(-1), -1e4)
        attn = torch.softmax(scores.float(), dim=2).to(v.dtype)
        y_attn = torch.einsum("blkh,blkhd->blhd", attn, v).reshape(B, L, D)

        v_flat = v.reshape(B, L, K_deg, D)
        if self.use_maxpool:
            y_max = v_flat.masked_fill(~valid.unsqueeze(-1), -1e4).max(dim=2).values
            y_max = torch.where(valid.any(dim=2, keepdim=True), y_max, torch.zeros_like(y_max))
        else:
            y_max = torch.zeros_like(y_attn)

        x = x + self.o_proj(torch.cat([y_attn, y_max], dim=-1))
        g, u = self.up_proj(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down_proj(F.silu(g) * u)


class ContractiveCore(nn.Module):
    """Recurrent core with conservative gated update + hypersphere RMS normalization."""

    def __init__(
        self, d: int, heads: int, edge_vocab: int = EDGE_VOCAB, n_blocks: int = 2,
        use_maxpool: bool = True, use_gate: bool = True,
    ):
        super().__init__()
        self.use_gate = use_gate
        self.norm_s = RMSNorm(d)
        self.norm_c = RMSNorm(d)
        self.norm_out = RMSNorm(d)
        self.in_proj = nn.Linear(d, d, bias=False)
        self.blocks = nn.ModuleList([GraphCoreBlock(d, heads, edge_vocab, use_maxpool=use_maxpool) for _ in range(n_blocks)])
        self.gate_proj = nn.Linear(3 * d, d, bias=True)
        nn.init.constant_(self.gate_proj.bias, -1.0)

    def forward(self, s: torch.Tensor, e: torch.Tensor, nbr: torch.Tensor, et: torch.Tensor) -> torch.Tensor:
        ns = self.norm_s(s)
        cand = ns + self.in_proj(e)
        for blk in self.blocks:
            cand = blk(cand, nbr, et)
        if not self.use_gate:
            return self.norm_out(cand)
        g = torch.sigmoid(self.gate_proj(torch.cat([ns, self.norm_c(cand), e], dim=-1)))
        return self.norm_out((1.0 - g) * s + g * cand)


class CanvasV2(nn.Module):
    def __init__(
        self, d: int = 192, heads: int = 6, n_prelude: int = 1, n_core: int = 2, n_coda: int = 1,
        use_maxpool: bool = True, use_gate: bool = True,
    ):
        super().__init__()
        self.d = d
        self.heads = heads
        self.emb_node = nn.Embedding(NODE_VOCAB, d)
        self.emb_canvas = nn.Embedding(CANVAS_VOCAB, d)
        nn.init.normal_(self.emb_node.weight, std=0.5)
        nn.init.normal_(self.emb_canvas.weight, std=0.5)

        self.prelude = nn.ModuleList([GraphCoreBlock(d, heads, use_maxpool=use_maxpool) for _ in range(n_prelude)])
        self.core = ContractiveCore(d, heads, n_blocks=n_core, use_maxpool=use_maxpool, use_gate=use_gate)
        self.coda = nn.ModuleList([GraphCoreBlock(d, heads, use_maxpool=use_maxpool) for _ in range(n_coda)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, N_CLASSES, bias=True)

    def init_state(self, B: int, L: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        s = torch.randn(B, L, self.d, device=device, dtype=dtype)
        return s * torch.rsqrt(s.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dtype)

    def encode(self, node: torch.Tensor, canvas: torch.Tensor, nbr: torch.Tensor, et: torch.Tensor) -> torch.Tensor:
        e = self.emb_node(node) + self.emb_canvas(canvas)
        for blk in self.prelude:
            e = blk(e, nbr, et)
        return e

    def step(self, s: torch.Tensor, e: torch.Tensor, nbr: torch.Tensor, et: torch.Tensor) -> torch.Tensor:
        return self.core(s, e, nbr, et)

    def readout(self, s: torch.Tensor, nbr: torch.Tensor, et: torch.Tensor) -> torch.Tensor:
        h = s
        for blk in self.coda:
            h = blk(h, nbr, et)
        return self.head(self.norm(h))


# ----------------------------------------------------------------------------- CPET loss & train
def cpet_step(model, node, nbr, et, target, r1: int, grad_iters: int = 3, grad_iters_2: int = 2,
              self_cond_prob: float = 0.5, fp_weight: float = 0.05, use_ckpt: bool = False, step_fn=None):
    """One Contractive Progressive Equilibrium Training step (two stages + contraction loss)."""
    B, L = node.shape
    dev = node.device
    out = target >= 0
    step_call = model.step if step_fn is None else step_fn

    full_mask = torch.rand(B, 1, device=dev) < 0.35
    t = torch.rand(B, 1, device=dev) * 0.95 + 0.05
    masked = out & (full_mask | (torch.rand(B, L, device=dev) < t))
    flipped = out & ~masked & (torch.rand(B, L, device=dev) < 0.1)
    rnd = torch.randint(0, N_CLASSES, (B, L), device=dev)
    canvas1 = torch.where(out, torch.where(masked, C_MASK, torch.where(flipped, rnd, target)), C_NA)

    e1 = model.encode(node, canvas1, nbr, et)
    s = model.init_state(B, L, dev, e1.dtype)

    n_nograd = max(r1 - grad_iters, 0)
    if n_nograd > 0:
        with torch.no_grad():
            for _ in range(n_nograd):
                s = step_call(s, e1, nbr, et)
    n_grad1 = min(r1, grad_iters)
    for _ in range(n_grad1):
        s = checkpoint(step_call, s, e1, nbr, et, use_reentrant=False) if use_ckpt else step_call(s, e1, nbr, et)
    s1 = s
    logits1 = model.readout(s1, nbr, et)

    target_safe = target.clamp(min=0)
    ce1 = F.cross_entropy(logits1.float().reshape(-1, N_CLASSES), target_safe.reshape(-1), reduction="none").view(B, L)
    w1 = (masked | flipped).float() + 0.2 * (out & ~masked & ~flipped).float()
    loss1 = (ce1 * w1).sum() / w1.sum().clamp_min(1.0)

    # Stage 2: equilibrium continuation + optional self-conditioning on confident predictions
    s1_det = s1.detach()
    if random.random() < self_cond_prob:
        with torch.no_grad():
            probs1 = torch.softmax(logits1.detach().float(), dim=-1)
            conf, pred1 = probs1.max(dim=-1)
            fill = (canvas1 == C_MASK) & (conf > 0.80)
            canvas2 = torch.where(fill, pred1, canvas1)
        e2 = model.encode(node, canvas2, nbr, et)
    else:
        e2 = e1

    s2 = s1_det
    for _ in range(grad_iters_2):
        s2 = checkpoint(step_call, s2, e2, nbr, et, use_reentrant=False) if use_ckpt else step_call(s2, e2, nbr, et)
    logits2 = model.readout(s2, nbr, et)
    ce2 = F.cross_entropy(logits2.float().reshape(-1, N_CLASSES), target_safe.reshape(-1), reduction="none").view(B, L)
    w2 = out.float()
    loss2 = (ce2 * w2).sum() / w2.sum().clamp_min(1.0)

    with torch.no_grad():
        correct1 = (logits1.detach().argmax(dim=-1) == target) & out
    fp_loss = ((s2.float() - s1_det.float()).pow(2).mean(dim=-1) * correct1.float()).sum() / correct1.float().sum().clamp_min(1.0)

    loss = 0.5 * loss1 + 0.5 * loss2 + fp_weight * fp_loss
    return loss, {"loss1": float(loss1.detach()), "loss2": float(loss2.detach()), "fp": float(fp_loss.detach())}


def _resolve_amp(dev: torch.device, amp_mode: str = "auto") -> bool:
    if amp_mode == "fp32":
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        return False
    if amp_mode == "bf16":
        return dev.type == "cuda"
    return dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)


def _build_model(arch: str, d: int | None, heads: int, use_maxpool: bool, use_gate: bool):
    from baselines_cv2 import DEFAULT_D, build_graph_model
    d_use = DEFAULT_D[arch] if d is None else d
    return build_graph_model(arch=arch, d=d_use, heads=heads, use_maxpool=use_maxpool, use_gate=use_gate), d_use


def train(args):
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    tasks = args.tasks.split(",")
    data = {}
    for i, t in enumerate(tasks):
        t0 = time.time()
        cache = f"pools/canvasv2_{t}_{args.pool}.npz"
        if os.path.exists(cache):
            z = np.load(cache)
            ds = {k: z[k] for k in z.files}
        else:
            ds = make_set(t, TRAIN_SIZES[t], args.pool, seed=100 + i, pad_to=PADS[t])
            os.makedirs("pools", exist_ok=True)
            np.savez(cache, **ds)
        data[t] = {
            "node": torch.from_numpy(ds["node"]).to(device=dev, dtype=torch.int8),
            "nbr": torch.from_numpy(ds["nbr"]).to(device=dev, dtype=torch.int16),
            "etype": torch.from_numpy(ds["etype"]).to(device=dev, dtype=torch.int8),
            "target": torch.from_numpy(ds["target"]).to(device=dev, dtype=torch.int8),
        }
        print(f"{t}: {tuple(data[t]['node'].shape)} in {time.time() - t0:.1f}s", flush=True)

    model, d_use = _build_model(args.arch, args.d, args.heads, args.use_maxpool, args.use_gate)
    model = model.to(dev)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    use_amp = _resolve_amp(dev, args.amp)
    print(
        f"{args.arch} (d={d_use}) params: {n_p:.2f}M on {dev} (amp={args.amp}->{use_amp}, "
        f"compile={args.compile}, ckpt={args.grad_ckpt}, maxpool={args.use_maxpool}, "
        f"gate={args.use_gate}, fp_w={args.fp_weight})",
        flush=True,
    )
    step_fn = torch.compile(model.step, dynamic=True) if (args.compile and args.arch != "ff_gt") else model.step

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    warm = min(500, max(1, args.steps // 10))

    def lr_at(s):
        if s < warm:
            return args.lr * (s + 1) / warm
        prog = (s - warm) / max(1, args.steps - warm)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def save(step_now):
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        torch.save(model.state_dict(), args.out + ".pt")
        json.dump(
            {"arch": args.arch, "d": d_use, "heads": args.heads, "steps": step_now, "tasks": tasks,
             "r_min": args.r_min, "r_max": args.r_max, "amp": args.amp,
             "use_maxpool": args.use_maxpool, "use_gate": args.use_gate,
             "fp_weight": args.fp_weight, "self_cond_prob": args.self_cond_prob},
            open(args.out + ".json", "w"),
        )

    hist = {t: [] for t in tasks}
    fp_hist = []
    t0 = time.time()
    t_steady, steady_step = None, 0
    warmup_steps = min(10, args.steps // 5)
    log_every = 500 if args.steps > 500 else 50

    for step in range(1, args.steps + 1):
        lr = lr_at(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr

        t = tasks[random.randrange(len(tasks))]
        ds = data[t]
        idx = torch.randint(0, ds["node"].shape[0], (args.bs,), device=dev)
        node = ds["node"][idx].long()
        nbr = ds["nbr"][idx].long()
        et = ds["etype"][idx].long()
        target = ds["target"][idx].long()

        r1 = random.randint(args.r_min, args.r_max)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, metrics = cpet_step(
                model, node, nbr, et, target,
                r1=r1, grad_iters=args.grad_iters, grad_iters_2=args.grad_iters_2,
                self_cond_prob=args.self_cond_prob, fp_weight=args.fp_weight,
                use_ckpt=args.grad_ckpt, step_fn=step_fn,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        hist[t].append(float(loss.detach()))
        fp_hist.append(metrics["fp"])

        if t_steady is None and step >= warmup_steps:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_steady, steady_step = time.time(), step

        if step % log_every == 0 or step == args.steps:
            now = time.time()
            el_s = now - (t_steady if t_steady is not None else t0)
            done_s = max(1, step - steady_step) if t_steady is not None else step
            parts = [f"{k}={sum(v[-20:]) / len(v[-20:]):.4f}" for k, v in hist.items() if v]
            fp_m = sum(fp_hist[-20:]) / len(fp_hist[-20:])
            sps = done_s * args.bs / max(el_s, 1e-6)
            eta = (args.steps - step) / max(done_s / max(el_s, 1e-6), 1e-6) / 60
            print(f"step {step}/{args.steps} {' '.join(parts)} fp={fp_m:.4f} | {sps:,.0f} samples/s eta {eta:.1f}m",
                  flush=True)

        if args.save_every and step % args.save_every == 0 and step < args.steps:
            save(step)

    save(args.steps)
    print(f"saved {args.out}.pt ({time.time() - t0:.1f}s)", flush=True)


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def _eval_batch(model, node, nbr, et, target, checkpoints, dev, use_amp, self_cond=False, sc_mode=None):
    if sc_mode is None:
        sc_mode = "sc" if self_cond else "std"
    B, L = node.shape
    out = target >= 0
    canvas = torch.where(out, C_MASK, C_NA)
    max_it = checkpoints[-1]
    ckpt_set = set(checkpoints)
    stride = 4

    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
        e = model.encode(node, canvas, nbr, et)
        s = model.init_state(B, L, dev, e.dtype)

        accs_t = {}
        done_at = torch.full((B,), -1, dtype=torch.long, device=dev)
        pred_halt = torch.zeros((B, L), dtype=torch.long, device=dev)
        last_pred = None
        same = torch.zeros((B,), dtype=torch.long, device=dev)
        zeros_b = torch.zeros((B,), dtype=torch.long, device=dev)

        for it in range(stride, max_it + 1, stride):
            s_prev = s
            for _ in range(stride):
                s = model.step(s, e, nbr, et)
            logits = model.readout(s, nbr, et)
            pred = logits.argmax(dim=-1)

            delta = (s.float() - s_prev.float()).abs().amax(dim=(1, 2))
            if last_pred is not None:
                unchanged = (pred == last_pred).all(dim=1)
                same = torch.where(unchanged, same + 1, zeros_b)
                newly = ((same >= 3) | ((it >= 8) & (delta < 1e-2))) & (done_at < 0)
                done_at = torch.where(newly, torch.full_like(done_at, it), done_at)
                pred_halt = torch.where(newly.unsqueeze(1), pred, pred_halt)
            last_pred = pred

            if it in ckpt_set:
                accs_t[it] = ((pred == target) | ~out).all(dim=1).sum()

            if sc_mode != "std" and it % 16 == 0 and it < max_it:
                probs = torch.softmax(logits.float(), dim=-1)
                conf, pmax = probs.max(dim=-1)
                if sc_mode == "sc":
                    fill = (canvas == C_MASK) & (conf > 0.95)
                    if fill.any():
                        canvas = torch.where(fill, pmax, canvas)
                        e = model.encode(node, canvas, nbr, et)
                elif sc_mode == "wsc":
                    fill = (canvas == C_MASK) & (conf > 0.95) & (pmax > 0)
                    if fill.any():
                        canvas = torch.where(fill, pmax, canvas)
                        e = model.encode(node, canvas, nbr, et)
                elif sc_mode == "resc":
                    new_canvas = torch.where(out, torch.where(conf > 0.95, pmax, C_MASK), C_NA)
                    if (new_canvas != canvas).any():
                        canvas = new_canvas
                        e = model.encode(node, canvas, nbr, et)
                else:
                    raise ValueError(f"Unknown sc_mode: {sc_mode!r}")

    rem = done_at < 0
    pred_halt = torch.where(rem.unsqueeze(1), last_pred, pred_halt)
    done_at = torch.where(rem, torch.full_like(done_at, max_it), done_at)
    ok_h = int(((pred_halt == target) | ~out).all(dim=1).sum().item())
    accs = {c: int(accs_t[c].item()) for c in checkpoints}
    return accs, ok_h, done_at.cpu().numpy()


@torch.no_grad()
def _eval_clamp_inpaint(model, ds, dev, use_amp, draft_iters=4, extra_iters=16):
    """Compare continuing +extra_iters without clamp vs clamping 50% correct + adapters."""
    N = ds["node"].shape[0]
    bs = 32
    rng = np.random.default_rng(42)
    draft_ok, cont_ok, clamp_ok = 0, 0, 0
    for i in range(0, N, bs):
        node = torch.from_numpy(ds["node"][i:i + bs]).long().to(dev)
        nbr = torch.from_numpy(ds["nbr"][i:i + bs]).long().to(dev)
        et = torch.from_numpy(ds["etype"][i:i + bs]).long().to(dev)
        target = torch.from_numpy(ds["target"][i:i + bs]).long().to(dev)
        B, L = node.shape
        out = target >= 0
        canvas0 = torch.where(out, C_MASK, C_NA)

        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
            e0 = model.encode(node, canvas0, nbr, et)
            s = model.init_state(B, L, dev, e0.dtype)
            for _ in range(draft_iters):
                s = model.step(s, e0, nbr, et)
            pred_d = model.readout(s, nbr, et).argmax(dim=-1)
            draft_ok += int(((pred_d == target) | ~out).all(dim=1).sum())

            # Control: continue without clamp
            s_cont = s.clone()
            for _ in range(extra_iters):
                s_cont = model.step(s_cont, e0, nbr, et)
            pred_c = model.readout(s_cont, nbr, et).argmax(dim=-1)
            cont_ok += int(((pred_c == target) | ~out).all(dim=1).sum())

            # Clamp 50% of correct predictions + all adapter nodes
            correct = (pred_d == target) & out
            keep_rand = torch.from_numpy((rng.random((B, L)) < 0.5)).to(dev)
            is_adapter = node == N_CODE_ADAPTER
            clamp_mask = (correct & keep_rand) | (is_adapter & out)
            canvas_cl = torch.where(out, torch.where(clamp_mask, target, C_MASK), C_NA)
            e_cl = model.encode(node, canvas_cl, nbr, et)
            s_cl = s.clone()
            for _ in range(extra_iters):
                s_cl = model.step(s_cl, e_cl, nbr, et)
            pred_cl = model.readout(s_cl, nbr, et).argmax(dim=-1)
            clamp_ok += int(((pred_cl == target) | ~out).all(dim=1).sum())

    return {"draft_acc": draft_ok / N, "continue_no_clamp": cont_ok / N, "clamp_inpaint": clamp_ok / N}


def evaluate(args):
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    meta = json.load(open(args.ckpt + ".json"))
    arch = meta.get("arch", "canvas_v2")
    model, _ = _build_model(
        arch, meta.get("d"), meta.get("heads", 6),
        use_maxpool=meta.get("use_maxpool", True), use_gate=meta.get("use_gate", True),
    )
    model = model.to(dev).eval()
    model.load_state_dict(torch.load(args.ckpt + ".pt", map_location=dev, weights_only=True))
    amp_mode = args.amp if args.amp != "auto" else meta.get("amp", "auto")
    use_amp = _resolve_amp(dev, amp_mode)
    checkpoints = [int(x) for x in args.iters.split(",")]
    tasks = args.tasks.split(",") if args.tasks else meta["tasks"]

    if args.sc_modes:
        sc_modes = [m.strip() for m in args.sc_modes.split(",") if m.strip()]
    else:
        sc_modes = ["std", "sc"] if args.selfcond else ["std"]
    eval_sizes_override = [int(x) for x in args.eval_sizes.split(",")] if args.eval_sizes else None

    v1_path = "kaggle_out/canvas/ckpt/canvas_eval.json"
    v1 = json.load(open(v1_path)) if os.path.exists(v1_path) else {}

    res = {}
    for t in tasks:
        sizes = eval_sizes_override if eval_sizes_override is not None else TEST_SIZES[t]
        for size in sizes:
            ds = make_set(t, [size], args.count, seed=9000 + size)
            N, L = ds["node"].shape
            ebs = 32 if L <= 300 else (16 if L <= 600 else 8)

            for sc_mode in sc_modes:
                tot_accs = {c: 0 for c in checkpoints}
                tot_halt_ok = 0
                halt_iters_all = []
                t0 = time.time()
                for i in range(0, N, ebs):
                    node = torch.from_numpy(ds["node"][i:i + ebs]).long().to(dev)
                    nbr = torch.from_numpy(ds["nbr"][i:i + ebs]).long().to(dev)
                    et = torch.from_numpy(ds["etype"][i:i + ebs]).long().to(dev)
                    target = torch.from_numpy(ds["target"][i:i + ebs]).long().to(dev)
                    accs, h_ok, d_at = _eval_batch(
                        model, node, nbr, et, target, checkpoints, dev, use_amp, sc_mode=sc_mode
                    )
                    for c in checkpoints:
                        tot_accs[c] += accs[c]
                    tot_halt_ok += h_ok
                    halt_iters_all.append(d_at)
                accs_avg = {str(c): tot_accs[c] / N for c in checkpoints}
                h_acc = tot_halt_ok / N
                h_it = float(np.concatenate(halt_iters_all).mean())
                key = f"{t}|{size}" if sc_mode == "std" else f"{t}|{size}|{sc_mode}"
                res[key] = {"acc": accs_avg, "halt_acc": h_acc, "halt_iters": h_it, "nodes": int(L)}

                v1_str = f" | v1={v1[key]['halt_acc']:.2f}" if key in v1 else ""
                print(f"{key:20s} nodes={L:4d} "
                      + " ".join(f"r{c}={accs_avg[str(c)]:.2f}" for c in checkpoints)
                      + f" | halt={h_acc:.2f}@{h_it:.0f}{v1_str} ({time.time() - t0:.1f}s)", flush=True)

            if t == "code_impact" and size in (64, 128) and eval_sizes_override is None:
                ci_res = _eval_clamp_inpaint(model, ds, dev, use_amp)
                res[f"code_impact|{size}|clamp_inpaint"] = ci_res
                print(f"code_impact|{size} clamp+inpaint: draft={ci_res['draft_acc']:.2f} "
                      f"no_clamp={ci_res['continue_no_clamp']:.2f} clamp={ci_res['clamp_inpaint']:.2f}", flush=True)

    out_path = args.out_eval or (args.ckpt + "_eval.json")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump(res, open(out_path, "w"), indent=1)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--arch", choices=["canvas_v2", "ff_gt", "dt_recall", "nar_mpnn"], default="canvas_v2")
    ap.add_argument("--amp", choices=["auto", "bf16", "fp32"], default="auto")
    ap.add_argument("--tasks", default="maze,add,deps,code_impact")
    ap.add_argument("--d", type=int, default=None)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--r-min", type=int, default=4)
    ap.add_argument("--r-max", type=int, default=24)
    ap.add_argument("--grad-iters", type=int, default=3)
    ap.add_argument("--grad-iters-2", type=int, default=2)
    ap.add_argument("--grad-ckpt", action="store_true", default=False)
    ap.add_argument("--compile", action="store_true", default=False)
    ap.add_argument("--pool", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--out", default="ckpt/canvas_v2")
    ap.add_argument("--ckpt", default="ckpt/canvas_v2")
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--iters", default="8,16,32,64,128,256,512")
    ap.add_argument("--selfcond", action="store_true", default=True)
    ap.add_argument("--no-selfcond", dest="selfcond", action="store_false")
    ap.add_argument("--sc-modes", default=None, help="Comma-separated modes: std,sc,wsc,resc")
    ap.add_argument("--eval-sizes", default=None, help="Override TEST_SIZES, e.g. 256,512")
    ap.add_argument("--out-eval", default=None, help="Optional output eval json path")
    ap.add_argument("--no-maxpool", dest="use_maxpool", action="store_false", default=True)
    ap.add_argument("--no-gate", dest="use_gate", action="store_false", default=True)
    ap.add_argument("--fp-weight", type=float, default=0.05)
    ap.add_argument("--self-cond-prob", type=float, default=0.5)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)
