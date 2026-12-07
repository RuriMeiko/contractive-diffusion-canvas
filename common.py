"""Batch building and generation for both models."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from data import DELTAS, START, WALL
from models import MASK, ARModel

MAX_POS = 24  # training coordinates are randomly offset so every position up to this is seen


def coords(G: int, B: int, device, offset: bool, rng: np.random.Generator):
    r = torch.arange(G, device=device).repeat_interleave(G)[None].expand(B, -1)
    c = torch.arange(G, device=device).repeat(G)[None].expand(B, -1)
    if offset and MAX_POS > G:
        off = torch.from_numpy(rng.integers(0, MAX_POS - G + 1, size=(B, 2))).to(device)
        r, c = r + off[:, :1], c + off[:, 1:]
    return r, c


def loop_batch(pool, idx, device, rng, offset=True):
    G = pool["types"].shape[1]
    B = len(idx)
    types = torch.from_numpy(pool["types"][idx].reshape(B, -1)).long().to(device)
    target = torch.from_numpy(pool["target"][idx].reshape(B, -1)).long().to(device)
    clamp = torch.from_numpy(pool["clamp"][idx].reshape(B, -1)).to(device)
    rows, cols = coords(G, B, device, offset, rng)
    return types, target, clamp, rows, cols


def loop_loss(model, types, target, clamp, rows, cols, r: int, r_prev: int = 0, grad_iters=4):
    """Masked-diffusion loss with recurrent depth r. r_prev > 0 first runs a no-grad step on
    a noisier canvas and warm-starts from its latent state, as happens at inference.
    Static shapes only (torch.where, no boolean indexing) so it compiles for TPU/XLA;
    the caller picks r / r_prev in Python, so each value is one compiled graph."""
    B, L = types.shape
    dev = types.device
    pred = (types != WALL) & ~clamp
    t = torch.rand(B, 1, device=dev) * 0.95 + 0.05
    masked = pred & (torch.rand(B, L, device=dev) < t)
    flipped = pred & ~masked & (torch.rand(B, L, device=dev) < 0.1)
    canvas = torch.where(flipped, 1 - target, target)
    canvas = torch.where(masked, torch.full_like(canvas, MASK), canvas)
    state = model.init_state(B, L, dev)
    if r_prev > 0:
        prev = torch.where(pred & (torch.rand(B, L, device=dev) < 0.3), torch.full_like(canvas, MASK), canvas)
        with torch.no_grad():
            _, state = model.step(types, prev, rows, cols, state, r=r_prev)
        state = state.detach()
    logits, _ = model.step(types, canvas, rows, cols, state, r=r, grad_iters=grad_iters)
    ce = F.cross_entropy(logits.float().reshape(-1, 2), target.reshape(-1), reduction="none").view(B, L)
    w = (masked | flipped).float() + 0.1 * (pred & ~masked & ~flipped).float()
    return (ce * w).sum() / w.sum()


@torch.no_grad()
def loop_generate(model, types, clamp, rows, cols, S: int, r: int, remask: bool = True):
    """Masked-diffusion decoding. remask=True: every step re-decides all cells and keeps
    only the top-K most confident (Mask-Predict style self-correction)."""
    B, L = types.shape
    dev = types.device
    pred = (types != WALL) & ~clamp
    canvas = torch.zeros(B, L, dtype=torch.long, device=dev)
    canvas[clamp] = 1
    canvas[pred] = MASK
    n_total = pred.sum(1)
    state = model.init_state(B, L, dev)
    for s in range(1, S + 1):
        logits, state = model.step(types, canvas, rows, cols, state, r=r)
        prob = logits.float().softmax(-1)
        conf, choice = prob.max(-1)
        K = torch.ceil(n_total * s / S).long()
        if remask:
            cand = pred
        else:
            cand = pred & (canvas == MASK)
            K = K - (pred & (canvas != MASK)).sum(1)
        score = torch.where(cand, conf, torch.full_like(conf, -1.0))
        rank = score.argsort(dim=1, descending=True).argsort(dim=1)
        take = cand & (rank < K[:, None])
        if remask:
            canvas[pred] = MASK
        canvas[take] = choice[take]
    return canvas


def ar_batch(pool, idx, device, rng, offset=True, fixed_len=None):
    """tokens = [grid, SEP, moves..., EOS]; each move/EOS token sits at the agent's cell
    after that move, SEP at the start cell. Loss only on moves after the committed prefix.
    fixed_len pads every batch to the same length (static shapes for TPU)."""
    G = pool["types"].shape[1]
    B = len(idx)
    L0 = G * G
    lens = (pool["moves"][idx] >= 0).sum(1)
    T = fixed_len or (L0 + 2 + int(lens.max()))
    tokens = torch.full((B, T), ARModel.PAD, dtype=torch.long)
    rows = torch.zeros(B, T, dtype=torch.long)
    cols = torch.zeros(B, T, dtype=torch.long)
    loss_mask = torch.zeros(B, T, dtype=torch.bool)
    gr = torch.arange(G).repeat_interleave(G)
    gc = torch.arange(G).repeat(G)
    for b, i in enumerate(idx):
        types = pool["types"][i]
        tokens[b, :L0] = torch.from_numpy(types.reshape(-1)).long()
        rows[b, :L0], cols[b, :L0] = gr, gc
        pos = tuple(int(v) for v in np.argwhere(types == START)[0])
        tokens[b, L0] = ARModel.SEP
        rows[b, L0], cols[b, L0] = pos
        n_m = int(lens[b])
        for t, m in enumerate(pool["moves"][i][:n_m]):
            pos = (pos[0] + DELTAS[m][0], pos[1] + DELTAS[m][1])
            tokens[b, L0 + 1 + t] = ARModel.MOVE0 + int(m)
            rows[b, L0 + 1 + t], cols[b, L0 + 1 + t] = pos
        tokens[b, L0 + 1 + n_m] = ARModel.EOS
        rows[b, L0 + 1 + n_m], cols[b, L0 + 1 + n_m] = pos
        k = int(pool["k"][i])
        loss_mask[b, L0 + k: L0 + 1 + n_m] = True  # positions predicting moves k+1..n and EOS
    if offset and MAX_POS > G:
        off = torch.from_numpy(rng.integers(0, MAX_POS - G + 1, size=(B, 2)))
        rows, cols = rows + off[:, :1], cols + off[:, 1:]
    key_pad = tokens == ARModel.PAD
    return [x.to(device) for x in (tokens, rows, cols, loss_mask, key_pad)]


def ar_loss(model, tokens, rows, cols, loss_mask, key_pad):
    logits = model(tokens, rows, cols, key_pad=key_pad)[:, :-1]
    tgt = tokens[:, 1:]
    m = loss_mask[:, :-1].float()
    ce = F.cross_entropy(logits.float().flatten(0, 1), tgt.flatten(), reduction="none")
    return (ce * m.flatten()).sum() / m.sum()


@torch.no_grad()
def ar_generate(model, pool, idx, device):
    """Greedy decoding from [grid, SEP, committed prefix]. The harness tracks the agent's
    cell (fed back as the 2D position); walking into a wall or off-grid = failure.
    Returns a bool tensor: exact match with the unique target continuation."""
    G = pool["types"].shape[1]
    B, L0 = len(idx), G * G
    rng = np.random.default_rng(0)
    tokens, rows, cols, _, _ = ar_batch(pool, idx, "cpu", rng, offset=False)
    lens = (pool["moves"][idx] >= 0).sum(1)
    ks = pool["k"][idx].astype(int)
    max_len = L0 + 1 + 2 * G * G // 2 + 2
    buf = torch.full((B, max_len), ARModel.PAD, dtype=torch.long)
    br = torch.zeros(B, max_len, dtype=torch.long)
    bc = torch.zeros(B, max_len, dtype=torch.long)
    cur = np.zeros(B, dtype=int)
    pos = []
    for b in range(B):
        n = L0 + 1 + ks[b]
        buf[b, :n], br[b, :n], bc[b, :n] = tokens[b, :n], rows[b, :n], cols[b, :n]
        cur[b] = n
        pos.append((int(rows[b, n - 1]), int(cols[b, n - 1])))
    types = pool["types"][idx]
    done = np.zeros(B, dtype=bool)
    ok = np.zeros(B, dtype=bool)
    out_moves = [[] for _ in range(B)]
    buf, br, bc = buf.to(device), br.to(device), bc.to(device)
    for _ in range(max_len - L0 - 1):
        if done.all():
            break
        L = int(cur.max())
        logits = model(buf[:, :L], br[:, :L], bc[:, :L])
        last = logits[torch.arange(B), torch.from_numpy(cur - 1).to(device)]
        nxt = last[:, ARModel.MOVE0: ARModel.EOS + 1].argmax(-1).cpu().numpy()
        for b in range(B):
            if done[b]:
                continue
            if nxt[b] == 4:  # EOS
                done[b] = True
                target = list(pool["moves"][idx[b]][ks[b]: lens[b]])
                ok[b] = out_moves[b] == [int(x) for x in target]
                continue
            dr, dc = DELTAS[nxt[b]]
            p = (pos[b][0] + dr, pos[b][1] + dc)
            if not (0 <= p[0] < G and 0 <= p[1] < G) or types[b][p] == WALL or cur[b] >= max_len - 1:
                done[b] = True
                continue
            pos[b] = p
            out_moves[b].append(int(nxt[b]))
            buf[b, cur[b]] = ARModel.MOVE0 + int(nxt[b])
            br[b, cur[b]], bc[b, cur[b]] = p
            cur[b] += 1
    return ok
