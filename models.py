"""Two models over the same transformer block (pre-RMSNorm, SwiGLU, 2D RoPE).

LoopDiff: prelude -> recurrent core (shared weights, iterated) -> coda, predicting a
binary canvas over the grid. Inference is masked diffusion: start with every free cell
masked, unmask the most confident cells step by step, re-mask doubtful ones. Each
denoising step runs `r` core iterations and the latent state is carried (warm start)
from one step to the next, so "thinking longer" = more iterations = sharper canvas.

ARModel: decoder-only transformer over [grid tokens, SEP, moves..., EOS]. Every move
token carries the 2D coordinate of the agent after that move, so the AR baseline
always knows where it is (a strong baseline).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import N_TYPES, WALL

MASK = 2  # canvas states: 0 off, 1 on, 2 masked


def rope2d(x: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor, base: float = 100.0):
    """x: (B, H, L, hd); rows/cols: (B, L). First half of hd rotates with row, second with col."""
    hd = x.shape[-1]
    q = hd // 4  # rotation pairs per axis
    freqs = base ** (-torch.arange(q, device=x.device, dtype=torch.float32) / q)
    out = []
    for part, pos in ((x[..., : hd // 2], rows), (x[..., hd // 2:], cols)):
        ang = pos.float()[:, None, :, None] * freqs  # (B, 1, L, q)
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        a, b = part[..., :q], part[..., q:]
        out += [a * cos - b * sin, a * sin + b * cos]
    return torch.cat(out, dim=-1)


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 8 * d // 3 * 2, bias=False)
        self.down = nn.Linear(8 * d // 3, d, bias=False)

    def forward(self, x, rows, cols, causal=False, key_pad=None, local=None):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope2d(q, rows, cols), rope2d(k, rows, cols)
        mask = local  # (B, 1, L, L) bool, True = may attend (local 2D neighbourhood)
        if key_pad is not None:  # (B, L) True = padding
            mask = ~key_pad[:, None, None, :]
            if causal:
                mask = mask & torch.ones(L, L, dtype=torch.bool, device=x.device).tril()
            causal = False
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        x = x + self.o(y.transpose(1, 2).reshape(B, L, D))
        g, u = self.up(self.n2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


def local_mask(rows, cols, radius):
    """(B, 1, L, L): cell q may attend to cell k iff Manhattan distance <= radius."""
    dist = (rows[:, :, None] - rows[:, None, :]).abs() + (cols[:, :, None] - cols[:, None, :]).abs()
    return (dist <= radius)[:, None]


class LoopDiff(nn.Module):
    def __init__(self, d=192, heads=6, n_prelude=1, n_core=2, n_coda=1, radius=0):
        super().__init__()
        self.d = d
        self.radius = radius  # 0 = global attention; >0 = local (Deep-Thinking-style) core
        self.emb_type = nn.Embedding(N_TYPES, d)
        self.emb_canvas = nn.Embedding(3, d)
        self.prelude = nn.ModuleList(Block(d, heads) for _ in range(n_prelude))
        self.adapter = nn.Linear(2 * d, d, bias=False)
        self.core = nn.ModuleList(Block(d, heads) for _ in range(n_core))
        self.coda = nn.ModuleList(Block(d, heads) for _ in range(n_coda))
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, 2)

    def init_state(self, B, L, device):
        return torch.randn(B, L, self.d, device=device) * 0.02

    def step(self, types, canvas, rows, cols, state, r, grad_iters=None):
        """One denoising step: encode (types, canvas), run r core iterations from `state`.
        Only the last `grad_iters` iterations get gradients (truncated BPTT).
        Returns (logits (B, L, 2), new_state)."""
        lm = local_mask(rows, cols, self.radius) if self.radius else None
        e = self.emb_type(types) + self.emb_canvas(canvas)
        for blk in self.prelude:
            e = blk(e, rows, cols, local=lm)
        grad_iters = r if grad_iters is None else min(grad_iters, r)
        s = state
        with torch.no_grad():
            for _ in range(r - grad_iters):
                s = self._core(s, e, rows, cols, lm)
        if grad_iters < r:
            s = s.detach()
        for _ in range(grad_iters):
            s = self._core(s, e, rows, cols, lm)
        h = s
        for blk in self.coda:
            h = blk(h, rows, cols, local=lm)
        return self.head(self.norm(h)), s

    def _core(self, s, e, rows, cols, lm=None):
        x = self.adapter(torch.cat([s, e], dim=-1))
        for blk in self.core:
            x = blk(x, rows, cols, local=lm)
        return x


class ARModel(nn.Module):
    VOCAB = N_TYPES + 1 + 4 + 2  # grid types, SEP, U D L R, EOS, PAD
    SEP, EOS, PAD = N_TYPES, N_TYPES + 5, N_TYPES + 6
    MOVE0 = N_TYPES + 1

    def __init__(self, d=192, heads=6, n_layers=4):
        super().__init__()
        self.emb = nn.Embedding(self.VOCAB, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(n_layers))
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, self.VOCAB)

    def forward(self, tokens, rows, cols, key_pad=None):
        x = self.emb(tokens)
        for blk in self.blocks:
            x = blk(x, rows, cols, causal=True, key_pad=key_pad)
        return self.head(self.norm(x))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


__all__ = ["LoopDiff", "ARModel", "MASK", "WALL", "n_params"]
