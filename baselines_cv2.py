"""Parameter-matched (~2.12M) external baseline architectures for Canvas v2 benchmarks.

All baselines implement the same interface as `CanvasV2`:
  - `init_state(B, L, device, dtype)`
  - `encode(node, canvas, nbr, et)`
  - `step(s, e, nbr, et)`
  - `readout(s, nbr, et)`

Architectures:
  - `canvas_v2`: Dual Softmax+MaxPool + ContractiveCore (convex gate + RMSNorm), 2.12M params
  - `ff_gt`:     Non-recurrent 4-layer GraphCoreBlock Transformer (d=198, heads=6), ~2.10M params
  - `dt_recall`: DeepThinking-Recall (Schwarzschild et al. 2021 / Bansal et al. 2022):
                 input-recall concat + Local Softmax Attn only (d=204, heads=6), ~2.14M params
  - `nar_mpnn`:  NAR Encode-Process-Decode Max-MPNN (Veličković et al. / CLRS-30):
                 edge-typed message MLP + tropical max-pool (d=204), ~2.12M params
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from canvas_v2 import (
    CANVAS_VOCAB,
    E_PAD,
    EDGE_VOCAB,
    N_CLASSES,
    NODE_VOCAB,
    CanvasV2,
    GraphCoreBlock,
    RMSNorm,
)

DEFAULT_D = {
    "canvas_v2": 192,
    "ff_gt": 198,
    "dt_recall": 204,
    "nar_mpnn": 204,
}


class AttnOnlyBlock(nn.Module):
    """Local graph attention block without max-pool (100% active o_proj parameters)."""

    def __init__(self, d: int, heads: int, edge_vocab: int = EDGE_VOCAB):
        super().__init__()
        assert d % heads == 0
        self.d = d
        self.heads = heads
        self.hd = d // heads
        inter = 8 * d // 3

        self.norm1 = RMSNorm(d)
        self.norm2 = RMSNorm(d)
        self.qkv_proj = nn.Linear(d, 3 * d, bias=False)
        self.ek = nn.Parameter(torch.randn(edge_vocab, heads, self.hd) * 0.02)
        self.ev = nn.Parameter(torch.randn(edge_vocab, heads, self.hd) * 0.02)
        self.o_proj = nn.Linear(d, d, bias=False)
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

        x = x + self.o_proj(y_attn)
        g, u = self.up_proj(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down_proj(F.silu(g) * u)


class MPNNBlock(nn.Module):
    """CLRS-style edge-typed message passing block with tropical max-aggregation."""

    def __init__(self, d: int, edge_vocab: int = EDGE_VOCAB):
        super().__init__()
        self.d = d
        inter = 8 * d // 3

        self.norm1 = RMSNorm(d)
        self.norm2 = RMSNorm(d)
        self.w_src = nn.Linear(d, d, bias=False)
        self.w_dst = nn.Linear(d, d, bias=False)
        self.emb_e = nn.Embedding(edge_vocab, d)
        nn.init.normal_(self.emb_e.weight, std=0.02)
        self.w_msg = nn.Linear(d, d, bias=False)
        self.w_upd = nn.Linear(d, d, bias=False)
        self.up_proj = nn.Linear(d, 2 * inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, x: torch.Tensor, nbr: torch.Tensor, et: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        K_deg = nbr.shape[2]
        h = self.norm1(x)
        src = self.w_src(h).unsqueeze(2)
        dst_all = self.w_dst(h)
        idx = nbr.reshape(B, L * K_deg).unsqueeze(-1).expand(-1, -1, D)
        dst = torch.gather(dst_all, 1, idx).view(B, L, K_deg, D)

        m = F.silu(src + dst + self.emb_e(et))
        msg = self.w_msg(m)
        valid = et != E_PAD
        agg = msg.masked_fill(~valid.unsqueeze(-1), -1e4).max(dim=2).values
        agg = torch.where(valid.any(dim=2, keepdim=True), agg, torch.zeros_like(agg))

        x = x + self.w_upd(agg)
        g, u = self.up_proj(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down_proj(F.silu(g) * u)


class FeedforwardGraphTransformer(nn.Module):
    """Non-recurrent fixed-depth 4-layer Graph Transformer baseline (~2.10M params)."""

    def __init__(self, d: int = 198, heads: int = 6, n_layers: int = 4, use_maxpool: bool = True):
        super().__init__()
        self.d = d
        self.heads = heads
        self.emb_node = nn.Embedding(NODE_VOCAB, d)
        self.emb_canvas = nn.Embedding(CANVAS_VOCAB, d)
        nn.init.normal_(self.emb_node.weight, std=0.5)
        nn.init.normal_(self.emb_canvas.weight, std=0.5)

        self.blocks = nn.ModuleList([GraphCoreBlock(d, heads, use_maxpool=use_maxpool) for _ in range(n_layers)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, N_CLASSES, bias=True)

    def init_state(self, B: int, L: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(B, L, self.d, device=device, dtype=dtype)

    def encode(self, node: torch.Tensor, canvas: torch.Tensor, nbr: torch.Tensor, et: torch.Tensor) -> torch.Tensor:
        h = self.emb_node(node) + self.emb_canvas(canvas)
        for blk in self.blocks:
            h = blk(h, nbr, et)
        return h

    def step(self, s: torch.Tensor, e: torch.Tensor, nbr: torch.Tensor, et: torch.Tensor) -> torch.Tensor:
        return e

    def readout(self, s: torch.Tensor, nbr: torch.Tensor, et: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(s))


class DeepThinkingRecall(nn.Module):
    """DeepThinking-Recall baseline: input recall concat + local softmax attn (~2.14M params)."""

    def __init__(self, d: int = 204, heads: int = 6, n_prelude: int = 1, n_core: int = 2, n_coda: int = 1):
        super().__init__()
        self.d = d
        self.heads = heads
        self.emb_node = nn.Embedding(NODE_VOCAB, d)
        self.emb_canvas = nn.Embedding(CANVAS_VOCAB, d)
        nn.init.normal_(self.emb_node.weight, std=0.5)
        nn.init.normal_(self.emb_canvas.weight, std=0.5)

        self.prelude = nn.ModuleList([AttnOnlyBlock(d, heads) for _ in range(n_prelude)])
        self.norm_s = RMSNorm(d)
        self.recall_proj = nn.Linear(2 * d, d, bias=False)
        self.core_blocks = nn.ModuleList([AttnOnlyBlock(d, heads) for _ in range(n_core)])
        self.norm_out = RMSNorm(d)
        self.coda = nn.ModuleList([AttnOnlyBlock(d, heads) for _ in range(n_coda)])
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
        cand = self.recall_proj(torch.cat([self.norm_s(s), e], dim=-1))
        for blk in self.core_blocks:
            cand = blk(cand, nbr, et)
        return self.norm_out(cand)

    def readout(self, s: torch.Tensor, nbr: torch.Tensor, et: torch.Tensor) -> torch.Tensor:
        h = s
        for blk in self.coda:
            h = blk(h, nbr, et)
        return self.head(self.norm(h))


class NARMaxMPNN(nn.Module):
    """CLRS-30 style Encode-Process-Decode Max-MPNN baseline (~2.12M params)."""

    def __init__(self, d: int = 204, n_prelude: int = 1, n_core: int = 2, n_coda: int = 1):
        super().__init__()
        self.d = d
        self.emb_node = nn.Embedding(NODE_VOCAB, d)
        self.emb_canvas = nn.Embedding(CANVAS_VOCAB, d)
        nn.init.normal_(self.emb_node.weight, std=0.5)
        nn.init.normal_(self.emb_canvas.weight, std=0.5)

        self.prelude = nn.ModuleList([MPNNBlock(d) for _ in range(n_prelude)])
        self.norm_s = RMSNorm(d)
        self.in_comb = nn.Linear(2 * d, d, bias=False)
        self.core_blocks = nn.ModuleList([MPNNBlock(d) for _ in range(n_core)])
        self.norm_out = RMSNorm(d)
        self.coda = nn.ModuleList([MPNNBlock(d) for _ in range(n_coda)])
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
        ns = self.norm_s(s)
        cand = self.in_comb(torch.cat([ns, e], dim=-1))
        for blk in self.core_blocks:
            cand = blk(cand, nbr, et)
        return self.norm_out(s + (cand - ns))

    def readout(self, s: torch.Tensor, nbr: torch.Tensor, et: torch.Tensor) -> torch.Tensor:
        h = s
        for blk in self.coda:
            h = blk(h, nbr, et)
        return self.head(self.norm(h))


def build_graph_model(
    arch: str = "canvas_v2",
    d: int | None = None,
    heads: int = 6,
    use_maxpool: bool = True,
    use_gate: bool = True,
) -> nn.Module:
    """Instantiate CanvasV2 or any parameter-matched baseline by architecture name."""
    if d is None:
        d = DEFAULT_D[arch]
    if arch == "canvas_v2":
        return CanvasV2(d=d, heads=heads, use_maxpool=use_maxpool, use_gate=use_gate)
    if arch == "ff_gt":
        return FeedforwardGraphTransformer(d=d, heads=heads, use_maxpool=use_maxpool)
    if arch == "dt_recall":
        return DeepThinkingRecall(d=d, heads=heads)
    if arch == "nar_mpnn":
        return NARMaxMPNN(d=d)
    raise ValueError(f"Unknown arch: {arch!r}")
