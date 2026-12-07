"""QwenTextCanvas: Contractive Diffusion Text Canvas on Qwen3-0.6B.

Generates real text, math reasoning, Python code, and Fill-in-the-Middle Clamp & Inpaint
directly on a parallel `[MASK]` token canvas by unifying:
  1. Shift-1 Causal-Prompt + Bidirectional-Canvas Masked Diffusion on Qwen3-0.6B (LoRA + learnable `[MASK]`).
  2. Lightweight per-slot `TextContractiveCore` (~14M params) running K contractive iterations per
     outer denoising step T: Active Prompt Re-Read + Inner Draft Token-Guess Feedback +
     Dual Bidirectional 1D-RoPE Attention & Kernel-5 Neighbor Max-Pool + Hypersphere Convex Gate.
  3. Decoupled 3-stage training loss (`0.25*L(K=0) + 0.35*L(k1) + 0.40*L(k2) + fp_w*L_fp`)
     with `fp_weight=0.0` default (avoiding the Silent-Relay Paradox).

Commands:
  python text_canvas.py prepare  --data-dir data_cache/text_canvas_mix
  python text_canvas.py train    --data-dir data_cache/text_canvas_mix --steps 5000 --out ckpt/text_canvas_main
  python text_canvas.py eval_ppl --ckpt ckpt/text_canvas_main --data-dir data_cache/text_canvas_mix --ks 0,1,2,4,8,12,16
  python text_canvas.py generate --ckpt ckpt/text_canvas_main --prompt "Giải thích ngắn gọn AI là gì." --T 8 --K 4 --show-steps
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from canvas_v2 import RMSNorm

DEFAULT_PAD_ID = 151643
DEFAULT_EOS_ID = 151645
DEFAULT_MASK_ID = 151669


def _unit_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _apply_rope_1d(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 1D RoPE to q, k of shape [B, H, M, hd]."""
    M = q.shape[2]
    hd = q.shape[3]
    dev = q.device
    half = hd // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=dev, dtype=torch.float32) / half))
    pos = torch.arange(M, device=dev, dtype=torch.float32)
    freqs = torch.einsum("m,d->md", pos, inv_freq)
    cos = freqs.cos()[None, None, :, :].to(q.dtype)
    sin = freqs.sin()[None, None, :, :].to(q.dtype)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half : 2 * half]
        y = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        if 2 * half < hd:
            y = torch.cat([y, x[..., 2 * half :]], dim=-1)
        return y

    return _rot(q), _rot(k)


class CanvasTextBlock(nn.Module):
    """Bidirectional 1D-RoPE self-attention + kernel-5 tropical neighbor max-pool + SwiGLU FFN."""

    def __init__(self, d: int = 512, heads: int = 8, use_maxpool: bool = True):
        super().__init__()
        assert d % heads == 0
        self.d = d
        self.heads = heads
        self.hd = d // heads
        self.use_maxpool = use_maxpool
        inter = 8 * d // 3

        self.norm1 = RMSNorm(d)
        self.norm2 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(2 * d, d, bias=False)
        self.up_proj = nn.Linear(d, 2 * inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, M, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, M, self.heads, self.hd).transpose(1, 2)
        k = k.view(B, M, self.heads, self.hd).transpose(1, 2)
        v_h = v.view(B, M, self.heads, self.hd).transpose(1, 2)

        q, k = _apply_rope_1d(q, k)
        y_attn = F.scaled_dot_product_attention(q, k, v_h, is_causal=False)
        y_attn = y_attn.transpose(1, 2).reshape(B, M, D)

        if self.use_maxpool:
            y_max = F.max_pool1d(v.transpose(1, 2), kernel_size=5, stride=1, padding=2).transpose(1, 2)
        else:
            y_max = torch.zeros_like(y_attn)

        x = x + self.o_proj(torch.cat([y_attn, y_max], dim=-1))
        g, u = self.up_proj(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down_proj(F.silu(g) * u)


class TextContractiveCore(nn.Module):
    """Per-token contractive canvas refiner with Active Prompt Re-Read & Draft Token Feedback."""

    def __init__(
        self,
        d_llm: int = 1024,
        d_canvas: int = 512,
        heads: int = 8,
        n_core: int = 2,
        use_maxpool: bool = True,
        use_gate: bool = True,
        use_active_read: bool = True,
        use_draft_fb: bool = True,
    ):
        super().__init__()
        assert d_canvas % heads == 0
        self.d_llm = d_llm
        self.d_canvas = d_canvas
        self.heads = heads
        self.hd = d_canvas // heads
        self.use_gate = use_gate
        self.use_active_read = use_active_read
        self.use_draft_fb = use_draft_fb

        # Initial canvas projection
        self.in_norm = RMSNorm(d_llm)
        self.proj_in = nn.Linear(d_llm, d_canvas, bias=False)

        # Active prompt KV cross-attention
        self.p_norm = RMSNorm(d_llm)
        self.read_k = nn.Linear(d_llm, d_canvas, bias=False)
        self.read_v = nn.Linear(d_llm, d_canvas, bias=False)
        self.read_q_norm = RMSNorm(d_canvas)
        self.read_q = nn.Linear(d_canvas, d_canvas, bias=False)
        self.read_out = nn.Linear(d_canvas, d_canvas, bias=False)

        # Inner draft token-guess embedding projection
        self.tok_norm = RMSNorm(d_llm)
        self.tok_proj = nn.Linear(d_llm, d_canvas, bias=False)
        nn.init.normal_(self.tok_proj.weight, std=0.02)

        # Contractive core
        self.norm_s = RMSNorm(d_canvas)
        self.norm_c = RMSNorm(d_canvas)
        self.norm_e = RMSNorm(d_canvas)
        self.norm_out = RMSNorm(d_canvas)
        self.core_in = nn.Linear(d_canvas, d_canvas, bias=False)
        self.blocks = nn.ModuleList([CanvasTextBlock(d_canvas, heads, use_maxpool=use_maxpool) for _ in range(n_core)])
        self.gate_proj = nn.Linear(3 * d_canvas, d_canvas, bias=True)
        nn.init.constant_(self.gate_proj.bias, -1.0)

        # Post-norm matched residual write-back (O(1) RMS scale matching base.model.norm(E_c))
        self.norm_w = RMSNorm(d_canvas)
        self.w_out = nn.Linear(d_canvas, d_llm, bias=False)
        nn.init.normal_(self.w_out.weight, std=0.02)
        self.out_scale = nn.Parameter(torch.tensor(0.15))

    def prepare_context(self, E_c: torch.Tensor, H_p: torch.Tensor):
        e0 = self.proj_in(self.in_norm(E_c.float()))
        if self.use_active_read:
            hp = self.p_norm(H_p.float())
            B, P, _ = hp.shape
            K_p = self.read_k(hp).view(B, P, self.heads, self.hd).transpose(1, 2)
            V_p = self.read_v(hp).view(B, P, self.heads, self.hd).transpose(1, 2)
        else:
            K_p, V_p = None, None
        return e0, K_p, V_p

    def active_read(self, s: torch.Tensor, K_p: torch.Tensor, V_p: torch.Tensor, prompt_valid: torch.Tensor) -> torch.Tensor:
        B, M, _ = s.shape
        q = self.read_q(self.read_q_norm(s)).view(B, M, self.heads, self.hd).transpose(1, 2)
        # prompt_valid: [B, P] -> attn mask [B, 1, 1, P]
        has_p = prompt_valid.any(dim=1)[:, None, None, None]
        scores = torch.matmul(q, K_p.transpose(-2, -1)) / math.sqrt(self.hd)
        scores = scores.masked_fill(~prompt_valid[:, None, None, :], -1e4)
        attn = torch.softmax(scores.float(), dim=-1)
        attn = torch.where(has_p, attn, torch.zeros_like(attn))
        ctx = torch.matmul(attn, V_p).transpose(1, 2).reshape(B, M, self.d_canvas)
        return self.read_out(ctx)

    def step_once(
        self,
        s: torch.Tensor,
        e0: torch.Tensor,
        K_p: torch.Tensor | None,
        V_p: torch.Tensor | None,
        prompt_valid: torch.Tensor,
        draft_e: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inj = e0
        if self.use_active_read and K_p is not None and V_p is not None:
            inj = inj + self.active_read(s, K_p, V_p, prompt_valid)
        if draft_e is not None:
            inj = inj + draft_e

        ns = self.norm_s(s)
        cand = ns + self.core_in(inj)
        for blk in self.blocks:
            cand = blk(cand)
        if not self.use_gate:
            return self.norm_out(cand)
        g = torch.sigmoid(self.gate_proj(torch.cat([ns, self.norm_c(cand), self.norm_e(inj)], dim=-1)))
        return self.norm_out((1.0 - g) * s + g * cand)

    def write_back(self, E_c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return E_c.float() + self.out_scale * self.w_out(self.norm_w(s))

    def run_steps(
        self,
        E_c: torch.Tensor,
        H_p: torch.Tensor,
        prompt_valid: torch.Tensor,
        is_masked: torch.Tensor,
        k_iters: int,
        embed_fn,
        decode_fn,
        grad_iters: int | None = None,
        s_init: torch.Tensor | None = None,
        h_init: torch.Tensor | None = None,
        return_all_h: bool = False,
    ):
        """Run k_iters contractive steps with confidence-gated anchor token feedback."""
        E_f = E_c.float()
        if k_iters <= 0:
            s0 = _unit_rms(self.proj_in(self.in_norm(E_f))) if s_init is None else s_init
            return s0, E_f, ([E_f] if return_all_h else None)

        e0, K_p, V_p = self.prepare_context(E_f, H_p)
        s = _unit_rms(e0) if s_init is None else s_init
        h_prev = h_init
        n_nograd = max(0, k_iters - grad_iters) if (grad_iters is not None and torch.is_grad_enabled()) else 0
        all_h = [] if return_all_h else None

        for it in range(1, k_iters + 1):
            draft_e = None
            if self.use_draft_fb and h_prev is not None:
                with torch.no_grad():
                    logits_prev = decode_fn(h_prev)
                    probs_prev = torch.softmax(logits_prev.float(), dim=-1)
                    conf_prev, pred_prev = probs_prev.max(dim=-1)
                    emb_prev = embed_fn(pred_prev).float()
                    w_m = ((conf_prev > 0.60).float() * conf_prev * is_masked.float()).unsqueeze(-1)
                draft_e = self.tok_proj(self.tok_norm(emb_prev)) * w_m

            ctx = torch.no_grad() if it <= n_nograd else contextlib.nullcontext()
            with ctx:
                s = self.step_once(s, e0, K_p, V_p, prompt_valid, draft_e=draft_e)
                h_cur = self.write_back(E_f, s)
            h_prev = h_cur
            if all_h is not None:
                all_h.append(h_cur)

        return s, h_prev, all_h


def build_canvas_mask_and_pos(
    prompt_valid: torch.Tensor,
    canvas_len: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build Shift-1 Causal-Prompt + Bidirectional-Canvas 4D additive mask & left-pad-invariant RoPE pos_ids."""
    B, P = prompt_valid.shape
    M = canvas_len
    L = P + M
    dev = prompt_valid.device

    valid = torch.cat([prompt_valid, torch.ones((B, M), dtype=torch.bool, device=dev)], dim=1)
    pos_ids = (valid.long().cumsum(dim=1) - 1).clamp(min=0)

    base = torch.tril(torch.ones((L, L), dtype=torch.bool, device=dev))
    base[P - 1 :, :] = True  # Canvas anchor P-1 and all canvas slots attend bidirectionally to prompt+canvas
    allow = base[None, None, :, :] & valid[:, None, None, :]
    eye = torch.eye(L, dtype=torch.bool, device=dev)[None, None, :, :]
    allow = allow | eye  # Prevent all-masked rows on left-pad queries -> zero NaNs

    zero = torch.zeros((), dtype=dtype, device=dev)
    neg = torch.full((), -1e4, dtype=dtype, device=dev)
    mask4d = torch.where(allow, zero, neg)
    return mask4d, pos_ids


class QwenTextCanvas(nn.Module):
    """Qwen3-0.6B Bidirectional Shift-1 Diffusion Backbone + TextContractiveCore."""

    def __init__(
        self,
        model_or_name: str | nn.Module = "Qwen/Qwen3-0.6B",
        d_canvas: int = 512,
        heads: int = 8,
        n_core: int = 2,
        use_lora: bool = True,
        lora_r: int = 32,
        lora_path: str | None = None,
        use_maxpool: bool = True,
        use_gate: bool = True,
        use_active_read: bool = True,
        use_draft_fb: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        if isinstance(model_or_name, str):
            from transformers import AutoModelForCausalLM
            self.backbone = AutoModelForCausalLM.from_pretrained(model_or_name, dtype=dtype)
        else:
            self.backbone = model_or_name

        for p in self.backbone.parameters():
            p.requires_grad_(False)

        base = self._qwen_base()
        cfg = base.config
        self.d_llm = int(cfg.hidden_size)
        self.vocab_size = int(cfg.vocab_size)
        if self.vocab_size >= 151936:
            self.pad_token_id = DEFAULT_PAD_ID
            self.eos_token_id = DEFAULT_EOS_ID
            self.mask_token_id = DEFAULT_MASK_ID
            self.valid_vocab_limit = DEFAULT_MASK_ID
        else:
            # Tiny synthetic vocab fallback for fast unit tests
            self.pad_token_id = self.vocab_size - 3
            self.eos_token_id = self.vocab_size - 2
            self.mask_token_id = self.vocab_size - 1
            self.valid_vocab_limit = self.vocab_size - 1

        if use_lora:
            from peft import LoraConfig, PeftModel, get_peft_model
            if lora_path and os.path.exists(lora_path):
                self.backbone = PeftModel.from_pretrained(self.backbone, lora_path, is_trainable=False)
            else:
                lcfg = LoraConfig(
                    r=lora_r,
                    lora_alpha=2 * lora_r,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    lora_dropout=0.05,
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                self.backbone = get_peft_model(self.backbone, lcfg)

        # Learnable [MASK] input embedding (keeps embed_tokens & tied lm_head frozen!)
        with torch.no_grad():
            emb_w = self._qwen_base().model.embed_tokens.weight[: self.valid_vocab_limit].float()
            mean_e = emb_w.mean(dim=0).view(1, 1, self.d_llm).clone()
        self.mask_emb = nn.Parameter(mean_e)

        self.core = TextContractiveCore(
            d_llm=self.d_llm,
            d_canvas=d_canvas,
            heads=heads,
            n_core=n_core,
            use_maxpool=use_maxpool,
            use_gate=use_gate,
            use_active_read=use_active_read,
            use_draft_fb=use_draft_fb,
        )

        first_p = next(self.backbone.parameters(), None)
        if first_p is not None:
            dev = first_p.device
            self.mask_emb.data = self.mask_emb.data.to(device=dev, dtype=torch.float32)
            self.core.to(device=dev, dtype=torch.float32)

    def _qwen_base(self):
        if hasattr(self.backbone, "get_base_model"):
            try:
                return self.backbone.get_base_model()
            except Exception:
                pass
        if hasattr(self.backbone, "base_model") and hasattr(self.backbone.base_model, "model"):
            return self.backbone.base_model.model
        return self.backbone

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        return self._qwen_base().model.embed_tokens(ids)

    def decode_logits(self, u_c: torch.Tensor) -> torch.Tensor:
        """Project post-norm canvas states directly through frozen lm_head."""
        base = self._qwen_base()
        w_dtype = base.lm_head.weight.dtype
        logits = base.lm_head(u_c.to(w_dtype))
        if self.valid_vocab_limit < logits.shape[-1]:
            logits = logits.clone()
            logits[..., self.valid_vocab_limit :] = -1e4
        return logits

    def encode_backbone(
        self,
        prompt_ids: torch.Tensor,
        prompt_valid: torch.Tensor,
        canvas_ids: torch.Tensor,
        use_ckpt: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one Shift-1 Causal-Prompt + Bidirectional-Canvas pass through Qwen3 (post-norm)."""
        base = self._qwen_base()
        B, P = prompt_ids.shape
        M = canvas_ids.shape[1]
        seq = torch.cat([prompt_ids, canvas_ids], dim=1)

        raw_emb = base.model.embed_tokens(seq)
        is_m = (seq == self.mask_token_id).unsqueeze(-1)
        h = torch.where(is_m, self.mask_emb.to(raw_emb.dtype), raw_emb)

        mask4d, pos_ids = build_canvas_mask_and_pos(prompt_valid, M, h.dtype)
        pos_emb = base.model.rotary_emb(h, pos_ids)

        for layer in base.model.layers:
            if use_ckpt and self.training and torch.is_grad_enabled():
                h_in = h if h.requires_grad else h.detach().requires_grad_(True)
                h = checkpoint(
                    lambda x, lyr=layer: lyr(
                        x, attention_mask=mask4d, position_embeddings=pos_emb,
                        position_ids=pos_ids, use_cache=False,
                    ),
                    h_in,
                    use_reentrant=False,
                )
            else:
                h = layer(
                    h, attention_mask=mask4d, position_embeddings=pos_emb,
                    position_ids=pos_ids, use_cache=False,
                )

        H_p = base.model.norm(h[:, :P, :])
        U_c = base.model.norm(h[:, P - 1 : P + M - 1, :])
        return H_p, U_c

    def canvas_state_dict(self) -> dict[str, torch.Tensor]:
        sd = {"mask_emb": self.mask_emb.detach().cpu()}
        for k, v in self.core.state_dict().items():
            sd[f"core.{k}"] = v.detach().cpu()
        return sd

    def load_canvas_state_dict(self, sd: dict[str, torch.Tensor]):
        self.mask_emb.data.copy_(sd["mask_emb"].to(device=self.mask_emb.device, dtype=self.mask_emb.dtype))
        core_sd = {k[len("core.") :]: v for k, v in sd.items() if k.startswith("core.")}
        self.core.load_state_dict(core_sd)

    @torch.no_grad()
    def _predict_canvas(
        self,
        prompt_ids: torch.Tensor,
        prompt_valid: torch.Tensor,
        canvas: torch.Tensor,
        cur_masked: torch.Tensor,
        K: int,
        temperature: float,
        use_amp: bool,
        amp_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, M = canvas.shape
        dev = canvas.device
        with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
            H_p, U_c = self.encode_backbone(prompt_ids, prompt_valid, canvas, use_ckpt=False)
            if K <= 0:
                h_c = U_c
            else:
                _, h_c, _ = self.core.run_steps(
                    U_c, H_p, prompt_valid, cur_masked, k_iters=K,
                    embed_fn=self.embed_tokens, decode_fn=self.decode_logits,
                )
            logits = self.decode_logits(h_c).float()

        if temperature > 1e-4:
            probs = torch.softmax(logits / temperature, dim=-1)
            pred = torch.multinomial(probs.view(-1, probs.shape[-1]), 1).view(B, M)
            conf = probs.gather(-1, pred.unsqueeze(-1)).squeeze(-1)
        else:
            probs = torch.softmax(logits, dim=-1)
            conf, pred = probs.max(dim=-1)
        return conf, pred

    @torch.no_grad()
    def generate_from_canvas(
        self,
        prompt_ids: torch.Tensor,
        prompt_valid: torch.Tensor,
        canvas_len: int = 128,
        T: int = 8,
        K: int = 4,
        init_canvas: torch.Tensor | None = None,
        clamp_mask: torch.Tensor | None = None,
        temperature: float = 0.0,
        pos_tie_bias: float = 0.02,
        return_frames: bool = False,
        use_amp: bool = False,
        amp_dtype: torch.dtype = torch.bfloat16,
        decode_mode: str = "block_resc",
        block_size: int = 16,
        steps_per_block: int = 8,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Iteratively sharpen a [MASK] canvas via global_sc, block_sc, or block_resc."""
        B = prompt_ids.shape[0]
        dev = prompt_ids.device
        M = canvas_len

        if init_canvas is None:
            canvas = torch.full((B, M), self.mask_token_id, dtype=torch.long, device=dev)
        else:
            canvas = init_canvas.clone().to(dev)
        if clamp_mask is None:
            clamp_mask = canvas != self.mask_token_id
        else:
            clamp_mask = clamp_mask.bool().to(dev)

        free_mask = ~clamp_mask
        pos_norm = torch.arange(M, device=dev, dtype=torch.float32) / max(M, 1)
        frames = [canvas.clone().cpu()] if return_frames else []

        if decode_mode == "global_sc":
            n_free = free_mask.sum(dim=1)
            for step_t in range(1, T + 1):
                cur_masked = (canvas == self.mask_token_id) & free_mask
                if not cur_masked.any():
                    if return_frames:
                        frames.append(canvas.clone().cpu())
                    continue
                conf, pred = self._predict_canvas(
                    prompt_ids, prompt_valid, canvas, cur_masked, K, temperature, use_amp, amp_dtype
                )
                frac_rem = 0.0 if step_t == T else math.cos(0.5 * math.pi * step_t / T)
                score = conf - pos_tie_bias * pos_norm.unsqueeze(0)
                score = score.masked_fill(~cur_masked, -1e9)

                new_canvas = canvas.clone()
                for b in range(B):
                    n_cur = int(cur_masked[b].sum().item())
                    if n_cur == 0:
                        continue
                    target_rem = 0 if step_t == T else int(round(int(n_free[b].item()) * frac_rem))
                    k_pick = max(1, n_cur - target_rem) if step_t < T else n_cur
                    k_pick = min(k_pick, n_cur)
                    top_idx = torch.topk(score[b], k=k_pick, dim=0).indices
                    new_canvas[b, top_idx] = pred[b, top_idx]
                canvas = new_canvas
                if return_frames:
                    frames.append(canvas.clone().cpu())
            return canvas, frames

        if decode_mode not in ("block_sc", "block_resc"):
            raise ValueError(f"Unknown decode_mode: {decode_mode!r}")

        # Semi-AR Block Diffusion (`block_sc`) + optional Reversible Collision Repair (`block_resc`)
        commit_conf = torch.ones((B, M), dtype=torch.float32, device=dev)
        last_clamp_content = torch.full((B,), -1, dtype=torch.long, device=dev)
        for b in range(B):
            cc = torch.nonzero(clamp_mask[b] & (canvas[b] != self.eos_token_id), as_tuple=False)
            if cc.numel() > 0:
                last_clamp_content[b] = int(cc[-1].item())

        for b_start in range(0, M, block_size):
            b_end = min(M, b_start + block_size)

            # Early-stop rows that already committed EOS before this block & have no clamped content ahead
            for b in range(B):
                if b_start > int(last_clamp_content[b].item()) and b_start > 0:
                    if (canvas[b, :b_start] == self.eos_token_id).any():
                        rem_free = (canvas[b, b_start:] == self.mask_token_id) & free_mask[b, b_start:]
                        canvas[b, b_start:][rem_free] = self.eos_token_id

            blk_free_init = (canvas[:, b_start:b_end] == self.mask_token_id) & free_mask[:, b_start:b_end]
            if not blk_free_init.any():
                continue
            n_blk_free = blk_free_init.sum(dim=1)  # [B]

            for s_blk in range(1, steps_per_block + 1):
                cur_masked = (canvas == self.mask_token_id) & free_mask
                blk_masked = cur_masked[:, b_start:b_end]
                if not blk_masked.any():
                    break
                conf, pred = self._predict_canvas(
                    prompt_ids, prompt_valid, canvas, cur_masked, K, temperature, use_amp, amp_dtype
                )
                frac_rem = 0.0 if s_blk == steps_per_block else math.cos(0.5 * math.pi * s_blk / steps_per_block)
                # Deprioritize premature EOS until remaining words resolve or EOS is very confident
                eff_conf = conf
                if s_blk < steps_per_block:
                    premature_eos = (pred == self.eos_token_id) & (conf < 0.92)
                    eff_conf = torch.where(premature_eos, conf - 0.50, conf)
                score = eff_conf - pos_tie_bias * pos_norm.unsqueeze(0)

                new_canvas = canvas.clone()
                for b in range(B):
                    n_cur = int(blk_masked[b].sum().item())
                    if n_cur == 0:
                        continue
                    target_rem = 0 if s_blk == steps_per_block else int(round(int(n_blk_free[b].item()) * frac_rem))
                    k_pick = max(1, n_cur - target_rem) if s_blk < steps_per_block else n_cur
                    k_pick = min(k_pick, n_cur)
                    sc_b = score[b, b_start:b_end].masked_fill(~blk_masked[b], -1e9)
                    top_rel = torch.topk(sc_b, k=k_pick, dim=0).indices
                    top_abs = top_rel + b_start
                    new_canvas[b, top_abs] = pred[b, top_abs]
                    commit_conf[b, top_abs] = conf[b, top_abs]
                canvas = new_canvas

            if decode_mode == "block_resc":
                # Reversible collision & low-confidence repair within [b_start : b_end]
                max_repair = max(1, block_size // 2)
                for _ in range(2):
                    suspect = torch.zeros((B, M), dtype=torch.bool, device=dev)
                    for b in range(B):
                        cand_idx = []
                        for pos in range(b_start, b_end):
                            if not bool(free_mask[b, pos].item()):
                                continue
                            tok_v = int(canvas[b, pos].item())
                            if tok_v == self.eos_token_id:
                                continue
                            is_dup = pos > 0 and tok_v == int(canvas[b, pos - 1].item())
                            cc_v = float(commit_conf[b, pos].item())
                            if is_dup or cc_v < 0.55:
                                # Prioritize duplicate stutters first, then lowest commit confidence
                                prio = (-1.0 if is_dup else 0.0) + cc_v
                                cand_idx.append((prio, pos))
                        if cand_idx:
                            cand_idx.sort(key=lambda x: x[0])
                            for _, pos in cand_idx[:max_repair]:
                                suspect[b, pos] = True
                    if not suspect.any():
                        break
                    # Re-mask suspect slots to MASK_ID so Shift-1 bidirectional attn cannot self-copy
                    canvas = torch.where(suspect, torch.full_like(canvas, self.mask_token_id), canvas)
                    for r_step in range(2):
                        cur_masked = (canvas == self.mask_token_id) & free_mask
                        blk_m = cur_masked[:, b_start:b_end]
                        if not blk_m.any():
                            break
                        conf, pred = self._predict_canvas(
                            prompt_ids, prompt_valid, canvas, cur_masked, K, temperature, use_amp, amp_dtype
                        )
                        new_canvas = canvas.clone()
                        for b in range(B):
                            n_cur = int(blk_m[b].sum().item())
                            if n_cur == 0:
                                continue
                            k_pick = max(1, (n_cur + 1) // 2) if r_step == 0 else n_cur
                            sc_b = (conf[b, b_start:b_end] - pos_tie_bias * pos_norm[b_start:b_end]).masked_fill(~blk_m[b], -1e9)
                            top_abs = torch.topk(sc_b, k=min(k_pick, n_cur), dim=0).indices + b_start
                            new_canvas[b, top_abs] = pred[b, top_abs]
                            commit_conf[b, top_abs] = conf[b, top_abs]
                        canvas = new_canvas

            if return_frames:
                frames.append(canvas.clone().cpu())

        return canvas, frames


# ----------------------------------------------------------------------------- batching & loss
def collate_canvas_batch(
    rows: list[dict],
    tok,
    canvas_len: int,
    pad_id: int,
    eos_id: int,
    max_prompt_len: int = 256,
    dev: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Left-pad prompts and build fixed-length target canvas padded with EOS_TOKEN_ID."""
    p_list, t_list, t_lens = [], [], []
    for r in rows:
        p = tok.encode(r["prompt"], add_special_tokens=False)
        if len(p) > max_prompt_len:
            p = p[-max_prompt_len:]
        if not p:
            p = [eos_id]
        t = tok.encode(r["target"], add_special_tokens=False)[: canvas_len - 1]
        p_list.append(p)
        t_list.append(t)
        t_lens.append(len(t))

    B = len(rows)
    P = max(len(p) for p in p_list)
    prompt_ids = torch.full((B, P), pad_id, dtype=torch.long)
    prompt_valid = torch.zeros((B, P), dtype=torch.bool)
    target_canvas = torch.full((B, canvas_len), eos_id, dtype=torch.long)
    target_lens = torch.tensor(t_lens, dtype=torch.long)

    for i, (p, t) in enumerate(zip(p_list, t_list)):
        lp = len(p)
        prompt_ids[i, P - lp :] = torch.tensor(p, dtype=torch.long)
        prompt_valid[i, P - lp :] = True
        if t:
            target_canvas[i, : len(t)] = torch.tensor(t, dtype=torch.long)

    return prompt_ids.to(dev), prompt_valid.to(dev), target_canvas.to(dev), target_lens.to(dev)


def sample_diffusion_masks(
    target_lens: torch.Tensor,
    canvas_len: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample 30% full mask, 20% contiguous FIM span mask, 50% random mask + tail EOS downweight."""
    B = target_lens.shape[0]
    M = canvas_len
    is_masked = torch.zeros((B, M), dtype=torch.bool, device=dev)
    slot_w = torch.full((B, M), 0.1, dtype=torch.float32, device=dev)

    for i in range(B):
        ly = int(target_lens[i].item())
        hi_w = min(ly + 2, M)
        slot_w[i, :hi_w] = 1.0
        u = random.random()
        if u < 0.30:
            is_masked[i, :] = True
        elif u < 0.50 and ly >= 6:
            # Contiguous middle span mask (Clamp & Inpaint / FIM)
            span_len = random.randint(max(2, ly // 4), max(3, int(ly * 0.75)))
            start = random.randint(1, max(1, ly - span_len))
            end = min(ly, start + span_len)
            is_masked[i, start:end] = True
            if hi_w < M and random.random() < 0.5:
                is_masked[i, hi_w:] = True
        else:
            p_m = random.uniform(0.15, 0.95)
            m_row = torch.rand(M, device=dev) < p_m
            if int(m_row[: max(ly, 2)].sum().item()) < 2:
                m_row[: min(2, M)] = True
            is_masked[i] = m_row
    return is_masked, slot_w


def weighted_masked_ce(
    logits: torch.Tensor,
    target: torch.Tensor,
    is_masked: torch.Tensor,
    slot_w: torch.Tensor,
) -> torch.Tensor:
    B, M, V = logits.shape
    ce = F.cross_entropy(logits.float().reshape(B * M, V), target.reshape(B * M), reduction="none").view(B, M)
    w = is_masked.float() * slot_w
    return (ce * w).sum() / w.sum().clamp_min(1.0)


def text_cpet_step(
    model: QwenTextCanvas,
    prompt_ids: torch.Tensor,
    prompt_valid: torch.Tensor,
    target_canvas: torch.Tensor,
    target_lens: torch.Tensor,
    fp_weight: float = 0.0,
    use_ckpt: bool = False,
) -> tuple[torch.Tensor, dict]:
    """One decoupled 3-stage training step (K=0 LoRA + K=k1/k2 post-norm TextContractiveCore)."""
    dev = prompt_ids.device
    B, M = target_canvas.shape
    is_masked, slot_w = sample_diffusion_masks(target_lens, M, dev)
    # 10% corrupted-draft token flips on unmasked content slots (teaches draft error correction)
    pos_i = torch.arange(M, device=dev).unsqueeze(0)
    flipped = (~is_masked) & (pos_i < target_lens.unsqueeze(1)) & (torch.rand((B, M), device=dev) < 0.10)
    rnd_tok = torch.randint(0, model.valid_vocab_limit, (B, M), device=dev)
    canvas_in = torch.where(
        is_masked,
        torch.full_like(target_canvas, model.mask_token_id),
        torch.where(flipped, rnd_tok, target_canvas),
    )
    sup_mask = is_masked | flipped

    H_p, U_c = model.encode_backbone(prompt_ids, prompt_valid, canvas_in, use_ckpt=use_ckpt)
    logits_0 = model.decode_logits(U_c)
    loss_0 = weighted_masked_ce(logits_0, target_canvas, is_masked, slot_w)

    # Detach backbone outputs so TextContractiveCore cleanly learns multi-step joint refinement
    U_det = U_c.detach()
    H_det = H_p.detach()
    k1 = random.choice([1, 2, 3])
    s1, h1, _ = model.core.run_steps(
        U_det, H_det, prompt_valid, sup_mask, k_iters=k1, grad_iters=min(k1, 2),
        embed_fn=model.embed_tokens, decode_fn=model.decode_logits,
    )
    logits_1 = model.decode_logits(h1)
    loss_1 = weighted_masked_ce(logits_1, target_canvas, sup_mask, slot_w)

    s1_det = s1.detach()
    h1_det = h1.detach()
    s2, h2, _ = model.core.run_steps(
        U_det, H_det, prompt_valid, sup_mask, k_iters=2, grad_iters=2,
        embed_fn=model.embed_tokens, decode_fn=model.decode_logits,
        s_init=s1_det, h_init=h1_det,
    )
    logits_2 = model.decode_logits(h2)
    loss_2 = weighted_masked_ce(logits_2, target_canvas, sup_mask, slot_w)

    if fp_weight > 0.0:
        with torch.no_grad():
            correct1 = (logits_1.detach().argmax(dim=-1) == target_canvas) & sup_mask
        fp_loss = ((s2.float() - s1_det.float()).pow(2).mean(dim=-1) * correct1.float()).sum() / correct1.float().sum().clamp_min(1.0)
    else:
        fp_loss = torch.zeros((), device=dev)

    loss = 0.25 * loss_0 + 0.35 * loss_1 + 0.40 * loss_2 + fp_weight * fp_loss
    metrics = {
        "l0": float(loss_0.detach()),
        "l1": float(loss_1.detach()),
        "l2": float(loss_2.detach()),
        "fp": float(fp_loss.detach()),
    }
    return loss, metrics


# ----------------------------------------------------------------------------- template & decoding helpers
def parse_inpaint_template(template: str, tok, canvas_len: int, mask_id: int, eos_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Parse text with `<MASK:N>` placeholders into (init_canvas [1, M], clamp_mask [1, M])."""
    ids: list[int] = []
    clamped: list[bool] = []
    pat = re.compile(r"<MASK:(\d+)>")
    pos = 0
    for m in pat.finditer(template):
        lit = template[pos : m.start()]
        if lit:
            t = tok.encode(lit, add_special_tokens=False)
            ids.extend(t)
            clamped.extend([True] * len(t))
        n_m = int(m.group(1))
        ids.extend([mask_id] * n_m)
        clamped.extend([False] * n_m)
        pos = m.end()
    tail = template[pos:]
    if tail:
        t = tok.encode(tail, add_special_tokens=False)
        ids.extend(t)
        clamped.extend([True] * len(t))
        # Clamp EOS immediately after explicit suffix
        if len(ids) < canvas_len:
            ids.append(eos_id)
            clamped.append(True)

    ids = ids[:canvas_len]
    clamped = clamped[:canvas_len]
    # Pad remainder with EOS (clamped if suffix given, else masked)
    pad_tok = eos_id if tail else mask_id
    pad_cl = bool(tail)
    while len(ids) < canvas_len:
        ids.append(pad_tok)
        clamped.append(pad_cl)

    return torch.tensor([ids], dtype=torch.long), torch.tensor([clamped], dtype=torch.bool)


def decode_canvas_tokens(token_ids: list[int], tok, mask_id: int, eos_id: int, keep_masks: bool = False) -> str:
    if not keep_masks:
        out = []
        for tid in token_ids:
            if tid == eos_id:
                break
            if tid != mask_id:
                out.append(tid)
        return tok.decode(out, skip_special_tokens=True).strip()

    # Preserve [MASK] visual runs for step-by-step sharpening display
    parts = []
    buf = []
    n_mask = 0

    def _flush():
        nonlocal buf, n_mask
        if buf:
            parts.append(tok.decode(buf, skip_special_tokens=False))
            buf = []
        if n_mask > 0:
            parts.append(f"[MASK×{n_mask}]" if n_mask > 1 else "[MASK]")
            n_mask = 0

    # Strip trailing contiguous EOS runs for clean visualization
    end = len(token_ids)
    while end > 0 and token_ids[end - 1] == eos_id:
        end -= 1
    for tid in token_ids[:end]:
        if tid == mask_id:
            if buf:
                _flush()
            n_mask += 1
        elif tid == eos_id:
            _flush()
            parts.append("∎")
        else:
            if n_mask > 0:
                _flush()
            buf.append(tid)
    _flush()
    return "".join(parts)


# ----------------------------------------------------------------------------- save / load / CLI
def save_text_canvas(model: QwenTextCanvas, out_prefix: str, meta: dict):
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    torch.save(model.canvas_state_dict(), out_prefix + ".pt")
    if hasattr(model.backbone, "save_pretrained"):
        model.backbone.save_pretrained(out_prefix + "_lora")
    json.dump(meta, open(out_prefix + ".json", "w", encoding="utf-8"), indent=1)


def load_text_canvas(ckpt_prefix: str, dev: torch.device) -> tuple[QwenTextCanvas, dict, torch.dtype, bool]:
    meta = json.load(open(ckpt_prefix + ".json", encoding="utf-8"))
    bf16_ok = dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    use_amp = dev.type == "cuda"
    backbone_dtype = amp_dtype if dev.type == "cuda" else torch.float32

    lora_dir = ckpt_prefix + "_lora"
    model = QwenTextCanvas(
        model_or_name=meta.get("model_name", "Qwen/Qwen3-0.6B"),
        d_canvas=meta.get("d_canvas", 512),
        heads=meta.get("heads", 8),
        n_core=meta.get("n_core", 2),
        use_lora=os.path.exists(lora_dir),
        lora_r=meta.get("lora_r", 32),
        lora_path=lora_dir if os.path.exists(lora_dir) else None,
        use_maxpool=meta.get("use_maxpool", True),
        use_gate=meta.get("use_gate", True),
        use_active_read=meta.get("use_active_read", True),
        use_draft_fb=meta.get("use_draft_fb", True),
        dtype=backbone_dtype,
    ).to(dev)
    sd = torch.load(ckpt_prefix + ".pt", map_location=dev, weights_only=True)
    model.load_canvas_state_dict(sd)
    model.eval()
    return model, meta, amp_dtype, use_amp


def cmd_prepare(args):
    from transformers import AutoTokenizer
    from data_text_canvas import prepare_text_canvas_dataset

    tok = AutoTokenizer.from_pretrained(args.model)
    prepare_text_canvas_dataset(args.data_dir, tok, seed=args.seed)
    sys.stdout.flush()
    os._exit(0)


def cmd_train(args):
    from transformers import AutoTokenizer
    from data_text_canvas import prepare_text_canvas_dataset

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    prepare_text_canvas_dataset(args.data_dir, tok, seed=42)
    train_rows = [json.loads(line) for line in open(os.path.join(args.data_dir, "train.jsonl"), encoding="utf-8")]
    print(f"Loaded {len(train_rows)} train rows from {args.data_dir}", flush=True)

    bf16_ok = dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    use_amp = dev.type == "cuda"
    use_scaler = use_amp and (amp_dtype == torch.float16)
    backbone_dtype = amp_dtype if dev.type == "cuda" else torch.float32

    model = QwenTextCanvas(
        model_or_name=args.model,
        d_canvas=args.d_canvas,
        heads=args.heads,
        n_core=args.n_core,
        use_lora=True,
        lora_r=args.lora_r,
        use_maxpool=args.use_maxpool,
        use_gate=args.use_gate,
        use_active_read=args.use_active_read,
        use_draft_fb=args.use_draft_fb,
        dtype=backbone_dtype,
    ).to(dev)

    lora_params = [p for p in model.backbone.parameters() if p.requires_grad]
    core_params = [model.mask_emb] + list(model.core.parameters())
    n_lora = sum(p.numel() for p in lora_params) / 1e6
    n_core = sum(p.numel() for p in core_params) / 1e6
    print(
        f"QwenTextCanvas on {dev} ({amp_dtype}, scaler={use_scaler}, ckpt={args.grad_ckpt}): "
        f"LoRA={n_lora:.2f}M, TextContractiveCore={n_core:.2f}M | "
        f"fp_w={args.fp_weight}, gate={args.use_gate}, draft_fb={args.use_draft_fb}, maxpool={args.use_maxpool}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.01},
            {"params": core_params, "lr": args.lr_core, "weight_decay": 0.02},
        ],
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    warm = min(200, max(1, args.steps // 10))

    def lr_scale(step_i: int) -> float:
        if step_i < warm:
            return (step_i + 1) / warm
        prog = (step_i - warm) / max(1, args.steps - warm)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def make_meta(step_now: int) -> dict:
        return {
            "model_name": args.model,
            "d_canvas": args.d_canvas,
            "heads": args.heads,
            "n_core": args.n_core,
            "lora_r": args.lora_r,
            "canvas_len": args.canvas_len,
            "use_maxpool": args.use_maxpool,
            "use_gate": args.use_gate,
            "use_active_read": args.use_active_read,
            "use_draft_fb": args.use_draft_fb,
            "fp_weight": args.fp_weight,
            "steps": step_now,
            "seed": args.seed,
        }

    model.train()
    hist = {"l0": [], "l1": [], "l2": [], "fp": []}
    t0 = time.time()
    log_every = 100 if args.steps >= 200 else 10

    for step in range(1, args.steps + 1):
        sc = lr_scale(step - 1)
        opt.param_groups[0]["lr"] = args.lr_lora * sc
        opt.param_groups[1]["lr"] = args.lr_core * sc

        opt.zero_grad(set_to_none=True)
        step_m = {"l0": 0.0, "l1": 0.0, "l2": 0.0, "fp": 0.0}
        for _ in range(args.grad_accum):
            batch_rows = [train_rows[random.randrange(len(train_rows))] for _ in range(args.bs)]
            p_ids, p_val, t_canv, t_lens = collate_canvas_batch(
                batch_rows, tok, args.canvas_len, model.pad_token_id, model.eos_token_id,
                max_prompt_len=args.max_prompt_len, dev=dev,
            )
            with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                loss, m = text_cpet_step(
                    model, p_ids, p_val, t_canv, t_lens,
                    fp_weight=args.fp_weight, use_ckpt=args.grad_ckpt,
                )
                loss = loss / args.grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            for k in step_m:
                step_m[k] += m[k] / args.grad_accum

        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(lora_params + core_params, 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(lora_params + core_params, 1.0)
            opt.step()

        for k in hist:
            hist[k].append(step_m[k])

        if step % log_every == 0 or step == args.steps or step == 50:
            el = time.time() - t0
            sps = step / max(el, 1e-6)
            eta = (args.steps - step) / max(sps, 1e-6) / 60.0
            w = min(20, len(hist["l0"]))
            l0_m = sum(hist["l0"][-w:]) / w
            l1_m = sum(hist["l1"][-w:]) / w
            l2_m = sum(hist["l2"][-w:]) / w
            fp_m = sum(hist["fp"][-w:]) / w
            vram = (torch.cuda.max_memory_allocated() / 1e9) if dev.type == "cuda" else 0.0
            print(
                f"step {step:5d}/{args.steps} l0={l0_m:.4f} l1={l1_m:.4f} l2={l2_m:.4f} "
                f"(Δ={l2_m - l0_m:+.4f}) fp={fp_m:.4f} | {sps:.2f} st/s vram={vram:.2f}GB eta {eta:.1f}m",
                flush=True,
            )

        if args.save_every and step % args.save_every == 0 and step < args.steps:
            save_text_canvas(model, args.out, make_meta(step))

    save_text_canvas(model, args.out, make_meta(args.steps))
    print(f"saved {args.out}.pt ({time.time() - t0:.1f}s)", flush=True)


@torch.no_grad()
def cmd_eval_ppl(args):
    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, meta, amp_dtype, use_amp = load_text_canvas(args.ckpt, dev)
    tok = AutoTokenizer.from_pretrained(meta.get("model_name", "Qwen/Qwen3-0.6B"))
    val_rows = [json.loads(line) for line in open(os.path.join(args.data_dir, "val.jsonl"), encoding="utf-8")]
    val_rows = val_rows[: args.max_val]
    canvas_len = meta.get("canvas_len", 128)
    ks = [int(x) for x in args.ks.split(",")]
    max_k = max(ks)

    results = {}
    for mask_mode, mask_p in (("t050", 0.50), ("t100", 1.00)):
        ce_sum = {k: 0.0 for k in ks}
        acc_sum = {k: 0.0 for k in ks}
        w_tot = 0.0
        n_tok_tot = 0.0

        rng_g = torch.Generator(device="cpu").manual_seed(999 if mask_mode == "t050" else 1001)
        for i0 in range(0, len(val_rows), args.bs):
            batch = val_rows[i0 : i0 + args.bs]
            p_ids, p_val, t_canv, t_lens = collate_canvas_batch(
                batch, tok, canvas_len, model.pad_token_id, model.eos_token_id, dev=dev
            )
            B, M = t_canv.shape
            if mask_p >= 1.0:
                is_masked = torch.ones((B, M), dtype=torch.bool, device=dev)
            else:
                is_masked = (torch.rand((B, M), generator=rng_g) < mask_p).to(dev)
                is_masked[:, 0] = True

            # Measure metrics on content + first stop token (< ly + 1)
            pos_i = torch.arange(M, device=dev).unsqueeze(0)
            content_m = is_masked & (pos_i < (t_lens.unsqueeze(1) + 1).clamp(max=M))
            c_in = torch.where(is_masked, torch.full_like(t_canv, model.mask_token_id), t_canv)

            with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                H_p, E_c = model.encode_backbone(p_ids, p_val, c_in, use_ckpt=False)
                all_h = {0: E_c.float()}
                if max_k > 0:
                    _, _, traj_h = model.core.run_steps(
                        E_c, H_p, p_val, is_masked, k_iters=max_k,
                        embed_fn=model.embed_tokens, decode_fn=model.decode_logits,
                        return_all_h=True,
                    )
                    for idx_k, hk in enumerate(traj_h, start=1):
                        if idx_k in ce_sum:
                            all_h[idx_k] = hk

                for k in ks:
                    logits = model.decode_logits(all_h[k]).float()
                    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), t_canv.reshape(-1), reduction="none").view(B, M)
                    pred = logits.argmax(dim=-1)
                    ce_sum[k] += float((ce * content_m.float()).sum().item())
                    acc_sum[k] += float(((pred == t_canv) & content_m).float().sum().item())

            w_tot += float(content_m.float().sum().item())
            n_tok_tot += float(content_m.sum().item())

        mode_res = {}
        line_parts = []
        for k in ks:
            ce_avg = ce_sum[k] / max(w_tot, 1.0)
            acc_avg = acc_sum[k] / max(n_tok_tot, 1.0)
            mode_res[str(k)] = {"ce": ce_avg, "ppl": math.exp(min(ce_avg, 20.0)), "tok_acc": acc_avg}
            line_parts.append(f"K={k}:{ce_avg:.4f}({acc_avg*100:.1f}%)")
        results[mask_mode] = mode_res
        print(f"[{mask_mode}] " + " | ".join(line_parts), flush=True)

    out_path = args.out or (args.ckpt + "_ppl.json")
    json.dump(results, open(out_path, "w", encoding="utf-8"), indent=1)
    print(f"wrote {out_path}", flush=True)


@torch.no_grad()
def cmd_generate(args):
    from transformers import AutoTokenizer
    from data_text_canvas import format_chatml

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, meta, amp_dtype, use_amp = load_text_canvas(args.ckpt, dev)
    tok = AutoTokenizer.from_pretrained(meta.get("model_name", "Qwen/Qwen3-0.6B"))
    canvas_len = args.canvas_len or meta.get("canvas_len", 128)

    prompt_str = format_chatml(args.prompt)
    p_ids = torch.tensor([tok.encode(prompt_str, add_special_tokens=False)], dtype=torch.long, device=dev)
    p_val = torch.ones_like(p_ids, dtype=torch.bool)

    init_canvas, clamp_mask = None, None
    if args.inpaint:
        init_canvas, clamp_mask = parse_inpaint_template(
            args.inpaint, tok, canvas_len, model.mask_token_id, model.eos_token_id
        )

    t0 = time.time()
    canvas, frames = model.generate_from_canvas(
        p_ids, p_val, canvas_len=canvas_len, T=args.T, K=args.K,
        init_canvas=init_canvas, clamp_mask=clamp_mask,
        temperature=args.temperature, return_frames=args.show_steps,
        use_amp=use_amp, amp_dtype=amp_dtype,
        decode_mode=args.decode_mode, block_size=args.block_size, steps_per_block=args.steps_per_block,
    )
    dt = time.time() - t0
    if args.show_steps:
        for step_i, fr in enumerate(frames):
            txt = decode_canvas_tokens(fr[0].tolist(), tok, model.mask_token_id, model.eos_token_id, keep_masks=True)
            print(f"\n--- Frame {step_i}/{len(frames)-1} ({args.decode_mode}, K={args.K}) ---\n{txt}")
    final_txt = decode_canvas_tokens(canvas[0].tolist(), tok, model.mask_token_id, model.eos_token_id, keep_masks=False)
    print(f"\n=== FINAL ({args.decode_mode}, T={args.T}, K={args.K}, {dt:.2f}s) ===\n{final_txt}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p_prep.add_argument("--data-dir", default="data_cache/text_canvas_mix")
    p_prep.add_argument("--seed", type=int, default=42)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p_tr.add_argument("--data-dir", default="data_cache/text_canvas_mix")
    p_tr.add_argument("--out", default="ckpt/text_canvas_main")
    p_tr.add_argument("--steps", type=int, default=5000)
    p_tr.add_argument("--bs", type=int, default=8)
    p_tr.add_argument("--grad-accum", type=int, default=2)
    p_tr.add_argument("--canvas-len", type=int, default=128)
    p_tr.add_argument("--max-prompt-len", type=int, default=256)
    p_tr.add_argument("--d-canvas", type=int, default=512)
    p_tr.add_argument("--heads", type=int, default=8)
    p_tr.add_argument("--n-core", type=int, default=2)
    p_tr.add_argument("--lora-r", type=int, default=32)
    p_tr.add_argument("--lr-lora", type=float, default=2e-4)
    p_tr.add_argument("--lr-core", type=float, default=5e-4)
    p_tr.add_argument("--fp-weight", type=float, default=0.0)
    p_tr.add_argument("--no-maxpool", dest="use_maxpool", action="store_false", default=True)
    p_tr.add_argument("--no-gate", dest="use_gate", action="store_false", default=True)
    p_tr.add_argument("--no-active-read", dest="use_active_read", action="store_false", default=True)
    p_tr.add_argument("--no-draft-fb", dest="use_draft_fb", action="store_false", default=True)
    p_tr.add_argument("--grad-ckpt", action="store_true", default=False)
    p_tr.add_argument("--save-every", type=int, default=2500)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--cpu", action="store_true")

    p_ev = sub.add_parser("eval_ppl")
    p_ev.add_argument("--ckpt", required=True)
    p_ev.add_argument("--data-dir", default="data_cache/text_canvas_mix")
    p_ev.add_argument("--ks", default="0,1,2,4,8,12,16")
    p_ev.add_argument("--bs", type=int, default=8)
    p_ev.add_argument("--max-val", type=int, default=300)
    p_ev.add_argument("--out", default=None)
    p_ev.add_argument("--cpu", action="store_true")

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--ckpt", required=True)
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--inpaint", default=None, help="Template with <MASK:N> spans")
    p_gen.add_argument("--canvas-len", type=int, default=None)
    p_gen.add_argument("--T", type=int, default=32)
    p_gen.add_argument("--K", type=int, default=4)
    p_gen.add_argument("--decode-mode", choices=["global_sc", "block_sc", "block_resc"], default="block_resc")
    p_gen.add_argument("--block-size", type=int, default=16)
    p_gen.add_argument("--steps-per-block", type=int, default=8)
    p_gen.add_argument("--temperature", type=float, default=0.0)
    p_gen.add_argument("--show-steps", action="store_true")
    p_gen.add_argument("--cpu", action="store_true")

    args = ap.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "eval_ppl":
        cmd_eval_ppl(args)
    elif args.cmd == "generate":
        cmd_generate(args)
