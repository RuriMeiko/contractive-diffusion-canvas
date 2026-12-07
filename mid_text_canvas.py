"""MidLayerQwenTextCanvas: Mid-Backbone (Layer 14) Contractive Diffusion Text Canvas + Clean-Canvas JEPA.

Splits Qwen/Qwen3-0.6B (28 layers) at `split_layer=14`:
  1. `encode_lower`: runs embeddings + layers `0..13` ONCE under the Shift-1 Causal-Prompt +
     Bidirectional-Canvas 4D mask, yielding `H_low_p` and `H_low_c`.
  2. `MidLayerTextContractiveCore` (~12M params): runs `k = 1..K` contractive steps at Layer 14 with
     Active Prompt Re-Read on `H_low_p`, Confidence-Gated Mid-Layer Draft Feedback (via a lightweight
     mid-layer draft projection into frozen `lm_head`), Dual 1D-RoPE Attention + Kernel-5 Max-Pool,
     and Hypersphere Convex Gate, injecting scale-matched
     `H_mid_c^(K) = H_low_c + out_scale * h_rms * w_out(norm_w(s^(K)))`.
     When `K=0`, `H_mid_c^(0) = H_low_c` (pure lower->upper pass without the canvas loop).
  3. `encode_upper`: runs layers `14..27` + `base.model.norm` + `lm_head` ONCE on `[H_low_p, H_mid_c^(K)]`
     under the same 4D mask.
  4. Clean-Canvas Latent JEPA (`--jepa-weight 0.15`): aligns `jepa_proj(s^(k))` progressively to
     `RMSNorm(H_clean_14_c)` (computed via `encode_lower` on unmasked target tokens under `no_grad`).
  5. 2-Phase Anti-Shortcut Curriculum: Phase 1 freezes upper-layer LoRA (`layers 14..27`) while training
     lower LoRA + core + JEPA; Phase 2 unfreezes all LoRA + core jointly.

Commands:
  python mid_text_canvas.py train      --data-dir /content/data/text_canvas --out /content/ckpt/mid_tc_main
  python mid_text_canvas.py eval_ppl   --ckpt /content/ckpt/mid_tc_main --data-dir /content/data/text_canvas
  python mid_text_canvas.py eval_bench --arch mid --ckpt /content/ckpt/mid_tc_main --data-dir /content/data/text_canvas
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import re
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from canvas_v2 import RMSNorm
from data_text_canvas import (
    _len_ok,
    clean_gsm8k_answer,
    extract_gsm8k_num,
    format_chatml,
    prepare_text_canvas_dataset,
)
from eval_text_canvas import (
    _batch_prompts,
    _norm_num,
    _prepare_mbpp_inpaint_cases,
    _run_python_tests,
)
from text_canvas import (
    DEFAULT_EOS_ID,
    DEFAULT_MASK_ID,
    DEFAULT_PAD_ID,
    CanvasTextBlock,
    _unit_rms,
    build_canvas_mask_and_pos,
    collate_canvas_batch,
    decode_canvas_tokens,
    load_text_canvas,
    parse_inpaint_template,
    sample_diffusion_masks,
)


# ----------------------------------------------------------------------------- Mid-Layer Core
class MidLayerTextContractiveCore(nn.Module):
    """Layer-14 per-slot contractive canvas refiner with Active Prompt Re-Read,
    Confidence-Gated Mid-Layer Draft Feedback, and Clean-Canvas Latent JEPA projector."""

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

        # Initial canvas projection from Layer-14 hidden states
        self.in_norm = RMSNorm(d_llm)
        self.proj_in = nn.Linear(d_llm, d_canvas, bias=False)

        # Active prompt KV cross-attention on H_low_p
        self.p_norm = RMSNorm(d_llm)
        self.read_k = nn.Linear(d_llm, d_canvas, bias=False)
        self.read_v = nn.Linear(d_llm, d_canvas, bias=False)
        self.read_q_norm = RMSNorm(d_canvas)
        self.read_q = nn.Linear(d_canvas, d_canvas, bias=False)
        self.read_out = nn.Linear(d_canvas, d_canvas, bias=False)

        # Lightweight mid-layer draft projection -> frozen lm_head + token embedding feedback
        self.draft_norm = RMSNorm(d_canvas)
        self.draft_to_emb = nn.Linear(d_canvas, d_llm, bias=False)
        nn.init.normal_(self.draft_to_emb.weight, std=1.0 / math.sqrt(d_canvas))

        self.tok_norm = RMSNorm(d_llm)
        self.tok_proj = nn.Linear(d_llm, d_canvas, bias=False)
        nn.init.normal_(self.tok_proj.weight, std=0.02)

        # Contractive core blocks + hypersphere convex gate
        self.norm_s = RMSNorm(d_canvas)
        self.norm_c = RMSNorm(d_canvas)
        self.norm_e = RMSNorm(d_canvas)
        self.norm_out = RMSNorm(d_canvas)
        self.core_in = nn.Linear(d_canvas, d_canvas, bias=False)
        self.blocks = nn.ModuleList(
            [CanvasTextBlock(d_canvas, heads, use_maxpool=use_maxpool) for _ in range(n_core)]
        )
        self.gate_proj = nn.Linear(3 * d_canvas, d_canvas, bias=True)
        nn.init.constant_(self.gate_proj.bias, -1.0)

        # Scale-matched Layer-14 residual injection (unit-RMS output scaled by H_low_c RMS)
        self.norm_w = RMSNorm(d_canvas)
        self.w_out = nn.Linear(d_canvas, d_llm, bias=False)
        nn.init.normal_(self.w_out.weight, std=1.0 / math.sqrt(d_canvas))
        self.out_scale = nn.Parameter(torch.tensor(0.25))

        # Clean-Canvas Latent JEPA predictor head: s^(k) -> RMSNorm(H_clean_14_c)
        self.jepa_proj = nn.Sequential(
            RMSNorm(d_canvas),
            nn.Linear(d_canvas, d_canvas, bias=False),
            nn.SiLU(),
            nn.Linear(d_canvas, d_llm, bias=False),
        )

    def prepare_context(self, H_low_c: torch.Tensor, H_low_p: torch.Tensor):
        e0 = self.proj_in(self.in_norm(H_low_c.float()))
        if self.use_active_read:
            hp = self.p_norm(H_low_p.float())
            B, P, _ = hp.shape
            K_p = self.read_k(hp).view(B, P, self.heads, self.hd).transpose(1, 2)
            V_p = self.read_v(hp).view(B, P, self.heads, self.hd).transpose(1, 2)
        else:
            K_p, V_p = None, None
        return e0, K_p, V_p

    def active_read(
        self,
        s: torch.Tensor,
        K_p: torch.Tensor,
        V_p: torch.Tensor,
        prompt_valid: torch.Tensor,
    ) -> torch.Tensor:
        B, M, _ = s.shape
        q = self.read_q(self.read_q_norm(s)).view(B, M, self.heads, self.hd).transpose(1, 2)
        has_p = prompt_valid.any(dim=1)[:, None, None, None]
        scores = torch.matmul(q, K_p.transpose(-2, -1)) / math.sqrt(self.hd)
        scores = scores.masked_fill(~prompt_valid[:, None, None, :], -1e4)
        attn = torch.softmax(scores.float(), dim=-1)
        attn = torch.where(has_p, attn, torch.zeros_like(attn))
        ctx = torch.matmul(attn, V_p).transpose(1, 2).reshape(B, M, self.d_canvas)
        return self.read_out(ctx)

    def draft_hidden(self, s: torch.Tensor) -> torch.Tensor:
        return self.draft_to_emb(self.draft_norm(s))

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

    def write_back(self, H_low_c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """Scale-matched Layer-14 injection so out_scale is never attenuated by backbone RMS."""
        h_f = H_low_c.float()
        h_rms = h_f.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=0.5, max=10.0).detach()
        delta = self.w_out(self.norm_w(s))
        return h_f + self.out_scale * h_rms * delta

    def _compute_draft_fb(
        self,
        s_prev: torch.Tensor,
        is_masked: torch.Tensor,
        embed_fn,
        decode_fn,
    ) -> torch.Tensor | None:
        """Confidence-gated draft token feedback evaluated ONLY on masked positions."""
        if not self.use_draft_fb or not bool(is_masked.any().item()):
            return None
        B, M, _ = s_prev.shape
        with torch.no_grad():
            s_m = s_prev[is_masked]  # [N_m, d_canvas]
            h_draft = self.draft_hidden(s_m)  # [N_m, d_llm]
            logits_m = decode_fn(h_draft).float()
            probs_m = torch.softmax(logits_m, dim=-1)
            conf_m, pred_m = probs_m.max(dim=-1)
            emb_m = embed_fn(pred_m).float()
            w_m = ((conf_m > 0.60).float() * conf_m).unsqueeze(-1)
        proj_m = self.tok_proj(self.tok_norm(emb_m)) * w_m
        draft_e = torch.zeros((B, M, self.d_canvas), dtype=proj_m.dtype, device=s_prev.device)
        draft_e[is_masked] = proj_m
        return draft_e

    def run_steps(
        self,
        H_low_c: torch.Tensor,
        H_low_p: torch.Tensor,
        prompt_valid: torch.Tensor,
        is_masked: torch.Tensor,
        k_iters: int,
        embed_fn,
        decode_fn,
        grad_iters: int | None = None,
        s_init: torch.Tensor | None = None,
        return_all_s: bool = False,
    ):
        """Run k_iters contractive steps at Layer 14."""
        H_f = H_low_c.float()
        if k_iters <= 0:
            s0 = _unit_rms(self.proj_in(self.in_norm(H_f))) if s_init is None else s_init
            return s0, H_f, ([s0] if return_all_s else None)

        e0, K_p, V_p = self.prepare_context(H_f, H_low_p)
        s = _unit_rms(e0) if s_init is None else s_init
        has_prev_step = s_init is not None
        n_nograd = max(0, k_iters - grad_iters) if (grad_iters is not None and torch.is_grad_enabled()) else 0
        all_s = [] if return_all_s else None

        for it in range(1, k_iters + 1):
            ctx = torch.no_grad() if it <= n_nograd else contextlib.nullcontext()
            with ctx:
                draft_e = None
                if has_prev_step:
                    draft_e = self._compute_draft_fb(s, is_masked, embed_fn, decode_fn)
                s = self.step_once(s, e0, K_p, V_p, prompt_valid, draft_e=draft_e)
            has_prev_step = True
            if all_s is not None:
                all_s.append(s)

        H_mid_c = self.write_back(H_f, s)
        return s, H_mid_c, all_s


# ----------------------------------------------------------------------------- Mid-Layer Model
class MidLayerQwenTextCanvas(nn.Module):
    """Qwen3-0.6B split at Layer 14 with MidLayerTextContractiveCore + Clean-Canvas JEPA."""

    def __init__(
        self,
        model_or_name: str | nn.Module = "Qwen/Qwen3-0.6B",
        split_layer: int = 14,
        d_canvas: int = 512,
        heads: int = 8,
        n_core: int = 2,
        use_lora: bool = True,
        lora_r: int = 32,
        lora_path: str | None = None,
        lora_trainable: bool = False,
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
        self.num_layers = len(base.model.layers)
        if 0 < split_layer < self.num_layers:
            self.split_layer = int(split_layer)
        else:
            self.split_layer = max(1, self.num_layers // 2)

        if self.vocab_size >= 151936:
            self.pad_token_id = DEFAULT_PAD_ID
            self.eos_token_id = DEFAULT_EOS_ID
            self.mask_token_id = DEFAULT_MASK_ID
            self.valid_vocab_limit = DEFAULT_MASK_ID
        else:
            self.pad_token_id = self.vocab_size - 3
            self.eos_token_id = self.vocab_size - 2
            self.mask_token_id = self.vocab_size - 1
            self.valid_vocab_limit = self.vocab_size - 1

        if use_lora:
            from peft import LoraConfig, PeftModel, get_peft_model

            if lora_path and os.path.exists(lora_path):
                self.backbone = PeftModel.from_pretrained(self.backbone, lora_path, is_trainable=lora_trainable)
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

        with torch.no_grad():
            emb_w = self._qwen_base().model.embed_tokens.weight[: self.valid_vocab_limit].float()
            mean_e = emb_w.mean(dim=0).view(1, 1, self.d_llm).clone()
        self.mask_emb = nn.Parameter(mean_e)

        self.core = MidLayerTextContractiveCore(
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

        self._last_nfe = 0

    def _qwen_base(self):
        if hasattr(self.backbone, "get_base_model"):
            try:
                return self.backbone.get_base_model()
            except Exception:
                pass
        if hasattr(self.backbone, "base_model") and hasattr(self.backbone.base_model, "model"):
            return self.backbone.base_model.model
        return self.backbone

    def set_upper_lora_trainable(self, trainable: bool) -> tuple[int, int]:
        """Freeze or unfreeze LoRA adapters in layers[split_layer..num_layers-1].
        Returns (n_lower_trainable, n_upper_trainable) parameter counts."""
        pat = re.compile(r"\.layers\.(\d+)\.")
        n_low, n_up = 0, 0
        for name, p in self.backbone.named_parameters():
            if "lora_" not in name:
                p.requires_grad_(False)
                continue
            m = pat.search(name)
            if m and int(m.group(1)) >= self.split_layer:
                p.requires_grad_(trainable)
                if trainable:
                    n_up += p.numel()
            else:
                p.requires_grad_(True)
                n_low += p.numel()
        return n_low, n_up

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        return self._qwen_base().model.embed_tokens(ids)

    def decode_logits(self, u_c: torch.Tensor) -> torch.Tensor:
        base = self._qwen_base()
        w_dtype = base.lm_head.weight.dtype
        logits = base.lm_head(u_c.to(w_dtype))
        if self.valid_vocab_limit < logits.shape[-1]:
            logits = logits.clone()
            logits[..., self.valid_vocab_limit :] = -1e4
        return logits

    def _run_layers(
        self,
        h: torch.Tensor,
        layers,
        mask4d: torch.Tensor,
        pos_ids: torch.Tensor,
        pos_emb,
        use_ckpt: bool = False,
    ) -> torch.Tensor:
        for layer in layers:
            if use_ckpt and self.training and torch.is_grad_enabled():
                h_in = h if h.requires_grad else h.detach().requires_grad_(True)
                h = checkpoint(
                    lambda x, lyr=layer: lyr(
                        x,
                        attention_mask=mask4d,
                        position_embeddings=pos_emb,
                        position_ids=pos_ids,
                        use_cache=False,
                    ),
                    h_in,
                    use_reentrant=False,
                )
            else:
                h = layer(
                    h,
                    attention_mask=mask4d,
                    position_embeddings=pos_emb,
                    position_ids=pos_ids,
                    use_cache=False,
                )
        return h

    def encode_lower(
        self,
        prompt_ids: torch.Tensor,
        prompt_valid: torch.Tensor,
        canvas_ids: torch.Tensor,
        use_ckpt: bool = False,
    ):
        """Run embeddings + layers 0..split_layer-1 ONCE under Shift-1 Bidirectional 4D mask."""
        base = self._qwen_base()
        _, P = prompt_ids.shape
        M = canvas_ids.shape[1]
        seq = torch.cat([prompt_ids, canvas_ids], dim=1)

        raw_emb = base.model.embed_tokens(seq)
        is_m = (seq == self.mask_token_id).unsqueeze(-1)
        h = torch.where(is_m, self.mask_emb.to(raw_emb.dtype), raw_emb)

        mask4d, pos_ids = build_canvas_mask_and_pos(prompt_valid, M, h.dtype)
        pos_emb = base.model.rotary_emb(h, pos_ids)

        h_mid = self._run_layers(
            h, base.model.layers[: self.split_layer], mask4d, pos_ids, pos_emb, use_ckpt=use_ckpt
        )
        H_low_p = h_mid[:, :P, :]
        H_low_c = h_mid[:, P - 1 : P + M - 1, :]
        return h_mid, H_low_p, H_low_c, mask4d, pos_ids, pos_emb

    def encode_upper(
        self,
        h_mid: torch.Tensor,
        H_mid_c: torch.Tensor,
        P: int,
        M: int,
        mask4d: torch.Tensor,
        pos_ids: torch.Tensor,
        pos_emb,
        use_ckpt: bool = False,
    ) -> torch.Tensor:
        """Run layers split_layer..num_layers-1 + final RMSNorm ONCE on [H_low_p, H_mid_c^(K)]."""
        base = self._qwen_base()
        h_c_cast = H_mid_c.to(h_mid.dtype)
        # Non-in-place slice replacement preserves clean autograd graphs
        h_u = torch.cat([h_mid[:, : P - 1, :], h_c_cast, h_mid[:, P + M - 1 :, :]], dim=1)
        h_out = self._run_layers(
            h_u, base.model.layers[self.split_layer :], mask4d, pos_ids, pos_emb, use_ckpt=use_ckpt
        )
        return base.model.norm(h_out[:, P - 1 : P + M - 1, :])

    def forward_canvas(
        self,
        prompt_ids: torch.Tensor,
        prompt_valid: torch.Tensor,
        canvas_ids: torch.Tensor,
        is_masked: torch.Tensor,
        K: int = 4,
        use_ckpt: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Full split forward: encode_lower -> K core steps -> encode_upper -> logits."""
        _, P = prompt_ids.shape
        M = canvas_ids.shape[1]
        h_mid, H_low_p, H_low_c, mask4d, pos_ids, pos_emb = self.encode_lower(
            prompt_ids, prompt_valid, canvas_ids, use_ckpt=use_ckpt
        )
        if K <= 0:
            H_mid_c = H_low_c
            s_out = None
        else:
            s_out, H_mid_c, _ = self.core.run_steps(
                H_low_c,
                H_low_p,
                prompt_valid,
                is_masked,
                k_iters=K,
                embed_fn=self.embed_tokens,
                decode_fn=self.decode_logits,
            )
        U_c = self.encode_upper(h_mid, H_mid_c, P, M, mask4d, pos_ids, pos_emb, use_ckpt=use_ckpt)
        return self.decode_logits(U_c), s_out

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
        forbid_eos_mask: torch.Tensor | None = None,
        forbid_tok_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, M = canvas.shape
        dev = canvas.device
        self._last_nfe += 1
        with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
            logits, _ = self.forward_canvas(prompt_ids, prompt_valid, canvas, cur_masked, K=K, use_ckpt=False)
            logits = logits.float()

        need_clone = (forbid_eos_mask is not None and bool(forbid_eos_mask.any().item())) or (
            forbid_tok_ids is not None and bool((forbid_tok_ids >= 0).any().item())
        )
        if need_clone:
            logits = logits.clone()
        if forbid_eos_mask is not None and bool(forbid_eos_mask.any().item()):
            logits[..., self.eos_token_id] = torch.where(
                forbid_eos_mask,
                torch.full_like(logits[..., self.eos_token_id], -1e4),
                logits[..., self.eos_token_id],
            )
        if forbid_tok_ids is not None:
            has_f = forbid_tok_ids >= 0
            if bool(has_f.any().item()):
                b_idx, m_idx = torch.nonzero(has_f, as_tuple=True)
                logits[b_idx, m_idx, forbid_tok_ids[b_idx, m_idx]] = -1e4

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
        self._last_nfe = 0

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

        # Compute last clamped non-EOS anchor per row; forbid premature EOS strictly before it
        last_clamp_content = torch.full((B,), -1, dtype=torch.long, device=dev)
        for b in range(B):
            cc = torch.nonzero(clamp_mask[b] & (canvas[b] != self.eos_token_id), as_tuple=False)
            if cc.numel() > 0:
                last_clamp_content[b] = int(cc[-1].item())
        pos_idx = torch.arange(M, device=dev).unsqueeze(0)
        forbid_eos_mask = (pos_idx < last_clamp_content.unsqueeze(1)) & free_mask

        # Right-boundary clamp collision guard: at any free slot immediately preceding a clamped
        # non-EOS delimiter token (or preceding <BLANK>s that terminate at one), forbid duplicating it.
        def _right_forbid_toks(cur_canvas: torch.Tensor) -> torch.Tensor:
            out_f = torch.full((B, M), -1, dtype=torch.long, device=dev)
            if M <= 1:
                return out_f
            for b in range(B):
                nxt_clamped = -1
                for pos in range(M - 1, -1, -1):
                    tv = int(cur_canvas[b, pos].item())
                    if bool(clamp_mask[b, pos].item()):
                        nxt_clamped = tv if (tv != self.eos_token_id and tv != self.mask_token_id) else -1
                    elif bool(free_mask[b, pos].item()):
                        if nxt_clamped >= 0:
                            out_f[b, pos] = nxt_clamped
                        if tv != self.pad_token_id:
                            nxt_clamped = -1
                    else:
                        nxt_clamped = -1
            return out_f

        if decode_mode == "global_sc":
            n_free = free_mask.sum(dim=1)
            for step_t in range(1, T + 1):
                cur_masked = (canvas == self.mask_token_id) & free_mask
                if not cur_masked.any():
                    if return_frames:
                        frames.append(canvas.clone().cpu())
                    continue
                conf, pred = self._predict_canvas(
                    prompt_ids, prompt_valid, canvas, cur_masked, K, temperature, use_amp, amp_dtype,
                    forbid_eos_mask=forbid_eos_mask if step_t == T else None,
                    forbid_tok_ids=_right_forbid_toks(canvas),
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

        commit_conf = torch.ones((B, M), dtype=torch.float32, device=dev)

        for b_start in range(0, M, block_size):
            b_end = min(M, b_start + block_size)

            for b in range(B):
                if b_start > int(last_clamp_content[b].item()) and b_start > 0:
                    if (canvas[b, :b_start] == self.eos_token_id).any():
                        rem_free = (canvas[b, b_start:] == self.mask_token_id) & free_mask[b, b_start:]
                        canvas[b, b_start:][rem_free] = self.eos_token_id

            blk_free_init = (canvas[:, b_start:b_end] == self.mask_token_id) & free_mask[:, b_start:b_end]
            if not blk_free_init.any():
                continue
            n_blk_free = blk_free_init.sum(dim=1)

            for s_blk in range(1, steps_per_block + 1):
                cur_masked = (canvas == self.mask_token_id) & free_mask
                blk_masked = cur_masked[:, b_start:b_end]
                if not blk_masked.any():
                    break
                conf, pred = self._predict_canvas(
                    prompt_ids, prompt_valid, canvas, cur_masked, K, temperature, use_amp, amp_dtype,
                    forbid_eos_mask=forbid_eos_mask if s_blk == steps_per_block else None,
                    forbid_tok_ids=_right_forbid_toks(canvas),
                )
                frac_rem = 0.0 if s_blk == steps_per_block else math.cos(0.5 * math.pi * s_blk / steps_per_block)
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
                    top_abs = torch.topk(sc_b, k=k_pick, dim=0).indices + b_start
                    new_canvas[b, top_abs] = pred[b, top_abs]
                    commit_conf[b, top_abs] = conf[b, top_abs]
                canvas = new_canvas

            if decode_mode == "block_resc":
                max_repair = max(1, block_size // 2)
                for _ in range(2):
                    suspect = torch.zeros((B, M), dtype=torch.bool, device=dev)
                    for b in range(B):
                        cand_idx = []
                        for pos in range(b_start, b_end):
                            if not bool(free_mask[b, pos].item()):
                                continue
                            tok_v = int(canvas[b, pos].item())
                            if tok_v == self.eos_token_id or tok_v == self.pad_token_id:
                                continue
                            is_dup_left = pos > 0 and tok_v == int(canvas[b, pos - 1].item())
                            is_dup_right = (
                                (pos + 1 < M)
                                and bool(clamp_mask[b, pos + 1].item())
                                and tok_v == int(canvas[b, pos + 1].item())
                            )
                            is_dup = is_dup_left or is_dup_right
                            cc_v = float(commit_conf[b, pos].item())
                            if is_dup or cc_v < 0.55:
                                prio = (-1.0 if is_dup else 0.0) + cc_v
                                cand_idx.append((prio, pos))
                        if cand_idx:
                            cand_idx.sort(key=lambda x: x[0])
                            for _, pos in cand_idx[:max_repair]:
                                suspect[b, pos] = True
                    if not suspect.any():
                        break
                    canvas = torch.where(suspect, torch.full_like(canvas, self.mask_token_id), canvas)
                    for r_step in range(2):
                        cur_masked = (canvas == self.mask_token_id) & free_mask
                        blk_m = cur_masked[:, b_start:b_end]
                        if not blk_m.any():
                            break
                        conf, pred = self._predict_canvas(
                            prompt_ids, prompt_valid, canvas, cur_masked, K, temperature, use_amp, amp_dtype,
                            forbid_eos_mask=forbid_eos_mask if r_step == 1 else None,
                            forbid_tok_ids=_right_forbid_toks(canvas),
                        )
                        new_canvas = canvas.clone()
                        for b in range(B):
                            n_cur = int(blk_m[b].sum().item())
                            if n_cur == 0:
                                continue
                            k_pick = max(1, (n_cur + 1) // 2) if r_step == 0 else n_cur
                            sc_b = (
                                conf[b, b_start:b_end] - pos_tie_bias * pos_norm[b_start:b_end]
                            ).masked_fill(~blk_m[b], -1e9)
                            top_abs = torch.topk(sc_b, k=min(k_pick, n_cur), dim=0).indices + b_start
                            new_canvas[b, top_abs] = pred[b, top_abs]
                            commit_conf[b, top_abs] = conf[b, top_abs]
                        canvas = new_canvas

            if return_frames:
                frames.append(canvas.clone().cpu())

        return canvas, frames


# ----------------------------------------------------------------------------- Elastic <BLANK> Decoding & Corruption
def decode_canvas_tokens_elastic(
    token_ids: list[int],
    tok,
    mask_id: int,
    eos_id: int,
    pad_id: int,
    keep_masks: bool = False,
) -> str:
    """Decode canvas tokens stripping pad_id as zero-width <BLANK>, stopping at eos_id."""
    if not keep_masks:
        out = []
        for tid in token_ids:
            if tid == eos_id:
                break
            if tid != mask_id and tid != pad_id:
                out.append(tid)
        return tok.decode(out, skip_special_tokens=True).strip()

    parts = []
    buf = []
    n_mask = 0
    n_blank = 0

    def _flush():
        nonlocal buf, n_mask, n_blank
        if buf:
            parts.append(tok.decode(buf, skip_special_tokens=False))
            buf = []
        if n_mask > 0:
            parts.append(f"[MASK×{n_mask}]" if n_mask > 1 else "[MASK]")
            n_mask = 0
        if n_blank > 0:
            parts.append(f"[BLANK×{n_blank}]" if n_blank > 1 else "[BLANK]")
            n_blank = 0

    end = len(token_ids)
    while end > 0 and token_ids[end - 1] == eos_id:
        end -= 1
    for tid in token_ids[:end]:
        if tid == mask_id:
            if buf or n_blank:
                _flush()
            n_mask += 1
        elif tid == pad_id:
            if buf or n_mask:
                _flush()
            n_blank += 1
        elif tid == eos_id:
            _flush()
            parts.append("∎")
        else:
            if n_mask or n_blank:
                _flush()
            buf.append(tid)
    _flush()
    return "".join(parts)


def build_elastic_span_batch(
    target_canvas: torch.Tensor,
    target_lens: torch.Tensor,
    canvas_len: int,
    mask_id: int,
    eos_id: int,
    pad_id: int,
    max_delta: int = 6,
    batch_rows: list[dict] | None = None,
    tok=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build Elastic <MASK:N> <BLANK> training batch:
      - 25% full mask (preserves GSM8K / MBPP / chat full generation)
      - 30% single contiguous span stretched by delta ~ Uniform(0, max_delta) with intra-span pad_id (<BLANK>)
      - 25% multi-slot template inpainting (2-3 spans stretched independently; parses JSON value spans directly when available)
      - 20% standard random mask
    Returns (new_target_canvas, new_target_lens, is_masked, slot_w) with weight 1.0 on span tokens AND intra-span pad_id.
    """
    B, M = target_canvas.shape
    dev = target_canvas.device
    new_tgt = target_canvas.clone()
    new_lens = target_lens.clone()
    is_masked = torch.zeros((B, M), dtype=torch.bool, device=dev)
    slot_w = torch.full((B, M), 0.1, dtype=torch.float32, device=dev)

    for i in range(B):
        ly = int(target_lens[i].item())
        toks = target_canvas[i, :ly].tolist()
        u = random.random()

        # Case 1: Full mask (25%)
        if u < 0.25 or ly < 6:
            hi_w = min(ly + 2, M)
            slot_w[i, :hi_w] = 1.0
            is_masked[i, :] = True
            continue

        # Case 2: Single elastic contiguous span (30%)
        if u < 0.55:
            span_len = random.randint(max(2, ly // 4), max(3, int(ly * 0.70)))
            start = random.randint(1, max(1, ly - span_len))
            end = min(ly, start + span_len)
            rem_room = max(0, (M - 1) - ly)
            delta = random.randint(0, min(max_delta, rem_room)) if rem_room > 0 else 0

            stretched = toks[:start] + toks[start:end] + ([pad_id] * delta) + toks[end:]
            new_ly = min(len(stretched), M - 1)
            row_ids = stretched[:new_ly] + [eos_id] * (M - new_ly)
            new_tgt[i] = torch.tensor(row_ids, dtype=torch.long, device=dev)
            new_lens[i] = new_ly

            hi_w = min(new_ly + 2, M)
            slot_w[i, :hi_w] = 1.0
            span_end_stretched = min(new_ly, end + delta)
            is_masked[i, start:span_end_stretched] = True
            if hi_w < M and random.random() < 0.4:
                is_masked[i, hi_w:] = True
            continue

        # Case 3: Multi-slot elastic template inpainting (25%)
        if u < 0.80 and ly >= 10:
            used_json_template = False
            if batch_rows is not None and tok is not None:
                row_d = batch_rows[i]
                if row_d.get("domain") == "json_plan":
                    try:
                        obj = json.loads(row_d["target"])
                        if isinstance(obj, dict) and all(k in obj for k in ("plan", "tool", "target")):
                            lit0 = tok.encode('{"plan": "', add_special_tokens=False)
                            v0 = tok.encode(str(obj["plan"]), add_special_tokens=False)
                            lit1 = tok.encode('", "tool": "', add_special_tokens=False)
                            v1 = tok.encode(str(obj["tool"]), add_special_tokens=False)
                            lit2 = tok.encode('", "target": "', add_special_tokens=False)
                            v2 = tok.encode(str(obj["target"]), add_special_tokens=False)
                            lit3 = tok.encode('"}', add_special_tokens=False)
                            base_len = len(lit0) + len(v0) + len(lit1) + len(v1) + len(lit2) + len(v2) + len(lit3)
                            if base_len < M - 1:
                                d0 = random.randint(0, max_delta)
                                d1 = random.randint(0, max_delta)
                                d2 = random.randint(0, max_delta)
                                # Half the time also sample up to typical schema budgets (e.g. 12/3/7)
                                if random.random() < 0.5:
                                    d0 = max(d0, max(0, random.randint(8, 14) - len(v0)))
                                    d1 = max(d1, max(0, random.randint(2, 5) - len(v1)))
                                    d2 = max(d2, max(0, random.randint(5, 9) - len(v2)))
                                # Cap total length to M - 1
                                room = (M - 1) - base_len
                                while d0 + d1 + d2 > room:
                                    if d0 >= d1 and d0 >= d2 and d0 > 0:
                                        d0 -= 1
                                    elif d1 >= d2 and d1 > 0:
                                        d1 -= 1
                                    elif d2 > 0:
                                        d2 -= 1
                                    else:
                                        break
                                seq_ids = []
                                m_flags = []
                                for lit, val, dd in ((lit0, v0, d0), (lit1, v1, d1), (lit2, v2, d2)):
                                    seq_ids.extend(lit)
                                    m_flags.extend([False] * len(lit))
                                    seq_ids.extend(val)
                                    seq_ids.extend([pad_id] * dd)
                                    m_flags.extend([True] * (len(val) + dd))
                                seq_ids.extend(lit3)
                                m_flags.extend([False] * len(lit3))
                                new_ly = len(seq_ids)
                                row_ids = seq_ids + [eos_id] * (M - new_ly)
                                m_full = m_flags + [False] * (M - new_ly)
                                new_tgt[i] = torch.tensor(row_ids, dtype=torch.long, device=dev)
                                new_lens[i] = new_ly
                                is_masked[i] = torch.tensor(m_full, dtype=torch.bool, device=dev)
                                slot_w[i, : min(new_ly + 2, M)] = 1.0
                                used_json_template = True
                    except Exception:
                        used_json_template = False

            if not used_json_template:
                # Generic 2- or 3-slot elastic template split separated by clamped literal anchors
                n_slots = 3 if ly >= 18 and random.random() < 0.5 else 2
                seg_sz = max(3, ly // (n_slots + 1))
                seq_ids = []
                m_flags = []
                cursor = 0
                room = max(0, (M - 1) - ly)
                for s_idx in range(n_slots):
                    anc_len = random.randint(1, max(1, min(4, seg_sz // 2)))
                    anc_end = min(ly - 1, cursor + anc_len)
                    if anc_end > cursor:
                        seq_ids.extend(toks[cursor:anc_end])
                        m_flags.extend([False] * (anc_end - cursor))
                        cursor = anc_end
                    rem_slots = n_slots - s_idx
                    max_span = max(2, (ly - cursor - rem_slots) // rem_slots)
                    sp_len = random.randint(2, max(2, min(max_span, ly - cursor - 1)))
                    sp_end = min(ly - 1, cursor + sp_len)
                    dd = random.randint(0, min(max_delta, room)) if room > 0 else 0
                    room -= dd
                    seq_ids.extend(toks[cursor:sp_end])
                    seq_ids.extend([pad_id] * dd)
                    m_flags.extend([True] * ((sp_end - cursor) + dd))
                    cursor = sp_end
                if cursor < ly:
                    seq_ids.extend(toks[cursor:ly])
                    m_flags.extend([False] * (ly - cursor))
                new_ly = min(len(seq_ids), M - 1)
                row_ids = seq_ids[:new_ly] + [eos_id] * (M - new_ly)
                m_full = m_flags[:new_ly] + [False] * (M - new_ly)
                if not any(m_full):
                    m_full[min(1, M - 1)] = True
                new_tgt[i] = torch.tensor(row_ids, dtype=torch.long, device=dev)
                new_lens[i] = new_ly
                is_masked[i] = torch.tensor(m_full, dtype=torch.bool, device=dev)
                slot_w[i, : min(new_ly + 2, M)] = 1.0
            continue

        # Case 4: Standard random mask (20%)
        hi_w = min(ly + 2, M)
        slot_w[i, :hi_w] = 1.0
        p_m = random.uniform(0.15, 0.95)
        m_row = torch.rand(M, device=dev) < p_m
        if int(m_row[: max(ly, 2)].sum().item()) < 2:
            m_row[: min(2, M)] = True
        is_masked[i] = m_row

    return new_tgt, new_lens, is_masked, slot_w


# ----------------------------------------------------------------------------- Loss & JEPA
def _masked_token_ce(
    model: MidLayerQwenTextCanvas,
    h_states: torch.Tensor,
    target: torch.Tensor,
    sup_mask: torch.Tensor,
    slot_w: torch.Tensor,
) -> torch.Tensor:
    """Compute weighted CE ONLY on supervised positions (saves ~50% lm_head FLOPs & VRAM)."""
    if not bool(sup_mask.any().item()):
        return h_states.sum() * 0.0
    h_sel = h_states[sup_mask]  # [N, d_llm]
    t_sel = target[sup_mask]  # [N]
    w_sel = slot_w[sup_mask]  # [N]
    logits = model.decode_logits(h_sel).float()
    ce = F.cross_entropy(logits, t_sel, reduction="none")
    return (ce * w_sel).sum() / w_sel.sum().clamp_min(1.0)


def compute_clean_canvas_jepa_loss(
    jepa_proj: nn.Module,
    s_state: torch.Tensor,
    target_jepa: torch.Tensor,
    sup_mask: torch.Tensor,
    slot_w: torch.Tensor,
    content_mask: torch.Tensor,
    max_nce_slots: int = 256,
    tau: float = 0.10,
) -> tuple[torch.Tensor, float]:
    """Cosine + in-batch InfoNCE alignment of jepa_proj(s^(k)) -> RMSNorm(H_clean_14_c)."""
    pred = jepa_proj(s_state.float())  # [B, M, d_llm]
    pred_n = F.normalize(pred.float(), dim=-1, eps=1e-6)
    tgt_n = F.normalize(target_jepa.float(), dim=-1, eps=1e-6)
    cos = (pred_n * tgt_n).sum(dim=-1)  # [B, M]

    w = sup_mask.float() * slot_w
    loss_cos = ((1.0 - cos) * w).sum() / w.sum().clamp_min(1.0)

    sel_mask = sup_mask & content_mask
    n_sel = int(sel_mask.sum().item())
    if n_sel >= 4:
        q = pred_n[sel_mask]
        k = tgt_n[sel_mask]
        if n_sel > max_nce_slots:
            perm = torch.randperm(n_sel, device=q.device)[:max_nce_slots]
            q = q[perm]
            k = k[perm]
        sim = torch.matmul(q, k.T) / tau
        labels = torch.arange(q.shape[0], device=q.device)
        loss_nce = F.cross_entropy(sim, labels)
        loss = 0.5 * loss_cos + 0.5 * loss_nce
    else:
        loss = loss_cos

    mean_cos = float(((cos * w).sum() / w.sum().clamp_min(1.0)).detach().item())
    return loss, mean_cos


def mid_cpet_jepa_step(
    model: MidLayerQwenTextCanvas,
    prompt_ids: torch.Tensor,
    prompt_valid: torch.Tensor,
    target_canvas: torch.Tensor,
    target_lens: torch.Tensor,
    phase: int = 1,
    jepa_weight: float = 0.15,
    draft_weight: float = 0.10,
    fp_weight: float = 0.0,
    use_ckpt: bool = False,
    elastic_span: bool = False,
    max_elastic_delta: int = 6,
    batch_rows: list[dict] | None = None,
    tok=None,
) -> tuple[torch.Tensor, dict]:
    """One end-to-end Layer-14 split training step with Clean-Canvas JEPA & Anti-Shortcut routing."""
    dev = prompt_ids.device
    B, P = prompt_ids.shape
    M = target_canvas.shape[1]

    if elastic_span:
        target_canvas, target_lens, is_masked, slot_w = build_elastic_span_batch(
            target_canvas,
            target_lens,
            M,
            model.mask_token_id,
            model.eos_token_id,
            model.pad_token_id,
            max_delta=max_elastic_delta,
            batch_rows=batch_rows,
            tok=tok,
        )
    else:
        is_masked, slot_w = sample_diffusion_masks(target_lens, M, dev)
    pos_i = torch.arange(M, device=dev).unsqueeze(0)
    content_mask = pos_i < (target_lens.unsqueeze(1) + 1).clamp(max=M)
    flipped = (~is_masked) & (pos_i < target_lens.unsqueeze(1)) & (torch.rand((B, M), device=dev) < 0.10)
    rnd_tok = torch.randint(0, model.valid_vocab_limit, (B, M), device=dev)
    canvas_in = torch.where(
        is_masked,
        torch.full_like(target_canvas, model.mask_token_id),
        torch.where(flipped, rnd_tok, target_canvas),
    )
    sup_mask = is_masked | flipped

    # 1. Lower backbone (layers 0..13) on masked input
    h_mid, H_low_p, H_low_c, mask4d, pos_ids, pos_emb = model.encode_lower(
        prompt_ids, prompt_valid, canvas_in, use_ckpt=use_ckpt
    )

    # 2. Clean-Canvas Latent JEPA target: encode_lower on unmasked target under no_grad
    target_jepa = None
    if jepa_weight > 0.0:
        with torch.no_grad():
            _, _, H_clean_14_c, _, _, _ = model.encode_lower(
                prompt_ids, prompt_valid, target_canvas, use_ckpt=False
            )
            target_jepa = _unit_rms(H_clean_14_c).detach()

    # 3. Contractive core trajectory at Layer 14: k1 in {1, 2}, k2 = k1 + dk in {3..8}
    k1 = random.choice([1, 2])
    dk = random.choice([2, 3, 4, 6])
    s1, h1, _ = model.core.run_steps(
        H_low_c,
        H_low_p,
        prompt_valid,
        sup_mask,
        k_iters=k1,
        embed_fn=model.embed_tokens,
        decode_fn=model.decode_logits,
        grad_iters=k1,
    )
    s2, h2, _ = model.core.run_steps(
        H_low_c,
        H_low_p,
        prompt_valid,
        sup_mask,
        k_iters=dk,
        embed_fn=model.embed_tokens,
        decode_fn=model.decode_logits,
        grad_iters=min(dk, 3),
        s_init=s1,
    )

    # 4. Anti-Shortcut routing into Upper backbone (layers 14..27): runs ONCE per microbatch
    u = random.random()
    if phase == 1:
        # Phase 1: upper LoRA frozen, NEVER bypass core (K=0 disabled)
        if u < 0.80:
            H_mid_chosen = h2
            k_used = k1 + dk
        else:
            H_mid_chosen = h1
            k_used = k1
    else:
        # Phase 2: 95% through contractive loop, 5% K=0 sanity anchor
        if u < 0.75:
            H_mid_chosen = h2
            k_used = k1 + dk
        elif u < 0.95:
            H_mid_chosen = h1
            k_used = k1
        else:
            H_mid_chosen = H_low_c
            k_used = 0

    U_c = model.encode_upper(h_mid, H_mid_chosen, P, M, mask4d, pos_ids, pos_emb, use_ckpt=use_ckpt)
    loss_ce = _masked_token_ce(model, U_c, target_canvas, sup_mask, slot_w)

    # 5. Clean-Canvas Latent JEPA progressive alignment across k1 -> k2
    if jepa_weight > 0.0 and target_jepa is not None:
        lj1, cos1 = compute_clean_canvas_jepa_loss(
            model.core.jepa_proj, s1, target_jepa, sup_mask, slot_w, content_mask
        )
        lj2, cos2 = compute_clean_canvas_jepa_loss(
            model.core.jepa_proj, s2, target_jepa, sup_mask, slot_w, content_mask
        )
        loss_jepa = 0.35 * lj1 + 0.65 * lj2
    else:
        loss_jepa = torch.zeros((), device=dev)
        cos1, cos2 = 0.0, 0.0

    # 6. Auxiliary Mid-Layer Draft CE (calibrates confidence-gated draft feedback at Layer 14)
    if draft_weight > 0.0 and model.core.use_draft_fb:
        d1 = _masked_token_ce(model, model.core.draft_hidden(s1), target_canvas, sup_mask, slot_w)
        d2 = _masked_token_ce(model, model.core.draft_hidden(s2), target_canvas, sup_mask, slot_w)
        loss_draft = 0.35 * d1 + 0.65 * d2
    else:
        loss_draft = torch.zeros((), device=dev)

    # 7. Optional fixed-point loss (default fp_weight = 0.0!)
    if fp_weight > 0.0:
        loss_fp = (s2.float() - s1.detach().float()).pow(2).mean()
    else:
        loss_fp = torch.zeros((), device=dev)

    loss = loss_ce + jepa_weight * loss_jepa + draft_weight * loss_draft + fp_weight * loss_fp
    metrics = {
        "ce": float(loss_ce.detach()),
        "jepa": float(loss_jepa.detach()),
        "cos1": cos1,
        "cos2": cos2,
        "draft": float(loss_draft.detach()),
        "fp": float(loss_fp.detach()),
        "k_used": k_used,
        "out_scale": float(model.core.out_scale.detach().item()),
    }
    return loss, metrics


# ----------------------------------------------------------------------------- Save / Load
def save_mid_text_canvas(model: MidLayerQwenTextCanvas, out_prefix: str, meta: dict):
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    torch.save(model.canvas_state_dict(), out_prefix + ".pt")
    if hasattr(model.backbone, "save_pretrained"):
        model.backbone.save_pretrained(out_prefix + "_lora")
    json.dump(meta, open(out_prefix + ".json", "w", encoding="utf-8"), indent=1)


def load_mid_text_canvas(
    ckpt_prefix: str, dev: torch.device
) -> tuple[MidLayerQwenTextCanvas, dict, torch.dtype, bool]:
    meta = json.load(open(ckpt_prefix + ".json", encoding="utf-8"))
    bf16_ok = dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    use_amp = dev.type == "cuda"
    backbone_dtype = amp_dtype if dev.type == "cuda" else torch.float32

    lora_dir = ckpt_prefix + "_lora"
    model = MidLayerQwenTextCanvas(
        model_or_name=meta.get("model_name", "Qwen/Qwen3-0.6B"),
        split_layer=meta.get("split_layer", 14),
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


# ----------------------------------------------------------------------------- Shared Benchmark Loaders
def load_gsm8k_test_rows(data_dir: str, tok, max_n: int = 300) -> list[dict]:
    """Deterministically load up to max_n held-out GSM8K test items (strict superset of gsm8k_test.jsonl)."""
    cache_ext = os.path.join(data_dir, f"gsm8k_test_{max_n}.jsonl")
    if os.path.exists(cache_ext):
        rows = [json.loads(l) for l in open(cache_ext, encoding="utf-8")]
        if len(rows) >= max_n:
            return rows[:max_n]

    base_path = os.path.join(data_dir, "gsm8k_test.jsonl")
    base_rows = [json.loads(l) for l in open(base_path, encoding="utf-8")] if os.path.exists(base_path) else []
    if len(base_rows) >= max_n:
        return base_rows[:max_n]

    from datasets import load_dataset

    gsm8k_test = []
    for row in load_dataset("openai/gsm8k", "main", split="test"):
        q = str(row["question"]).strip()
        ans = clean_gsm8k_answer(str(row["answer"]))
        num = extract_gsm8k_num(ans)
        prompt = format_chatml(f"Solve this math problem step by step and end with #### <answer>.\n\n{q}")
        if num is not None and _len_ok(tok, prompt, ans, max_p=240, min_t=8, max_t=122):
            gsm8k_test.append(
                {
                    "question": q,
                    "prompt": prompt,
                    "target": ans,
                    "answer_num": num,
                    "domain": "math",
                }
            )
        if len(gsm8k_test) >= max_n:
            break

    os.makedirs(data_dir, exist_ok=True)
    with open(cache_ext, "w", encoding="utf-8") as f:
        for r in gsm8k_test:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Cached {len(gsm8k_test)} GSM8K test rows to {cache_ext}", flush=True)
    return gsm8k_test[:max_n]


def build_unique_json_inpaint_prompts(n: int = 30, tok=None) -> list[dict]:
    """Build n genuinely unique (bug, path) JSON schema inpainting prompts (n_eff = n).
    Includes both the unchanged oversized `<MASK:12/3/7>` template (22 slots) and an
    exact-span `<MASK:N_true>` template computed from natural concise reference values."""
    items = [
        ("memory leak in worker pool", "src/worker/pool.py", "release idle worker buffers cleanly", "edit_file"),
        ("broken UTF-8 decoding in CSV importer", "src/io/csv_reader.py", "decode stream using utf-8 errors replace", "edit_file"),
        ("stale JWT token accepted after logout", "src/auth/jwt_guard.py", "revoke token id in blocklist on logout", "edit_file"),
        ("slow SQL query missing index on user_id", "src/db/queries.py", "add index on user_id column", "edit_file"),
        ("unhandled division by zero in metric aggregator", "src/metrics/agg.py", "guard zero denominator before dividing", "edit_file"),
        ("crash when config file is missing optional key", "src/config/loader.py", "use dict get with safe default", "edit_file"),
        ("duplicate webhook delivery on retry", "src/hooks/dispatcher.py", "deduplicate events by delivery id", "edit_file"),
        ("incorrect timezone conversion in report export", "src/reports/export.py", "normalize timestamps to UTC first", "edit_file"),
        ("deadlock in cache eviction lock", "src/cache/lru.py", "acquire locks in consistent order", "edit_file"),
        ("truncated response body on large upload", "src/http/uploader.py", "stream chunks until EOF flush", "edit_file"),
        ("race condition in session token refresh", "src/auth/session.py", "serialize token refresh with mutex", "edit_file"),
        ("unbounded retry loop on 503 gateway errors", "src/net/client.py", "cap retries with exponential backoff", "edit_file"),
        ("off-by-one pagination cursor on last page", "src/api/paginate.py", "clamp cursor bound at end", "edit_file"),
        ("corrupted checkpoint write on SIGTERM", "src/train/ckpt.py", "write temp file then atomic rename", "edit_file"),
        ("missing rate limit check on login endpoint", "src/api/ratelimit.py", "enforce per-ip login rate limit", "edit_file"),
        ("silent JSON parse failure on empty body", "src/http/parser.py", "validate body before json loads", "edit_file"),
        ("leaked file descriptor in log rotator", "src/logs/rotate.py", "close old handle before rotating", "edit_file"),
        ("incorrect currency rounding in invoice sum", "src/billing/invoice.py", "compute totals in integer cents", "edit_file"),
        ("stale DNS cache after failover switch", "src/net/resolver.py", "respect DNS TTL and flush cache", "edit_file"),
        ("missing null check in webhook signature verifier", "src/hooks/verify.py", "reject missing signature header early", "edit_file"),
        ("excessive memory spike during batch tokenizer", "src/nlp/tokenize.py", "process texts in bounded mini-batches", "edit_file"),
        ("duplicate job scheduling across leader election", "src/sched/leader.py", "fence jobs with leader lease epoch", "edit_file"),
        ("broken symlink handling in artifact archiver", "src/io/archiver.py", "validate symlink targets before packing", "edit_file"),
        ("incorrect priority ordering in task queue", "src/worker/queue.py", "fix heap comparator key order", "edit_file"),
        ("unclosed database cursor on rollback exception", "src/db/tx.py", "close cursor in finally block", "edit_file"),
        ("missing CORS header on preflight error response", "src/http/cors.py", "attach CORS headers to error replies", "edit_file"),
        ("dropped telemetry spans under backpressure", "src/metrics/tracer.py", "buffer spans with bounded async queue", "edit_file"),
        ("invalid regex catastrophic backtracking on email", "src/util/validate.py", "replace nested quantifiers with linear check", "edit_file"),
        ("clock skew rejection in signed URL verification", "src/storage/sign.py", "allow small clock skew leeway", "edit_file"),
        ("unhandled EOF when streaming gzipped parquet", "src/io/parquet.py", "handle truncated EOF and raise error", "edit_file"),
    ]
    rows = []
    for i in range(n):
        bug, path, ref_plan, ref_tool = items[i % len(items)]
        if i % 2 == 0:
            user = f"Create a compact JSON action plan with keys plan, tool, and target to address: {bug} in {path}."
        else:
            user = f"Trả về JSON gọn với các khóa plan, tool, target để sửa lỗi {bug} tại {path}."
        row = {
            "prompt": format_chatml(user),
            "template": '{"plan": "<MASK:12>", "tool": "<MASK:3>", "target": "<MASK:7>"}',
        }
        if tok is not None:
            np_tok = max(1, len(tok.encode(ref_plan, add_special_tokens=False)))
            nt_tok = max(1, len(tok.encode(ref_tool, add_special_tokens=False)))
            ng_tok = max(1, len(tok.encode(path, add_special_tokens=False)))
            row["exact_template"] = f'{{"plan": "<MASK:{np_tok}>", "tool": "<MASK:{nt_tok}>", "target": "<MASK:{ng_tok}>"}}'
            row["exact_slots"] = np_tok + nt_tok + ng_tok
        rows.append(row)
    return rows


def load_benchmark_suite(
    data_dir: str,
    tok,
    canvas_len: int,
    mask_id: int,
    eos_id: int,
    max_gsm8k: int = 300,
    max_mbpp: int = 150,
    max_fim: int = 88,
    n_json: int = 30,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Load exact matched held-out benchmarks used across Post-Layer-28, AR SFT, and Mid-Layer-14."""
    gsm8k_rows = load_gsm8k_test_rows(data_dir, tok, max_n=max_gsm8k)
    mbpp_path = os.path.join(data_dir, "mbpp_test.jsonl")
    mbpp_rows = [json.loads(l) for l in open(mbpp_path, encoding="utf-8")][:max_mbpp]
    mbpp_inpaint = _prepare_mbpp_inpaint_cases(mbpp_rows, tok, canvas_len, mask_id, eos_id)
    if max_fim > 0:
        mbpp_inpaint = mbpp_inpaint[:max_fim]
    json_cases = build_unique_json_inpaint_prompts(n_json, tok=tok)
    return gsm8k_rows, mbpp_rows, mbpp_inpaint, json_cases


def _count_content_tokens(token_ids: list[int], mask_id: int, eos_id: int, pad_id: int | None = None) -> int:
    cnt = 0
    for tid in token_ids:
        if tid == eos_id:
            break
        if tid != mask_id and (pad_id is None or tid != pad_id):
            cnt += 1
    return cnt


def _sync_cuda(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


class _NFECounter:
    """Non-invasive NFE counter wrapping model._predict_canvas (works on both QwenTextCanvas & MidLayer)."""

    def __init__(self, model):
        self.model = model
        self.orig = model._predict_canvas
        self.count = 0

    def __enter__(self):
        orig = self.orig

        def wrapped(*args, **kwargs):
            self.count += 1
            return orig(*args, **kwargs)

        self.model._predict_canvas = wrapped
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.model._predict_canvas = self.orig


@torch.no_grad()
def evaluate_canvas_config(
    model,
    tok,
    gsm8k_rows: list[dict],
    mbpp_rows: list[dict],
    mbpp_inpaint_cases: list[dict],
    json_cases: list[dict],
    T: int,
    K: int,
    canvas_len: int,
    bs: int,
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    decode_mode: str = "block_resc",
    block_size: int = 16,
    steps_per_block: int = 8,
    profile_bs1_n: int = 12,
    eval_exact_json: bool = False,
) -> dict:
    """Evaluate a canvas model with exact per-item hit lists, wall-clock tok/s, and NFE."""
    t0 = time.time()
    gen_kw = dict(decode_mode=decode_mode, block_size=block_size, steps_per_block=steps_per_block)

    # 1. GSM8K + batched throughput/NFE profiling
    gsm_ok = 0
    gsm8k_hits: list[int] = []
    gsm_gen_s = 0.0
    gsm_content_toks = 0
    gsm_nfe_total = 0
    gsm_batches = 0

    for i0 in range(0, len(gsm8k_rows), bs):
        batch = gsm8k_rows[i0 : i0 + bs]
        p_ids, p_val = _batch_prompts([r["prompt"] for r in batch], tok, model.pad_token_id, model.eos_token_id, 256, dev)
        _sync_cuda(dev)
        tb = time.time()
        with _NFECounter(model) as nfe_c:
            canv, _ = model.generate_from_canvas(
                p_ids, p_val, canvas_len=canvas_len, T=T, K=K, use_amp=use_amp, amp_dtype=amp_dtype, **gen_kw
            )
        _sync_cuda(dev)
        gsm_gen_s += time.time() - tb
        gsm_nfe_total += nfe_c.count
        gsm_batches += 1

        for b, r in enumerate(batch):
            ids_b = canv[b].tolist()
            gsm_content_toks += _count_content_tokens(ids_b, model.mask_token_id, model.eos_token_id, model.pad_token_id)
            txt = decode_canvas_tokens_elastic(ids_b, tok, model.mask_token_id, model.eos_token_id, model.pad_token_id)
            pred_num = _norm_num(extract_gsm8k_num(txt))
            gold_num = _norm_num(r["answer_num"])
            hit = int(pred_num is not None and pred_num == gold_num)
            gsm_ok += hit
            gsm8k_hits.append(hit)

    # Single-sample latency / tok/s (bs=1) on first profile_bs1_n GSM8K prompts
    bs1_s = 0.0
    bs1_toks = 0
    bs1_nfe = 0
    n_prof = min(profile_bs1_n, len(gsm8k_rows))
    for i in range(n_prof):
        p_ids, p_val = _batch_prompts([gsm8k_rows[i]["prompt"]], tok, model.pad_token_id, model.eos_token_id, 256, dev)
        _sync_cuda(dev)
        tb = time.time()
        with _NFECounter(model) as nfe_c:
            canv, _ = model.generate_from_canvas(
                p_ids, p_val, canvas_len=canvas_len, T=T, K=K, use_amp=use_amp, amp_dtype=amp_dtype, **gen_kw
            )
        _sync_cuda(dev)
        bs1_s += time.time() - tb
        bs1_nfe += nfe_c.count
        bs1_toks += _count_content_tokens(canv[0].tolist(), model.mask_token_id, model.eos_token_id, model.pad_token_id)

    # 2. MBPP full generation
    mbpp_syn, mbpp_pass = 0, 0
    mbpp_syn_hits: list[int] = []
    mbpp_pass_hits: list[int] = []
    for i0 in range(0, len(mbpp_rows), bs):
        batch = mbpp_rows[i0 : i0 + bs]
        p_ids, p_val = _batch_prompts([r["prompt"] for r in batch], tok, model.pad_token_id, model.eos_token_id, 256, dev)
        canv, _ = model.generate_from_canvas(
            p_ids, p_val, canvas_len=canvas_len, T=T, K=K, use_amp=use_amp, amp_dtype=amp_dtype, **gen_kw
        )
        for b, r in enumerate(batch):
            txt = decode_canvas_tokens_elastic(canv[b].tolist(), tok, model.mask_token_id, model.eos_token_id, model.pad_token_id)
            syn, ok = _run_python_tests(txt, r["test_imports"], r["test_list"])
            mbpp_syn += int(syn)
            mbpp_pass += int(ok)
            mbpp_syn_hits.append(int(syn))
            mbpp_pass_hits.append(int(ok))

    # 3. MBPP Clamp & Inpaint (FIM)
    inp_syn, inp_pass = 0, 0
    fim_syn_hits: list[int] = []
    fim_pass_hits: list[int] = []
    for i0 in range(0, len(mbpp_inpaint_cases), bs):
        batch = mbpp_inpaint_cases[i0 : i0 + bs]
        p_ids, p_val = _batch_prompts([r["prompt"] for r in batch], tok, model.pad_token_id, model.eos_token_id, 256, dev)
        init_c = torch.tensor([r["init_canvas"] for r in batch], dtype=torch.long, device=dev)
        cl_m = torch.tensor([r["clamp_mask"] for r in batch], dtype=torch.bool, device=dev)
        canv, _ = model.generate_from_canvas(
            p_ids, p_val, canvas_len=canvas_len, T=T, K=K, init_canvas=init_c, clamp_mask=cl_m,
            use_amp=use_amp, amp_dtype=amp_dtype, **gen_kw,
        )
        for b, r in enumerate(batch):
            txt = decode_canvas_tokens_elastic(canv[b].tolist(), tok, model.mask_token_id, model.eos_token_id, model.pad_token_id)
            syn, ok = _run_python_tests(txt, r["test_imports"], r["test_list"])
            inp_syn += int(syn)
            inp_pass += int(ok)
            fim_syn_hits.append(int(syn))
            fim_pass_hits.append(int(ok))

    # 4. JSON Schema Clamp & Inpaint (unchanged oversized <MASK:12/3/7> template)
    def _eval_json_templates(tmpl_key: str):
        v_cnt, c_cnt = 0, 0
        v_hits, c_hits = [], []
        blank_toks_used = 0
        samples_out = []
        for i0 in range(0, len(json_cases), bs):
            batch = json_cases[i0 : i0 + bs]
            p_ids, p_val = _batch_prompts([r["prompt"] for r in batch], tok, model.pad_token_id, model.eos_token_id, 256, dev)
            inits, cls = [], []
            for r in batch:
                ic, cm = parse_inpaint_template(r[tmpl_key], tok, canvas_len, model.mask_token_id, model.eos_token_id)
                inits.append(ic)
                cls.append(cm)
            init_t = torch.cat(inits, dim=0).to(dev)
            cl_t = torch.cat(cls, dim=0).to(dev)
            canv, _ = model.generate_from_canvas(
                p_ids, p_val, canvas_len=canvas_len, T=T, K=K,
                init_canvas=init_t, clamp_mask=cl_t,
                use_amp=use_amp, amp_dtype=amp_dtype, **gen_kw,
            )
            for b in range(len(batch)):
                ids_b = canv[b].tolist()
                free_b = (~cl_t[b]).tolist()
                blank_toks_used += sum(1 for tid, fr in zip(ids_b, free_b) if fr and tid == model.pad_token_id)
                txt = decode_canvas_tokens_elastic(ids_b, tok, model.mask_token_id, model.eos_token_id, model.pad_token_id)
                v_i, c_i = 0, 0
                try:
                    obj = json.loads(txt)
                    if isinstance(obj, dict):
                        v_i = 1
                        if all(isinstance(obj.get(k), str) and len(obj[k].strip()) > 0 for k in ("plan", "tool", "target")):
                            c_i = 1
                except Exception:
                    pass
                v_cnt += v_i
                c_cnt += c_i
                v_hits.append(v_i)
                c_hits.append(c_i)
                if len(samples_out) < 3:
                    samples_out.append({
                        "valid": bool(v_i),
                        "complete": bool(c_i),
                        "raw_with_blanks": decode_canvas_tokens_elastic(ids_b, tok, model.mask_token_id, model.eos_token_id, model.pad_token_id, keep_masks=True),
                        "decoded": txt,
                    })
        return v_cnt, c_cnt, v_hits, c_hits, blank_toks_used / max(len(json_cases), 1), samples_out

    json_valid, json_complete, json_valid_hits, json_complete_hits, json_mean_blanks, json_samples = _eval_json_templates("template")

    n_gsm = len(gsm8k_rows)
    n_mbpp = len(mbpp_rows)
    n_inp = len(mbpp_inpaint_cases)
    n_json = len(json_cases)
    out_dict = {
        "decode_mode": decode_mode,
        "T": T,
        "K": K,
        "block_size": block_size,
        "steps_per_block": steps_per_block,
        "gsm8k_em": gsm_ok / max(n_gsm, 1),
        "gsm8k_ok": gsm_ok,
        "gsm8k_n": n_gsm,
        "gsm8k_hits": gsm8k_hits,
        "mbpp_pass1": mbpp_pass / max(n_mbpp, 1),
        "mbpp_pass_cnt": mbpp_pass,
        "mbpp_pass_hits": mbpp_pass_hits,
        "mbpp_syntax": mbpp_syn / max(n_mbpp, 1),
        "mbpp_syntax_cnt": mbpp_syn,
        "mbpp_syn_hits": mbpp_syn_hits,
        "mbpp_n": n_mbpp,
        "mbpp_inpaint_pass1": inp_pass / max(n_inp, 1),
        "mbpp_inpaint_pass_cnt": inp_pass,
        "fim_pass_hits": fim_pass_hits,
        "mbpp_inpaint_syntax": inp_syn / max(n_inp, 1),
        "mbpp_inpaint_syntax_cnt": inp_syn,
        "fim_syn_hits": fim_syn_hits,
        "mbpp_inpaint_n": n_inp,
        "json_inpaint_valid": json_valid / max(n_json, 1),
        "json_inpaint_valid_cnt": json_valid,
        "json_valid_hits": json_valid_hits,
        "json_inpaint_complete": json_complete / max(n_json, 1),
        "json_inpaint_complete_cnt": json_complete,
        "json_complete_hits": json_complete_hits,
        "json_inpaint_n": n_json,
        "json_oversized_mean_slots": 22.0,
        "json_mean_blank_tokens": round(json_mean_blanks, 2),
        "json_samples": json_samples,
        "gsm8k_batch_tok_s": round(gsm_content_toks / max(gsm_gen_s, 1e-6), 2),
        "gsm8k_batch_canvas_tok_s": round((n_gsm * canvas_len) / max(gsm_gen_s, 1e-6), 2),
        "gsm8k_mean_content_toks": round(gsm_content_toks / max(n_gsm, 1), 2),
        "gsm8k_mean_nfe_batch": round(gsm_nfe_total / max(gsm_batches, 1), 2),
        "bs1_tok_s": round(bs1_toks / max(bs1_s, 1e-6), 2) if n_prof > 0 else 0.0,
        "bs1_canvas_tok_s": round((n_prof * canvas_len) / max(bs1_s, 1e-6), 2) if n_prof > 0 else 0.0,
        "bs1_mean_nfe": round(bs1_nfe / max(n_prof, 1), 2) if n_prof > 0 else 0.0,
        "bs1_latency_s": round(bs1_s / max(n_prof, 1), 3) if n_prof > 0 else 0.0,
        "elapsed_s": round(time.time() - t0, 1),
    }

    if eval_exact_json and json_cases and "exact_template" in json_cases[0]:
        ev_v, ev_c, ev_vh, ev_ch, ev_blanks, ev_samples = _eval_json_templates("exact_template")
        mean_ex_slots = sum(r.get("exact_slots", 0) for r in json_cases) / max(n_json, 1)
        out_dict.update({
            "json_exact_valid": ev_v / max(n_json, 1),
            "json_exact_valid_cnt": ev_v,
            "json_exact_valid_hits": ev_vh,
            "json_exact_complete": ev_c / max(n_json, 1),
            "json_exact_complete_cnt": ev_c,
            "json_exact_complete_hits": ev_ch,
            "json_exact_mean_slots": round(mean_ex_slots, 2),
            "json_exact_mean_blanks": round(ev_blanks, 2),
            "json_exact_samples": ev_samples,
        })
        out_dict["elapsed_s"] = round(time.time() - t0, 1)

    return out_dict


@torch.no_grad()
def collect_mid_showcases(
    model,
    tok,
    gsm8k_rows: list[dict],
    mbpp_inpaint_cases: list[dict],
    canvas_len: int,
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    decode_mode: str = "block_resc",
    K: int = 4,
    block_size: int = 16,
    steps_per_block: int = 8,
) -> list[dict]:
    demos = [
        ("vi_chat", "Giải thích ngắn gọn trí tuệ nhân tạo (AI) là gì bằng tiếng Việt.", None),
        ("en_chat", "Explain in two clear sentences why diffusion language models can edit text in parallel.", None),
        ("gsm8k", gsm8k_rows[0]["prompt"], None) if gsm8k_rows else None,
        (
            "json_inpaint",
            "Create a compact JSON action plan with keys plan, tool, and target to address: stale cache entry in src/cache/lru.py.",
            '{"plan": "<MASK:12>", "tool": "<MASK:3>", "target": "<MASK:7>"}',
        ),
    ]
    gen_kw = dict(decode_mode=decode_mode, block_size=block_size, steps_per_block=steps_per_block)
    out = []
    for item in demos:
        if item is None:
            continue
        name, raw_p, tmpl = item
        pr = raw_p if "<|im_start|>" in raw_p else format_chatml(raw_p)
        p_ids, p_val = _batch_prompts([pr], tok, model.pad_token_id, model.eos_token_id, 256, dev)
        ic, cm = (None, None)
        if tmpl:
            ic, cm = parse_inpaint_template(tmpl, tok, canvas_len, model.mask_token_id, model.eos_token_id)
        canv, frames = model.generate_from_canvas(
            p_ids, p_val, canvas_len=canvas_len, T=32, K=K, init_canvas=ic, clamp_mask=cm,
            return_frames=True, use_amp=use_amp, amp_dtype=amp_dtype, **gen_kw,
        )
        out.append(
            {
                "name": name,
                "decode_mode": decode_mode,
                "K": K,
                "prompt": raw_p,
                "template": tmpl,
                "frames": [
                    decode_canvas_tokens_elastic(fr[0].tolist(), tok, model.mask_token_id, model.eos_token_id, model.pad_token_id, keep_masks=True)
                    for fr in frames
                ],
                "final": decode_canvas_tokens_elastic(canv[0].tolist(), tok, model.mask_token_id, model.eos_token_id, model.pad_token_id, keep_masks=False),
            }
        )

    if mbpp_inpaint_cases:
        c = mbpp_inpaint_cases[0]
        p_ids, p_val = _batch_prompts([c["prompt"]], tok, model.pad_token_id, model.eos_token_id, 256, dev)
        ic = torch.tensor([c["init_canvas"]], dtype=torch.long, device=dev)
        cm = torch.tensor([c["clamp_mask"]], dtype=torch.bool, device=dev)
        canv, frames = model.generate_from_canvas(
            p_ids, p_val, canvas_len=canvas_len, T=32, K=K, init_canvas=ic, clamp_mask=cm,
            return_frames=True, use_amp=use_amp, amp_dtype=amp_dtype, **gen_kw,
        )
        final_code = decode_canvas_tokens_elastic(canv[0].tolist(), tok, model.mask_token_id, model.eos_token_id, model.pad_token_id, keep_masks=False)
        syn, passed = _run_python_tests(final_code, c["test_imports"], c["test_list"])
        out.append(
            {
                "name": "mbpp_inpaint",
                "decode_mode": decode_mode,
                "K": K,
                "task_id": c["task_id"],
                "prompt": c["prompt"],
                "frames": [
                    decode_canvas_tokens_elastic(fr[0].tolist(), tok, model.mask_token_id, model.eos_token_id, model.pad_token_id, keep_masks=True)
                    for fr in frames
                ],
                "final": final_code,
                "syntax_ok": syn,
                "passed": passed,
            }
        )
    return out


# ----------------------------------------------------------------------------- CLI Commands
def cmd_train(args):
    from transformers import AutoTokenizer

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

    resume_lora = (args.resume + "_lora") if args.resume else None
    model = MidLayerQwenTextCanvas(
        model_or_name=args.model,
        split_layer=args.split_layer,
        d_canvas=args.d_canvas,
        heads=args.heads,
        n_core=args.n_core,
        use_lora=True,
        lora_r=args.lora_r,
        lora_path=resume_lora if (resume_lora and os.path.exists(resume_lora)) else None,
        lora_trainable=True,
        use_maxpool=args.use_maxpool,
        use_gate=args.use_gate,
        use_active_read=args.use_active_read,
        use_draft_fb=args.use_draft_fb,
        dtype=backbone_dtype,
    ).to(dev)
    if args.resume and os.path.exists(args.resume + ".pt"):
        sd_res = torch.load(args.resume + ".pt", map_location=dev, weights_only=True)
        model.load_canvas_state_dict(sd_res)
        print(f"Resumed weights from {args.resume}.pt and {resume_lora}", flush=True)

    # Split LoRA params into lower (0..split_layer-1) and upper (split_layer..27) for 2-phase curriculum
    pat = re.compile(r"\.layers\.(\d+)\.")
    lower_lora, upper_lora = [], []
    for name, p in model.backbone.named_parameters():
        if "lora_" not in name:
            continue
        m = pat.search(name)
        if m and int(m.group(1)) >= model.split_layer:
            upper_lora.append(p)
        else:
            lower_lora.append(p)
    core_params = [model.mask_emb] + list(model.core.parameters())

    n_low = sum(p.numel() for p in lower_lora) / 1e6
    n_up = sum(p.numel() for p in upper_lora) / 1e6
    n_core = sum(p.numel() for p in core_params) / 1e6
    print(
        f"MidLayerQwenTextCanvas(split={model.split_layer}/{model.num_layers}) on {dev} "
        f"({amp_dtype}, ckpt={args.grad_ckpt}): "
        f"LowerLoRA={n_low:.2f}M, UpperLoRA={n_up:.2f}M, Core={n_core:.2f}M | "
        f"phase1={args.phase1_steps}/{args.steps}, jepa_w={args.jepa_weight}, draft_w={args.draft_weight}, "
        f"fp_w={args.fp_weight}, elastic={args.elastic_span}(d<={args.max_elastic_delta}), resume={args.resume}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": lower_lora, "lr": args.lr_lora, "weight_decay": 0.01},
            {"params": upper_lora, "lr": args.lr_lora, "weight_decay": 0.01},
            {"params": core_params, "lr": args.lr_core, "weight_decay": 0.02},
        ],
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    phase1_steps = min(args.phase1_steps, args.steps)
    model.set_upper_lora_trainable(phase1_steps == 0)
    warm = min(150, max(1, args.steps // 15))

    def lr_scale(step_i: int) -> float:
        if step_i < warm:
            return (step_i + 1) / warm
        prog = (step_i - warm) / max(1, args.steps - warm)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def make_meta(step_now: int, last_stats: dict) -> dict:
        return {
            "arch": "mid_layer_qwen_text_canvas",
            "model_name": args.model,
            "split_layer": model.split_layer,
            "num_layers": model.num_layers,
            "d_canvas": args.d_canvas,
            "heads": args.heads,
            "n_core": args.n_core,
            "lora_r": args.lora_r,
            "canvas_len": args.canvas_len,
            "use_maxpool": args.use_maxpool,
            "use_gate": args.use_gate,
            "use_active_read": args.use_active_read,
            "use_draft_fb": args.use_draft_fb,
            "jepa_weight": args.jepa_weight,
            "draft_weight": args.draft_weight,
            "fp_weight": args.fp_weight,
            "elastic_span": args.elastic_span,
            "max_elastic_delta": args.max_elastic_delta,
            "resumed_from": args.resume,
            "phase1_steps": phase1_steps,
            "steps": step_now,
            "bs": args.bs,
            "grad_accum": args.grad_accum,
            "seed": args.seed,
            "params_m": {
                "lower_lora": round(n_low, 3),
                "upper_lora": round(n_up, 3),
                "core": round(n_core, 3),
                "total_trainable": round(n_low + n_up + n_core, 3),
            },
            "final_train_stats": last_stats,
        }

    model.train()
    hist = {"ce": [], "jepa": [], "cos1": [], "cos2": [], "draft": [], "out_scale": []}
    t0 = time.time()
    log_every = 100 if args.steps >= 200 else 10
    all_params = lower_lora + upper_lora + core_params

    for step in range(1, args.steps + 1):
        phase = 1 if step <= phase1_steps else 2
        if step == phase1_steps + 1 and phase1_steps > 0:
            n_l, n_u = model.set_upper_lora_trainable(True)
            print(
                f"=== Phase 2 START at step {step}: unfroze Upper LoRA ({n_u/1e6:.2f}M; Lower={n_l/1e6:.2f}M) ===",
                flush=True,
            )

        sc = lr_scale(step - 1)
        opt.param_groups[0]["lr"] = args.lr_lora * sc
        if phase == 1:
            opt.param_groups[1]["lr"] = 0.0
        else:
            p2_warm = min(100, max(1, (args.steps - phase1_steps) // 10))
            p2_sc = min(1.0, (step - phase1_steps) / p2_warm)
            opt.param_groups[1]["lr"] = args.lr_lora * sc * p2_sc
        opt.param_groups[2]["lr"] = args.lr_core * sc

        opt.zero_grad(set_to_none=True)
        step_m = {k: 0.0 for k in hist}
        for _ in range(args.grad_accum):
            batch_rows = [train_rows[random.randrange(len(train_rows))] for _ in range(args.bs)]
            p_ids, p_val, t_canv, t_lens = collate_canvas_batch(
                batch_rows,
                tok,
                args.canvas_len,
                model.pad_token_id,
                model.eos_token_id,
                max_prompt_len=args.max_prompt_len,
                dev=dev,
            )
            with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                loss, m = mid_cpet_jepa_step(
                    model,
                    p_ids,
                    p_val,
                    t_canv,
                    t_lens,
                    phase=phase,
                    jepa_weight=args.jepa_weight,
                    draft_weight=args.draft_weight,
                    fp_weight=args.fp_weight,
                    use_ckpt=args.grad_ckpt,
                    elastic_span=args.elastic_span,
                    max_elastic_delta=args.max_elastic_delta,
                    batch_rows=batch_rows,
                    tok=tok,
                )
                loss = loss / args.grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            for k in step_m:
                step_m[k] += m[k] / args.grad_accum

        active_params = [p for p in all_params if p.requires_grad and p.grad is not None]
        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(active_params, 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(active_params, 1.0)
            opt.step()

        for k in hist:
            hist[k].append(step_m[k])

        if step % log_every == 0 or step == args.steps or step == 50 or step == phase1_steps:
            el = time.time() - t0
            sps = step / max(el, 1e-6)
            eta = (args.steps - step) / max(sps, 1e-6) / 60.0
            w = min(20, len(hist["ce"]))
            ce_m = sum(hist["ce"][-w:]) / w
            jp_m = sum(hist["jepa"][-w:]) / w
            c1_m = sum(hist["cos1"][-w:]) / w
            c2_m = sum(hist["cos2"][-w:]) / w
            dr_m = sum(hist["draft"][-w:]) / w
            os_m = hist["out_scale"][-1]
            vram = (torch.cuda.max_memory_allocated() / 1e9) if dev.type == "cuda" else 0.0
            print(
                f"[P{phase}] step {step:5d}/{args.steps} ce={ce_m:.4f} jepa={jp_m:.4f} "
                f"cos={c1_m:.3f}->{c2_m:.3f} draft={dr_m:.4f} scale={os_m:.3f} | "
                f"{sps:.2f} st/s vram={vram:.2f}GB eta {eta:.1f}m",
                flush=True,
            )

        if args.save_every and step % args.save_every == 0 and step < args.steps:
            w = min(20, len(hist["ce"]))
            st = {k: round(sum(hist[k][-w:]) / w, 4) for k in hist}
            save_mid_text_canvas(model, args.out, make_meta(step, st))

    w = min(20, len(hist["ce"]))
    final_stats = {k: round(sum(hist[k][-w:]) / w, 4) for k in hist}
    final_stats["elapsed_s"] = round(time.time() - t0, 1)
    save_mid_text_canvas(model, args.out, make_meta(args.steps, final_stats))
    print(f"saved {args.out}.pt ({time.time() - t0:.1f}s)", flush=True)


@torch.no_grad()
def cmd_eval_ppl(args):
    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, meta, amp_dtype, use_amp = load_mid_text_canvas(args.ckpt, dev)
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
        jepa_cos_sum = {k: 0.0 for k in ks}
        w_tot = 0.0

        rng_g = torch.Generator(device="cpu").manual_seed(999 if mask_mode == "t050" else 1001)
        for i0 in range(0, len(val_rows), args.bs):
            batch = val_rows[i0 : i0 + args.bs]
            p_ids, p_val, t_canv, t_lens = collate_canvas_batch(
                batch, tok, canvas_len, model.pad_token_id, model.eos_token_id, dev=dev
            )
            B, P = p_ids.shape
            M = t_canv.shape[1]
            if mask_p >= 1.0:
                is_masked = torch.ones((B, M), dtype=torch.bool, device=dev)
            else:
                is_masked = (torch.rand((B, M), generator=rng_g) < mask_p).to(dev)
                is_masked[:, 0] = True

            pos_i = torch.arange(M, device=dev).unsqueeze(0)
            content_m = is_masked & (pos_i < (t_lens.unsqueeze(1) + 1).clamp(max=M))
            c_in = torch.where(is_masked, torch.full_like(t_canv, model.mask_token_id), t_canv)

            with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                h_mid, H_low_p, H_low_c, mask4d, pos_ids, pos_emb = model.encode_lower(
                    p_ids, p_val, c_in, use_ckpt=False
                )
                _, _, H_clean_14_c, _, _, _ = model.encode_lower(p_ids, p_val, t_canv, use_ckpt=False)
                tgt_n = F.normalize(_unit_rms(H_clean_14_c).float(), dim=-1, eps=1e-6)

                all_s = {}
                if max_k > 0:
                    _, _, traj_s = model.core.run_steps(
                        H_low_c,
                        H_low_p,
                        p_val,
                        is_masked,
                        k_iters=max_k,
                        embed_fn=model.embed_tokens,
                        decode_fn=model.decode_logits,
                        return_all_s=True,
                    )
                    for idx_k, sk in enumerate(traj_s, start=1):
                        if idx_k in ce_sum:
                            all_s[idx_k] = sk

                for k in ks:
                    if k == 0:
                        H_mid_k = H_low_c
                        pred_n = F.normalize(_unit_rms(H_low_c).float(), dim=-1, eps=1e-6)
                    else:
                        H_mid_k = model.core.write_back(H_low_c, all_s[k])
                        pred_n = F.normalize(model.core.jepa_proj(all_s[k].float()), dim=-1, eps=1e-6)
                    cos_k = (pred_n * tgt_n).sum(dim=-1)
                    jepa_cos_sum[k] += float((cos_k * content_m.float()).sum().item())

                    U_c = model.encode_upper(h_mid, H_mid_k, P, M, mask4d, pos_ids, pos_emb, use_ckpt=False)
                    logits = model.decode_logits(U_c).float()
                    ce = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]), t_canv.reshape(-1), reduction="none"
                    ).view(B, M)
                    pred = logits.argmax(dim=-1)
                    ce_sum[k] += float((ce * content_m.float()).sum().item())
                    acc_sum[k] += float(((pred == t_canv) & content_m).float().sum().item())

            w_tot += float(content_m.float().sum().item())

        mode_res = {}
        line_parts = []
        for k in ks:
            ce_avg = ce_sum[k] / max(w_tot, 1.0)
            acc_avg = acc_sum[k] / max(w_tot, 1.0)
            cos_avg = jepa_cos_sum[k] / max(w_tot, 1.0)
            mode_res[str(k)] = {
                "ce": ce_avg,
                "ppl": math.exp(min(ce_avg, 20.0)),
                "tok_acc": acc_avg,
                "jepa_cos": cos_avg,
            }
            line_parts.append(f"K={k}:{ce_avg:.4f}({acc_avg*100:.1f}%,cos={cos_avg:.3f})")
        results[mask_mode] = mode_res
        print(f"[{mask_mode}] " + " | ".join(line_parts), flush=True)

    out_path = args.out or (args.ckpt + "_ppl.json")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump(results, open(out_path, "w", encoding="utf-8"), indent=1)
    print(f"wrote {out_path}", flush=True)


@torch.no_grad()
def cmd_eval_bench(args):
    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.arch == "mid":
        model, meta, amp_dtype, use_amp = load_mid_text_canvas(args.ckpt, dev)
    elif args.arch == "post":
        model, meta, amp_dtype, use_amp = load_text_canvas(args.ckpt, dev)
    else:
        raise ValueError(f"Unknown arch: {args.arch}")

    tok = AutoTokenizer.from_pretrained(meta.get("model_name", "Qwen/Qwen3-0.6B"))
    canvas_len = meta.get("canvas_len", 128)
    gsm8k_rows, mbpp_rows, mbpp_inpaint, json_cases = load_benchmark_suite(
        args.data_dir,
        tok,
        canvas_len,
        model.mask_token_id,
        model.eos_token_id,
        max_gsm8k=args.max_gsm8k,
        max_mbpp=args.max_mbpp,
        max_fim=args.max_fim,
        n_json=args.n_json,
    )
    print(
        f"[{args.arch}] Benchmarks: gsm8k={len(gsm8k_rows)}, mbpp={len(mbpp_rows)}, "
        f"mbpp_inpaint={len(mbpp_inpaint)}, json={len(json_cases)}",
        flush=True,
    )

    # Parse configs of form "mode:T:K" (e.g. "global_sc:8:0,global_sc:32:0,block_resc:8:4")
    grid = {}
    for spec in [s.strip() for s in args.configs.split(",") if s.strip()]:
        parts = spec.split(":")
        mode, T, K = parts[0], int(parts[1]), int(parts[2])
        bsize = int(parts[3]) if len(parts) > 3 else args.block_size
        spb = T if mode != "global_sc" else args.steps_per_block
        key = f"{mode}_T{T}_K{K}"
        r = evaluate_canvas_config(
            model,
            tok,
            gsm8k_rows,
            mbpp_rows,
            mbpp_inpaint,
            json_cases,
            T=T,
            K=K,
            canvas_len=canvas_len,
            bs=args.bs,
            dev=dev,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            decode_mode=mode,
            block_size=bsize,
            steps_per_block=spb,
            profile_bs1_n=args.profile_bs1_n,
            eval_exact_json=args.eval_exact_json,
        )
        grid[key] = r
        ex_str = (
            f" (exact={r['json_exact_valid']*100:5.1f}%/{r['json_exact_complete']*100:5.1f}%)"
            if "json_exact_valid" in r
            else ""
        )
        print(
            f"{key:22s} | gsm8k={r['gsm8k_em']*100:5.1f}% ({r['gsm8k_ok']}/{r['gsm8k_n']}) "
            f"| mbpp={r['mbpp_pass1']*100:5.1f}% (syn {r['mbpp_syntax']*100:4.1f}%) "
            f"| fim={r['mbpp_inpaint_pass1']*100:5.1f}% (syn {r['mbpp_inpaint_syntax']*100:4.1f}%) "
            f"| json={r['json_inpaint_valid']*100:5.1f}%/{r['json_inpaint_complete']*100:5.1f}%{ex_str} "
            f"| tok/s={r['gsm8k_batch_tok_s']} (bs1={r['bs1_tok_s']}, nfe={r['bs1_mean_nfe']}) ({r['elapsed_s']}s)",
            flush=True,
        )

    showcases = []
    if not args.no_showcases:
        showcases = collect_mid_showcases(
            model,
            tok,
            gsm8k_rows,
            mbpp_inpaint,
            canvas_len,
            dev,
            use_amp,
            amp_dtype,
            decode_mode="block_resc",
            K=args.showcase_k,
            block_size=args.block_size,
            steps_per_block=args.steps_per_block,
        )

    out_path = args.out or (args.ckpt + "_eval.json")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    payload = {"arch": args.arch, "meta": meta, "grid": grid, "showcases": showcases}
    json.dump(payload, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p_tr.add_argument("--data-dir", default="data_cache/text_canvas_mix")
    p_tr.add_argument("--out", default="ckpt/mid_tc_main")
    p_tr.add_argument("--split-layer", type=int, default=14)
    p_tr.add_argument("--phase1-steps", type=int, default=600)
    p_tr.add_argument("--steps", type=int, default=3000)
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
    p_tr.add_argument("--jepa-weight", type=float, default=0.15)
    p_tr.add_argument("--draft-weight", type=float, default=0.10)
    p_tr.add_argument("--fp-weight", type=float, default=0.0)
    p_tr.add_argument("--no-maxpool", dest="use_maxpool", action="store_false", default=True)
    p_tr.add_argument("--no-gate", dest="use_gate", action="store_false", default=True)
    p_tr.add_argument("--no-active-read", dest="use_active_read", action="store_false", default=True)
    p_tr.add_argument("--no-draft-fb", dest="use_draft_fb", action="store_false", default=True)
    p_tr.add_argument("--grad-ckpt", action="store_true", default=False)
    p_tr.add_argument("--resume", default=None, help="Checkpoint prefix to resume LoRA + core weights from")
    p_tr.add_argument("--elastic-span", action="store_true", default=False, help="Enable Elastic <MASK:N> <BLANK> span training")
    p_tr.add_argument("--max-elastic-delta", type=int, default=6)
    p_tr.add_argument("--save-every", type=int, default=1500)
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

    p_bn = sub.add_parser("eval_bench")
    p_bn.add_argument("--arch", choices=["mid", "post"], default="mid")
    p_bn.add_argument("--ckpt", required=True)
    p_bn.add_argument("--data-dir", default="data_cache/text_canvas_mix")
    p_bn.add_argument(
        "--configs",
        default="block_resc:8:0,block_resc:8:1,block_resc:8:4,block_resc:8:8,global_sc:32:4",
    )
    p_bn.add_argument("--block-size", type=int, default=16)
    p_bn.add_argument("--steps-per-block", type=int, default=8)
    p_bn.add_argument("--max-gsm8k", type=int, default=300)
    p_bn.add_argument("--max-mbpp", type=int, default=150)
    p_bn.add_argument("--max-fim", type=int, default=88)
    p_bn.add_argument("--n-json", type=int, default=30)
    p_bn.add_argument("--bs", type=int, default=16)
    p_bn.add_argument("--profile-bs1-n", type=int, default=12)
    p_bn.add_argument("--showcase-k", type=int, default=4)
    p_bn.add_argument("--eval-exact-json", action="store_true", default=False)
    p_bn.add_argument("--no-showcases", action="store_true")
    p_bn.add_argument("--out", default=None)
    p_bn.add_argument("--cpu", action="store_true")

    args = ap.parse_args()
    if args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "eval_ppl":
        cmd_eval_ppl(args)
    elif args.cmd == "eval_bench":
        cmd_eval_bench(args)
