"""Standalone 1-Body Unified `RecurrentQwenCanvasForCausalLM` HuggingFace Model.

Zero local-repo imports: can be copied directly into any exported HuggingFace model
directory and loaded anywhere via:
    AutoModelForCausalLM.from_pretrained(out_dir, trust_remote_code=True)

Supports both standard `Qwen3` (`0.6B/1.7B/4B/32B`) and hybrid `Qwen3.5/Qwen3.8-27B`
(`qwen3_5_text`: 3x Gated DeltaNet + 1x Full Attention cycle) with merged weights
and native contractive mid-layer recurrence bundled inside ONE `model.safetensors`.
"""
from __future__ import annotations

import os
import shutil

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Model,
    create_causal_mask,
    create_sliding_window_causal_mask,
)
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5TextModel,
    create_recurrent_attention_mask,
)


class _CanvasRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        n = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (n * self.weight.float()).to(x.dtype)


class RecurrentQwenCanvasConfig(PretrainedConfig):
    model_type = "recurrent_qwen_canvas"

    def __init__(
        self,
        base_model_type: str = "qwen3",
        base_config: dict | None = None,
        core_start: int = 10,
        core_end: int = 18,
        default_k_iters: int = 4,
        tie_word_embeddings: bool = True,
        **kwargs,
    ):
        self.base_model_type = base_model_type
        self.base_config = dict(base_config or {})
        self.core_start = int(core_start)
        self.core_end = int(core_end)
        self.default_k_iters = int(default_k_iters)
        if "hidden_size" not in kwargs and "hidden_size" in self.base_config:
            kwargs["hidden_size"] = self.base_config["hidden_size"]
        if "vocab_size" not in kwargs and "vocab_size" in self.base_config:
            kwargs["vocab_size"] = self.base_config["vocab_size"]
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)


class RecurrentQwenCanvasForCausalLM(PreTrainedModel, GenerationMixin):
    """Single-body HuggingFace CausalLM with native contractive mid-layer recurrence."""

    config_class = RecurrentQwenCanvasConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    supports_gradient_checkpointing = True

    def __init__(self, config: RecurrentQwenCanvasConfig):
        super().__init__(config)
        if config.base_model_type == "qwen3":
            text_cfg = Qwen3Config(**config.base_config)
            self.model = Qwen3Model(text_cfg)
        elif config.base_model_type == "qwen3_5_text":
            text_cfg = Qwen3_5TextConfig(**config.base_config)
            self.model = Qwen3_5TextModel(text_cfg)
        else:
            raise ValueError(f"Unsupported base_model_type: {config.base_model_type}")

        d = int(text_cfg.hidden_size)
        self.vocab_size = int(text_cfg.vocab_size)
        self.lm_head = nn.Linear(d, self.vocab_size, bias=False)

        self.canvas_norm_s = _CanvasRMSNorm(d)
        self.canvas_norm_c = _CanvasRMSNorm(d)
        self.canvas_norm_e = _CanvasRMSNorm(d)
        self.canvas_in_proj = nn.Linear(d, d, bias=False)
        self.canvas_gate_proj = nn.Linear(3 * d, d, bias=True)

        self.post_init()
        # Preserve exact K=1 identity & conservative equilibrium gate after post_init
        self._init_canvas_controller()

    def _init_canvas_controller(self):
        nn.init.zeros_(self.canvas_in_proj.weight)
        nn.init.constant_(self.canvas_gate_proj.bias, -2.0)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def _prepare_masks_and_rope(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor | None):
        B, T, _ = inputs_embeds.shape
        dev = inputs_embeds.device
        pos_1d = torch.arange(T, device=dev)

        if self.config.base_model_type == "qwen3_5_text":
            pos_4d = pos_1d.view(1, 1, -1).expand(4, B, -1)
            text_pos = pos_4d[0]
            rope_pos = pos_4d[1:]
            mask_kwargs = {
                "config": self.model.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": None,
                "position_ids": text_pos,
            }
            masks = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
            pos_emb = self.model.rotary_emb(inputs_embeds, rope_pos)
            return masks, text_pos, pos_emb

        pos_ids = pos_1d.unsqueeze(0).expand(B, -1)
        mask_kwargs = {
            "config": self.model.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": None,
            "position_ids": pos_ids,
        }
        masks = {"full_attention": create_causal_mask(**mask_kwargs)}
        if getattr(self.model, "has_sliding_layers", False):
            masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        pos_emb = self.model.rotary_emb(inputs_embeds, pos_ids)
        return masks, pos_ids, pos_emb

    def _run_layer_block(self, layer_indices: range, h: torch.Tensor, masks: dict, text_pos, pos_emb) -> torch.Tensor:
        cfg = self.model.config
        for i in layer_indices:
            lt = cfg.layer_types[i]
            h = self.model.layers[i](
                h,
                attention_mask=masks[lt],
                position_embeddings=pos_emb,
                position_ids=text_pos,
                cache=None,
                use_cache=False,
            )
        return h

    def _core_step(
        self,
        s: torch.Tensor,
        e: torch.Tensor,
        it: int,
        masks: dict,
        text_pos,
        pos_emb,
        with_grad: bool,
        use_ckpt: bool,
    ) -> torch.Tensor:
        if it == 1:
            x_in = s
        else:
            inj = self.canvas_in_proj(self.canvas_norm_e(e.float()).to(self.canvas_in_proj.weight.dtype))
            x_in = s + inj.to(s.dtype)

        core_rng = range(self.config.core_start, self.config.core_end)

        def _blk(inp: torch.Tensor) -> torch.Tensor:
            return self._run_layer_block(core_rng, inp, masks, text_pos, pos_emb)

        if with_grad:
            if use_ckpt and self.training:
                x_g = x_in if x_in.requires_grad else x_in.detach().requires_grad_(True)
                cand = checkpoint(_blk, x_g, use_reentrant=False)
            else:
                cand = _blk(x_in)
        else:
            with torch.no_grad():
                cand = _blk(x_in)

        if it == 1:
            return cand
        g_in = torch.cat(
            [self.canvas_norm_s(s.float()), self.canvas_norm_c(cand.float()), self.canvas_norm_e(e.float())], dim=-1
        ).to(self.canvas_gate_proj.weight.dtype)
        g = torch.sigmoid(self.canvas_gate_proj(g_in)).to(s.dtype)
        return (1.0 - g) * s + g * cand

    def tail_step(self, s: torch.Tensor, loop_ctx: tuple) -> torch.Tensor:
        e_det, masks, text_pos, pos_emb = loop_ctx
        return self._core_step(s, e_det, 2, masks, text_pos, pos_emb, with_grad=torch.is_grad_enabled(), use_ckpt=False)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        k_iters: int | None = None,
        return_trajectory: bool = False,
        grad_iters: int | None = None,
        use_ckpt: bool = False,
        freeze_prelude: bool = False,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        if inputs_embeds is None:
            inputs_embeds = self.model.embed_tokens(input_ids)

        k = self.config.default_k_iters if k_iters is None else max(1, int(k_iters))
        masks, text_pos, pos_emb = self._prepare_masks_and_rope(inputs_embeds, attention_mask)

        pre_rng = range(0, self.config.core_start)
        if freeze_prelude:
            with torch.no_grad():
                e = self._run_layer_block(pre_rng, inputs_embeds, masks, text_pos, pos_emb)
            e_ref = e.detach()
        else:
            e = self._run_layer_block(pre_rng, inputs_embeds, masks, text_pos, pos_emb)
            e_ref = e

        s = e_ref
        n_nograd = max(0, k - grad_iters) if (grad_iters is not None and torch.is_grad_enabled()) else 0
        traj = [] if return_trajectory else None

        for it in range(1, k + 1):
            wg = torch.is_grad_enabled() and (it > n_nograd)
            s = self._core_step(s, e_ref, it, masks, text_pos, pos_emb, with_grad=wg, use_ckpt=use_ckpt)
            if traj is not None:
                traj.append(s)

        coda_rng = range(self.config.core_end, len(self.model.layers))
        if self.training and use_ckpt and torch.is_grad_enabled():
            h_in = s if s.requires_grad else s.detach().requires_grad_(True)
            h_coda = checkpoint(
                lambda x: self._run_layer_block(coda_rng, x, masks, text_pos, pos_emb),
                h_in,
                use_reentrant=False,
            )
        else:
            h_coda = self._run_layer_block(coda_rng, s, masks, text_pos, pos_emb)

        h_out = self.model.norm(h_coda)
        logits = self.lm_head(h_out)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            flat_lbl = shift_labels.view(-1)
            valid = flat_lbl != -100
            if valid.any():
                loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1))[valid].float(), flat_lbl[valid])
            else:
                loss = logits.sum() * 0.0

        out = CausalLMOutputWithPast(loss=loss, logits=logits)
        if return_trajectory:
            out.trajectory = torch.stack(traj, dim=1)
            out.last_core_state = s
            out.loop_ctx = (e_ref, masks, text_pos, pos_emb)
        return out

    @torch.no_grad()
    def generate_with_loops(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        k_iters: int | None = None,
        max_new_tokens: int = 64,
        eos_token_id: int | None = None,
        temperature: float = 0.0,
    ) -> torch.Tensor:
        seq = input_ids
        mask = attention_mask if attention_mask is not None else torch.ones_like(seq)
        k = self.config.default_k_iters if k_iters is None else int(k_iters)
        for _ in range(max_new_tokens):
            logits = self.forward(input_ids=seq, attention_mask=mask, k_iters=k, use_ckpt=False).logits
            last = logits[:, -1, :].float()
            if temperature and temperature > 0.0:
                probs = torch.softmax(last / temperature, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            else:
                nxt = last.argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, nxt], dim=1)
            mask = torch.cat([mask, torch.ones_like(nxt)], dim=1)
            if eos_token_id is not None and (nxt == eos_token_id).all():
                break
        return seq

    @classmethod
    def from_base_model(
        cls,
        model_or_path: str | nn.Module,
        core_start: int | None = None,
        core_end: int | None = None,
        default_k_iters: int = 4,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "RecurrentQwenCanvasForCausalLM":
        if isinstance(model_or_path, str):
            base = AutoModelForCausalLM.from_pretrained(model_or_path, dtype=dtype)
        else:
            base = model_or_path

        mtype = getattr(base.config, "model_type", "")
        if mtype == "qwen3_5":
            src_text = base.model.language_model
            src_cfg = base.config.text_config
            base_mtype = "qwen3_5_text"
            tied = bool(getattr(base.config, "tie_word_embeddings", getattr(src_cfg, "tie_word_embeddings", True)))
        elif mtype == "qwen3_5_text":
            src_text = base.model
            src_cfg = base.config
            base_mtype = "qwen3_5_text"
            tied = bool(getattr(src_cfg, "tie_word_embeddings", True))
        elif mtype == "qwen3":
            src_text = base.model
            src_cfg = base.config
            base_mtype = "qwen3"
            tied = bool(getattr(src_cfg, "tie_word_embeddings", True))
        else:
            raise ValueError(f"Unsupported base model_type: {mtype}")

        n_layers = int(src_cfg.num_hidden_layers)
        if core_start is None or core_end is None:
            if base_mtype == "qwen3_5_text" and n_layers >= 32:
                # Align to complete 4-layer hybrid cycles [3x linear_attention + 1x full_attention]
                core_start, core_end = 24, 32
            elif base_mtype == "qwen3_5_text" and n_layers >= 8:
                core_start, core_end = 0, min(4, n_layers)
                if n_layers >= 8:
                    core_start, core_end = 4, 8
            else:
                core_start = max(1, n_layers // 3)
                core_end = min(n_layers - 1, core_start + max(2, n_layers // 4))

        cfg_dict = src_cfg.to_dict()
        unified_cfg = RecurrentQwenCanvasConfig(
            base_model_type=base_mtype,
            base_config=cfg_dict,
            core_start=core_start,
            core_end=core_end,
            default_k_iters=default_k_iters,
            tie_word_embeddings=tied,
        )
        unified = cls(unified_cfg).to(dtype=dtype)
        unified.model.load_state_dict(src_text.state_dict(), strict=True)
        unified.lm_head.load_state_dict(base.lm_head.state_dict(), strict=True)
        if unified.config.tie_word_embeddings:
            unified.tie_weights()
        unified._init_canvas_controller()
        return unified

    def export_unified_1body(self, out_dir: str, tokenizer=None) -> str:
        """Merge any LoRA if present and export a standalone 1-body HF model directory."""
        os.makedirs(out_dir, exist_ok=True)
        for stale in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
            p = os.path.join(out_dir, stale)
            if os.path.exists(p):
                os.remove(p)

        self.config.architectures = ["RecurrentQwenCanvasForCausalLM"]
        self.config.auto_map = {
            "AutoConfig": "modeling_recurrent_qwen.RecurrentQwenCanvasConfig",
            "AutoModelForCausalLM": "modeling_recurrent_qwen.RecurrentQwenCanvasForCausalLM",
        }
        shutil.copy2(os.path.abspath(__file__), os.path.join(out_dir, "modeling_recurrent_qwen.py"))
        self.save_pretrained(out_dir, safe_serialization=True)
        if tokenizer is not None:
            tokenizer.save_pretrained(out_dir)
        return out_dir


def unwrap_and_export_1body(model: nn.Module, out_dir: str, tokenizer=None) -> str:
    """Unwrap DDP / merge PEFT LoRA permanently into 1-body weights and export."""
    m = model.module if hasattr(model, "module") else model
    if hasattr(m, "merge_and_unload"):
        m = m.merge_and_unload()
    if m.config.tie_word_embeddings:
        m.tie_weights()
    return m.export_unified_1body(out_dir, tokenizer=tokenizer)
