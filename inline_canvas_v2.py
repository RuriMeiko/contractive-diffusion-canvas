"""InlineCanvas v2: Active-Retrieval Loop + Latent Thought JEPA + Streaming Working-Memory.

Algorithmic upgrades over InlineLatentCanvas v1:
  1. Active-Retrieval Loop: pre-projects prompt KV once, then each latent step k = 1..K
     dynamically queries the prompt from its *current* latent state s^(k-1) via read_q(s),
     making multi-hop pointer / call-chain tracing solvable in K steps rather than collapsing in 1.
  2. Tail-Only Contraction + Trajectory Supervision: eliminates early-K fp_loss collapse via
     (a) intermediate hop supervision on uncheatable `call_chain` execution, or
     (b) symmetric InfoNCE Latent Thought JEPA over sequential <think> milestones.
  3. Streaming Working-Memory (`tick_update`) to refresh canvas state as new code/tool output arrives.

  python inline_canvas_v2.py train_chain --steps 2000 --out ckpt/v2_callchain
  python inline_canvas_v2.py eval_chain  --ckpt ckpt/v2_callchain
  python inline_canvas_v2.py train_jepa  --steps 800 --no-lora --out ckpt/v2_jepa_p1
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

from canvas_v2 import EDGE_VOCAB, ContractiveCore, RMSNorm
from inline_canvas import _backbone_dtype, _encode_batch, _masked_ce, build_small_world_graph


class InlineCanvasV2(nn.Module):
    """Active-Retrieval contractive latent canvas with tail-only equilibrium & aux trajectory heads."""

    def __init__(
        self,
        d_llm: int = 1024,
        d_canvas: int = 256,
        heads: int = 8,
        n_local: int = 28,
        n_reg: int = 4,
        n_core: int = 2,
        k_sw: int = 12,
    ):
        super().__init__()
        assert d_canvas % heads == 0
        self.d_llm = d_llm
        self.d_canvas = d_canvas
        self.heads = heads
        self.hd = d_canvas // heads
        self.M = n_local + n_reg

        nbr, et = build_small_world_graph(n_local=n_local, n_reg=n_reg, k_sw=k_sw)
        self.register_buffer("nbr", nbr, persistent=False)
        self.register_buffer("etype", et, persistent=False)

        self.slot_emb = nn.Parameter(torch.randn(1, self.M, d_canvas) * 0.02)

        # Active prompt-only retrieval projections
        self.read_norm_h = RMSNorm(d_llm)
        self.read_norm_q = RMSNorm(d_canvas)
        self.read_q = nn.Linear(d_canvas, d_canvas, bias=False)
        self.read_k = nn.Linear(d_llm, d_canvas, bias=False)
        self.read_v = nn.Linear(d_llm, d_canvas, bias=False)
        self.read_out = nn.Linear(d_canvas, d_canvas, bias=False)

        # Contractive recurrent core (gate_proj bias -0.5 for responsive multi-step hops)
        self.core = ContractiveCore(d=d_canvas, heads=heads, edge_vocab=EDGE_VOCAB, n_blocks=n_core)
        nn.init.constant_(self.core.gate_proj.bias, -0.5)

        # Contextual gated write-back (ONLY w_out zero-initialized for exact initial identity)
        self.write_norm_h = RMSNorm(d_llm)
        self.write_norm_s = RMSNorm(d_canvas)
        self.write_q = nn.Linear(d_llm, d_canvas, bias=False)
        self.write_k = nn.Linear(d_canvas, d_canvas, bias=False)
        self.write_v = nn.Linear(d_canvas, d_canvas, bias=False)
        self.norm_ctx = RMSNorm(d_canvas)
        self.gate_k = nn.Linear(d_canvas, d_llm, bias=False)
        self.norm_gk = RMSNorm(d_llm)
        self.norm_gq = RMSNorm(d_llm)
        self.w_out = nn.Linear(d_canvas, d_llm, bias=False)
        nn.init.zeros_(self.w_out.weight)

        # Training-only trajectory heads (unused during write_back / generation)
        self.step_head = nn.Linear(d_canvas, 100)
        self.jepa_pred = nn.Sequential(
            RMSNorm(d_canvas),
            nn.Linear(d_canvas, d_canvas),
            nn.SiLU(),
            nn.Linear(d_canvas, d_llm),
        )

    def prepare_kv(self, h_mid: torch.Tensor, prompt_mask: torch.Tensor):
        B, T, _ = h_mid.shape
        h_in = self.read_norm_h(h_mid)
        K_p = self.read_k(h_in).view(B, T, self.heads, self.hd)
        V_p = self.read_v(h_in).view(B, T, self.heads, self.hd)
        has_prompt = prompt_mask.any(dim=1)[:, None, None, None]
        return K_p, V_p, has_prompt

    def active_read(
        self,
        s: torch.Tensor,
        K_p: torch.Tensor,
        V_p: torch.Tensor,
        prompt_mask: torch.Tensor,
        has_prompt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Query prompt KV cache from *current* latent state s."""
        B = s.shape[0]
        q = self.read_q(self.read_norm_q(s)).view(B, self.M, self.heads, self.hd)
        scores = torch.einsum("bmhd,bthd->bmht", q, K_p) / math.sqrt(self.hd)
        scores = scores.masked_fill(~prompt_mask[:, None, None, :], -1e4)
        attn = torch.softmax(scores.float(), dim=-1).to(V_p.dtype)
        attn = torch.where(has_prompt, attn, torch.zeros_like(attn))
        ctx = torch.einsum("bmht,bthd->bmhd", attn, V_p).reshape(B, self.M, self.d_canvas)
        return self.read_out(ctx), attn

    def _unit_rms(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(x.dtype)

    def think_active(
        self,
        h_mid: torch.Tensor,
        prompt_mask: torch.Tensor,
        k_iters: int,
        grad_iters: int | None = None,
        return_trajectory: bool = False,
        eps_halt: float = 0.0,
        return_attns: bool = False,
    ):
        """Run K active-retrieval + contractive core steps."""
        B = h_mid.shape[0]
        dev = h_mid.device
        s = self._unit_rms(self.slot_emb.to(h_mid.dtype).expand(B, -1, -1))
        if k_iters <= 0:
            traj = s.unsqueeze(1) if return_trajectory else None
            iters = torch.zeros(B, dtype=torch.long, device=dev)
            return (s, traj, iters, []) if return_attns else (s, traj, iters)

        K_p, V_p, has_prompt = self.prepare_kv(h_mid, prompt_mask)
        nbr = self.nbr.expand(B, -1, -1)
        et = self.etype.expand(B, -1, -1)
        slot_e = self.slot_emb.to(h_mid.dtype)

        if eps_halt > 0.0 and not torch.is_grad_enabled() and not return_trajectory and not return_attns:
            done_at = torch.full((B,), -1, dtype=torch.long, device=dev)
            s_out = s.clone()
            for it in range(1, k_iters + 1):
                r_k, _ = self.active_read(s, K_p, V_p, prompt_mask, has_prompt)
                s_next = self.core(s, r_k + slot_e, nbr, et)
                delta = (s_next.float() - s.float()).abs().amax(dim=(1, 2))
                s = s_next
                if it >= 2:
                    newly = (delta < eps_halt) & (done_at < 0)
                    if newly.any():
                        done_at[newly] = it
                        s_out[newly] = s[newly]
                    if (done_at >= 0).all():
                        break
            rem = done_at < 0
            if rem.any():
                s_out[rem] = s[rem]
                done_at[rem] = k_iters
            return s_out, None, done_at

        n_nograd = max(0, k_iters - grad_iters) if grad_iters is not None else 0
        traj = [] if return_trajectory else None
        attns = [] if return_attns else None
        for it in range(1, k_iters + 1):
            ctx = torch.no_grad() if it <= n_nograd else contextlib.nullcontext()
            with ctx:
                r_k, attn = self.active_read(s, K_p, V_p, prompt_mask, has_prompt)
                s = self.core(s, r_k + slot_e, nbr, et)
            if traj is not None:
                traj.append(s)
            if attns is not None:
                attns.append(attn)

        traj_t = torch.stack(traj, dim=1) if traj is not None else None
        iters = torch.full((B,), k_iters, dtype=torch.long, device=dev)
        return (s, traj_t, iters, attns) if return_attns else (s, traj_t, iters)

    def think_more(
        self,
        s_init: torch.Tensor,
        h_mid: torch.Tensor,
        prompt_mask: torch.Tensor,
        n_extra: int,
    ) -> torch.Tensor:
        """Continue n_extra steps purely in canvas workspace without re-running the backbone."""
        if n_extra <= 0:
            return s_init
        B = s_init.shape[0]
        K_p, V_p, has_prompt = self.prepare_kv(h_mid, prompt_mask)
        nbr = self.nbr.expand(B, -1, -1)
        et = self.etype.expand(B, -1, -1)
        slot_e = self.slot_emb.to(s_init.dtype)
        s = s_init
        for _ in range(n_extra):
            r_k, _ = self.active_read(s, K_p, V_p, prompt_mask, has_prompt)
            s = self.core(s, r_k + slot_e, nbr, et)
        return s

    def tick_update(
        self,
        s_prev: torch.Tensor,
        h_chunk: torch.Tensor,
        chunk_mask: torch.Tensor,
        k_tick: int = 2,
    ) -> torch.Tensor:
        """Streaming Working-Memory update against newly generated or tool-output tokens."""
        return self.think_more(s_prev, h_chunk, chunk_mask, k_tick)

    def write_back(self, h: torch.Tensor, s_canvas: torch.Tensor) -> torch.Tensor:
        B, T, _ = h.shape
        q = self.write_q(self.write_norm_h(h)).view(B, T, self.heads, self.hd)
        s_in = self.write_norm_s(s_canvas)
        k = self.write_k(s_in).view(B, self.M, self.heads, self.hd)
        v = self.write_v(s_in).view(B, self.M, self.heads, self.hd)

        scores = torch.einsum("bthd,bmhd->bthm", q, k) / math.sqrt(self.hd)
        attn = torch.softmax(scores.float(), dim=-1).to(v.dtype)
        ctx = torch.einsum("bthm,bmhd->bthd", attn, v).reshape(B, T, self.d_canvas)
        ctx_n = self.norm_ctx(ctx)

        key = self.norm_gk(self.gate_k(ctx_n))
        qry = self.norm_gq(h)
        g_raw = (key.float() * qry.float()).sum(dim=-1) / math.sqrt(self.d_llm)
        g = torch.sigmoid(g_raw.sign() * g_raw.abs().clamp_min(1e-6).sqrt()).unsqueeze(-1).to(h.dtype)
        return g * self.w_out(ctx_n)


def _locate_layers(backbone):
    base = backbone.base_model.model if hasattr(backbone, "base_model") and hasattr(backbone.base_model, "model") else backbone
    if hasattr(base, "model") and hasattr(base.model, "layers"):
        return base.model.layers, int(base.config.hidden_size)
    if hasattr(base, "layers"):
        d = int(getattr(base, "d_model", None) or base.config.hidden_size)
        return base.layers, d
    raise ValueError("Cannot locate decoder layers on backbone")


class QwenWithInlineCanvasV2(nn.Module):
    """Wraps frozen/LoRA Qwen3 (or TinyCausalLM) with Active-Retrieval InlineCanvasV2."""

    def __init__(
        self,
        model_or_name: str | nn.Module = "Qwen/Qwen3-0.6B",
        hook_layer: int | None = None,
        d_canvas: int = 256,
        heads: int = 8,
        n_local: int = 28,
        n_reg: int = 4,
        n_core: int = 2,
        use_lora: bool = False,
        lora_r: int = 16,
        lora_path: str | None = None,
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
        self.backbone.eval()

        layers, d_llm = _locate_layers(self.backbone)
        self.hook_layer = (len(layers) // 2 - 1) if hook_layer is None else hook_layer

        if use_lora:
            from peft import LoraConfig, PeftModel, get_peft_model

            if lora_path and os.path.exists(lora_path):
                self.backbone = PeftModel.from_pretrained(self.backbone, lora_path, is_trainable=False)
            else:
                upper = list(range(self.hook_layer + 1, len(layers)))
                cfg = LoraConfig(
                    r=lora_r,
                    lora_alpha=2 * lora_r,
                    target_modules=["q_proj", "v_proj", "o_proj"],
                    layers_to_transform=upper if upper else None,
                    lora_dropout=0.05,
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                self.backbone = get_peft_model(self.backbone, cfg)
            layers, _ = _locate_layers(self.backbone)

        self.canvas = InlineCanvasV2(
            d_llm=d_llm, d_canvas=d_canvas, heads=heads, n_local=n_local, n_reg=n_reg, n_core=n_core
        )
        first_p = next(self.backbone.parameters(), None)
        if first_p is not None:
            self.canvas.to(device=first_p.device, dtype=torch.float32)

        self._ctx: dict | None = None
        self._cached_s: torch.Tensor | None = None
        self._last_s: torch.Tensor | None = None
        self._last_traj: torch.Tensor | None = None
        self._last_iters: torch.Tensor | None = None
        self._last_h_mid: torch.Tensor | None = None
        self._last_pm: torch.Tensor | None = None
        self._hook = layers[self.hook_layer].register_forward_hook(self._on_layer)

    def _on_layer(self, module, inputs, output):
        if self._ctx is None or self._ctx.get("k_iters", 0) <= 0:
            return output

        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        h_f = h.float()
        B, T, _ = h.shape

        if self._ctx.get("reuse_cache", False) and self._cached_s is not None and T == 1:
            h_new = h + self.canvas.write_back(h_f, self._cached_s).to(h.dtype)
            return (h_new,) + output[1:] if is_tuple else h_new

        pm = self._ctx.get("prompt_mask")
        if pm is None:
            pm = torch.ones((B, T), dtype=torch.bool, device=h.device)

        s_c, traj, iters_used = self.canvas.think_active(
            h_f,
            pm,
            k_iters=int(self._ctx["k_iters"]),
            grad_iters=self._ctx.get("grad_iters"),
            return_trajectory=bool(self._ctx.get("return_trajectory", False)),
            eps_halt=float(self._ctx.get("eps_halt", 0.0)),
        )
        self._last_s = s_c
        self._last_traj = traj
        self._last_iters = iters_used
        self._last_h_mid = h_f.detach()
        self._last_pm = pm
        if self._ctx.get("reuse_cache", False):
            self._cached_s = s_c.detach()

        pos_idx = torch.arange(T, device=h.device).unsqueeze(0)
        last_p = torch.where(pm, pos_idx, -1).max(dim=1, keepdim=True).values
        write_mask = (pos_idx >= last_p) & (last_p >= 0)
        delta = self.canvas.write_back(h_f, s_c).to(h.dtype)
        h_new = h + delta * write_mask.unsqueeze(-1).to(h.dtype)
        return (h_new,) + output[1:] if is_tuple else h_new

    @contextlib.contextmanager
    def use_canvas(
        self,
        prompt_mask: torch.Tensor | None = None,
        k_iters: int = 8,
        grad_iters: int | None = None,
        return_trajectory: bool = False,
        eps_halt: float = 0.0,
        reuse_cache: bool = False,
    ):
        prev = self._ctx
        prev_cache = self._cached_s
        self._ctx = {
            "prompt_mask": prompt_mask,
            "k_iters": k_iters,
            "grad_iters": grad_iters,
            "return_trajectory": return_trajectory,
            "eps_halt": eps_halt,
            "reuse_cache": reuse_cache,
        }
        self._cached_s = None
        try:
            yield self
        finally:
            self._ctx = prev
            self._cached_s = prev_cache

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs):
        return self.backbone(input_ids=input_ids, attention_mask=attention_mask, **kwargs)

    @torch.no_grad()
    def generate_with_canvas(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        k_iters: int = 8,
        eps_halt: float = 0.0,
        **gen_kwargs,
    ):
        pm = attention_mask.bool() if attention_mask is not None else torch.ones_like(input_ids, dtype=torch.bool)
        with self.use_canvas(prompt_mask=pm, k_iters=k_iters, eps_halt=eps_halt, reuse_cache=True):
            return self.backbone.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)


# ----------------------------------------------------------------------------- Task 1: Uncheatable Call-Chain
_FN_POOL = [
    f"{a}{b}" for a in "fghpqrstvwxyz" for b in "0123456789"
]


def gen_call_chain_sample(rng: random.Random, depth: int = 6, n_distractors: int = 3) -> dict:
    """Generate a shuffled multi-hop Python call chain with non-commutative ops + distractors."""
    names = rng.sample(_FN_POOL, depth + n_distractors)
    chain = names[:depth]
    decoys = names[depth:]

    fn_defs = []
    # Build main chain: chain[0] -> chain[1] -> ... -> chain[depth-1]
    for i, name in enumerate(chain):
        op = rng.choice(["add", "sub", "mul2"])
        c = rng.randint(1, 9)
        if op == "add":
            expr = f"(x + {c}) % 100"
        elif op == "sub":
            expr = f"(x - {c} + 100) % 100"
        else:
            expr = f"(x * 2 + {c}) % 100"
        if i + 1 < depth:
            body = f"y = {expr}; return {chain[i + 1]}(y)"
        else:
            body = f"return {expr}"
        fn_defs.append(f"def {name}(x):\n    {body}")

    # Build distractors pointing to decoys/constants so 1-hop text scan cannot cheat
    for j, name in enumerate(decoys):
        c = rng.randint(1, 9)
        op = rng.choice(["add", "sub", "mul2"])
        expr = f"(x + {c}) % 100" if op == "add" else f"(x - {c} + 100) % 100" if op == "sub" else f"(x * 2 + {c}) % 100"
        if j + 1 < len(decoys) and rng.random() < 0.7:
            body = f"y = {expr}; return {decoys[j + 1]}(y)"
        else:
            body = f"return {expr}"
        fn_defs.append(f"def {name}(x):\n    {body}")

    rng.shuffle(fn_defs)
    code = "\n".join(fn_defs)
    x0 = rng.randint(1, 49)

    env = {"__builtins__": {}}
    exec(code, env, env)
    ans = int(env[chain[0]](x0))

    # Trace hop-by-hop ground truth by inspecting intermediate calls in reverse/forward order:
    milestones = []
    val = x0
    # Parse exact operations by executing sub-expressions from chain[i] definitions
    body_map = {d.split("(")[0].split()[1]: d.split("\n")[1].strip() for d in fn_defs}
    for i, fn in enumerate(chain):
        line = body_map[fn]
        if "y = " in line:
            expr = line.split("y = ")[1].split(";")[0]
        else:
            expr = line.replace("return ", "")
        val = int(eval(expr, {"__builtins__": {}}, {"x": val}))
        milestones.append(val)
    assert milestones[-1] == ans

    prompt = (
        "Trace the exact call chain in this Python code and reply with ONLY the final integer value.\n"
        f"```python\n{code}\n```\nCompute: {chain[0]}({x0})\nAnswer:"
    )
    return {"prompt": prompt, "target": f" {ans}", "ans": ans, "milestones": milestones, "depth": depth}


def call_chain_loss(
    wrapper: QwenWithInlineCanvasV2,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    prompt_mask: torch.Tensor,
    labels: torch.Tensor,
    milestones: torch.Tensor,
    depth: int,
    step_weight: float = 0.5,
    fp_weight: float = 0.05,
    backward_scale: float | None = None,
):
    """Single-backbone-pass loss: final CE(K=depth) + intermediate hop CE + 2-step tail contraction."""
    shift_labels = labels[:, 1:].contiguous()
    with wrapper.use_canvas(prompt_mask=prompt_mask, k_iters=depth, return_trajectory=True, reuse_cache=False):
        out = wrapper(input_ids=input_ids, attention_mask=attn_mask)
        s_d = wrapper._last_s
        traj = wrapper._last_traj
        h_mid = wrapper._last_h_mid
        pm = wrapper._last_pm

    ce_loss = _masked_ce(out.logits[:, :-1, :], shift_labels)
    step_logits = wrapper.canvas.step_head(traj)  # [B, depth, M, 100] -> slot 0 holds traced state
    step_loss = F.cross_entropy(step_logits[:, :, 0, :].reshape(-1, 100), milestones.reshape(-1))

    s_tail = wrapper.canvas.think_more(s_d, h_mid, pm, n_extra=2)
    fp_loss = (s_tail.float() - s_d.detach().float()).pow(2).mean()

    total = ce_loss + step_weight * step_loss + fp_weight * fp_loss
    if backward_scale is not None:
        (total * backward_scale).backward()
    return total, {
        "ce": float(ce_loss.detach()),
        "step": float(step_loss.detach()),
        "fp": float(fp_loss.detach()),
    }


# ----------------------------------------------------------------------------- Task 2: DeepSeek Thought-JEPA
def _split_text_chunks(text: str, n_chunks: int = 8) -> list[str]:
    text = text.strip()
    L = len(text)
    if L <= n_chunks:
        return [text] * n_chunks
    chunks = []
    for k in range(n_chunks):
        s = (k * L) // n_chunks
        e = ((k + 1) * L) // n_chunks
        chunks.append(text[s:e] or text[-1:])
    return chunks


@torch.no_grad()
def prepare_deepseek_jepa_cache(
    data_dir: str,
    tok,
    backbone,
    hook_layer: int,
    dev: torch.device,
    max_train: int = 2000,
    max_val: int = 200,
    n_chunks: int = 8,
    max_prompt_tokens: int = 512,
    max_target_tokens: int = 256,
) -> tuple[dict, dict]:
    """Stream DeepSeek-V4.1-Flash coding trajectories and cache frozen mid-layer <think> embeddings."""
    os.makedirs(data_dir, exist_ok=True)
    tr_p = os.path.join(data_dir, "jepa_train.pt")
    va_p = os.path.join(data_dir, "jepa_val.pt")
    if os.path.exists(tr_p) and os.path.exists(va_p):
        tr = torch.load(tr_p, map_location="cpu", weights_only=True)
        va = torch.load(va_p, map_location="cpu", weights_only=True)
        if len(tr["prompts"]) >= max_train and len(va["prompts"]) >= max_val:
            return tr, va

    from datasets import load_dataset
    from train_inline_agent import format_chatml_prompt, is_val_instance

    layers, d_llm = _locate_layers(backbone)
    ds = load_dataset("Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill", split="train", streaming=True)

    captured_mid = {}

    def _cap(mod, inp, out):
        captured_mid["h"] = (out[0] if isinstance(out, tuple) else out).detach()

    h_handle = layers[hook_layer].register_forward_hook(_cap)

    tr_items, va_items = [], []
    try:
        for idx, row in enumerate(ds):
            if len(tr_items) >= max_train and len(va_items) >= max_val:
                break
            rid = str(row.get("id") or idx)
            is_va = is_val_instance(rid)
            if is_va and len(va_items) >= max_val:
                continue
            if (not is_va) and len(tr_items) >= max_train:
                continue

            inp = str(row.get("input") or "").strip()
            out_txt = str(row.get("output") or "").strip()
            m = re.search(r"<think>(.*?)</think>", out_txt, flags=re.S)
            if not inp or not m:
                continue
            think = m.group(1).strip()
            if len(think) < 120:
                continue
            target = re.sub(r"<think>.*?</think>", "", out_txt, flags=re.S).strip()
            if not target:
                continue
            t_ids = tok.encode(target, add_special_tokens=False)
            if len(t_ids) == 0 or len(t_ids) > max_target_tokens:
                continue

            prompt = format_chatml_prompt([("user", inp)])
            p_ids = tok.encode(prompt, add_special_tokens=False)
            if len(p_ids) > max_prompt_tokens:
                head = min(192, max_prompt_tokens // 3)
                tail = max_prompt_tokens - head
                prompt = tok.decode(p_ids[:head] + p_ids[-tail:], skip_special_tokens=False)

            chunks = _split_text_chunks(think, n_chunks=n_chunks)
            c_enc = tok(chunks, padding=True, truncation=True, max_length=96, return_tensors="pt", add_special_tokens=False)
            c_ids = c_enc["input_ids"].to(dev)
            c_mask = c_enc["attention_mask"].to(dev)
            backbone(input_ids=c_ids, attention_mask=c_mask)
            h_mid = captured_mid["h"].float()
            w = c_mask.unsqueeze(-1).float()
            emb = (h_mid * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
            emb = F.normalize(emb, dim=-1).to(torch.float16).cpu()

            item = (prompt, target, emb)
            (va_items if is_va else tr_items).append(item)
    finally:
        h_handle.remove()

    def _pack(items):
        return {
            "prompts": [x[0] for x in items],
            "targets": [x[1] for x in items],
            "z_chunks": torch.stack([x[2] for x in items], dim=0),
        }

    tr_d, va_d = _pack(tr_items), _pack(va_items)
    torch.save(tr_d, tr_p)
    torch.save(va_d, va_p)
    print(f"cached DeepSeek JEPA dataset: train={len(tr_items)} val={len(va_items)} z_shape={tuple(tr_d['z_chunks'].shape)}",
          flush=True)
    return tr_d, va_d


def jepa_infonce_loss(pred: torch.Tensor, target: torch.Tensor, tau: float = 0.1) -> tuple[torch.Tensor, float]:
    """Symmetric InfoNCE across both batch examples and sequential reasoning steps K."""
    B, K_steps, D = pred.shape
    p = F.normalize(pred.float().reshape(B * K_steps, D), dim=-1)
    t = F.normalize(target.float().reshape(B * K_steps, D), dim=-1)
    logits = torch.matmul(p, t.T) / tau
    labels = torch.arange(B * K_steps, device=logits.device)
    loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    acc = float((logits.argmax(dim=-1) == labels).float().mean())
    return loss, acc


def jepa_step_loss(
    wrapper: QwenWithInlineCanvasV2,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    prompt_mask: torch.Tensor,
    labels: torch.Tensor,
    z_chunks: torch.Tensor,
    jepa_weight: float = 0.4,
    fp_weight: float = 0.02,
    backward_scale: float | None = None,
):
    n_chunks = z_chunks.shape[1]
    shift_labels = labels[:, 1:].contiguous()
    with wrapper.use_canvas(prompt_mask=prompt_mask, k_iters=n_chunks, return_trajectory=True, reuse_cache=False):
        out = wrapper(input_ids=input_ids, attention_mask=attn_mask)
        s_k = wrapper._last_s
        traj = wrapper._last_traj
        h_mid = wrapper._last_h_mid
        pm = wrapper._last_pm

    ce_loss = _masked_ce(out.logits[:, :-1, :], shift_labels)
    pred_emb = wrapper.canvas.jepa_pred(traj.mean(dim=2))  # [B, K, d_llm]
    j_loss, j_acc = jepa_infonce_loss(pred_emb, z_chunks)

    # Tail-only contraction AFTER completing all n_chunks reasoning steps
    s_tail = wrapper.canvas.think_more(s_k, h_mid, pm, n_extra=2)
    fp_loss = (s_tail.float() - s_k.detach().float()).pow(2).mean()

    total = ce_loss + jepa_weight * j_loss + fp_weight * fp_loss
    if backward_scale is not None:
        (total * backward_scale).backward()
    return total, {"ce": float(ce_loss.detach()), "jepa": float(j_loss.detach()), "j_acc": j_acc, "fp": float(fp_loss.detach())}


# ----------------------------------------------------------------------------- CLI Training & Evaluation
def train_chain(args):
    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = _backbone_dtype(dev)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    wrapper = QwenWithInlineCanvasV2(
        args.model, hook_layer=args.hook_layer, d_canvas=args.d_canvas, heads=args.heads,
        use_lora=args.use_lora, lora_r=args.lora_r, dtype=dtype,
    ).to(dev)
    trainable = [p for p in wrapper.parameters() if p.requires_grad]
    print(f"InlineCanvasV2 call_chain trainable: {sum(p.numel() for p in trainable)/1e6:.2f}M on {dev}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    rng = random.Random(args.seed)
    t0 = time.time()
    stats = []
    log_every = 50 if args.steps > 50 else 5

    for step in range(1, args.steps + 1):
        depth = rng.randint(args.min_depth, args.max_depth)
        samples = [gen_call_chain_sample(rng, depth=depth, n_distractors=args.distractors) for _ in range(args.bs)]
        pairs = [(s["prompt"], s["target"]) for s in samples]
        ids, attn, pm, labels = _encode_batch(tok, pairs, dev)
        milestones = torch.tensor([s["milestones"] for s in samples], dtype=torch.long, device=dev)

        opt.zero_grad(set_to_none=True)
        loss, m = call_chain_loss(
            wrapper, ids, attn, pm, labels, milestones, depth=depth,
            step_weight=args.step_weight, fp_weight=args.fp_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        stats.append((float(loss.detach()), m["ce"], m["step"], m["fp"]))

        if step % log_every == 0 or step == args.steps:
            w = stats[-20:]
            avg = lambda idx: sum(x[idx] for x in w) / len(w)
            el = time.time() - t0
            print(f"step {step}/{args.steps} loss={avg(0):.4f} ce={avg(1):.4f} step_ce={avg(2):.4f} fp={avg(3):.5f} ({el:.1f}s)",
                  flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(wrapper.canvas.state_dict(), args.out + ".pt")
    json.dump(
        {"model": args.model, "hook_layer": wrapper.hook_layer, "d_canvas": args.d_canvas, "heads": args.heads,
         "use_lora": args.use_lora, "lora_r": args.lora_r, "steps": args.steps, "max_depth": args.max_depth},
        open(args.out + ".json", "w"),
    )
    print(f"saved {args.out}.pt", flush=True)


@torch.no_grad()
def eval_chain(args):
    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = _backbone_dtype(dev)
    meta = json.load(open(args.ckpt + ".json"))
    tok = AutoTokenizer.from_pretrained(meta["model"])
    wrapper = QwenWithInlineCanvasV2(
        meta["model"], hook_layer=meta["hook_layer"], d_canvas=meta["d_canvas"], heads=meta["heads"],
        use_lora=meta.get("use_lora", False), lora_r=meta.get("lora_r", 16), dtype=dtype,
    ).to(dev).eval()
    wrapper.canvas.load_state_dict(torch.load(args.ckpt + ".pt", map_location=dev, weights_only=True))

    ks = [int(x) for x in args.ks.split(",")]
    depths = [int(x) for x in args.depths.split(",")]
    results = {}
    for depth in depths:
        rng = random.Random(9100 + depth)
        samples = [gen_call_chain_sample(rng, depth=depth, n_distractors=args.distractors) for _ in range(args.count)]
        row = {}
        for k in ks:
            ok = 0
            for s in samples:
                ids = tok.encode(s["prompt"], return_tensors="pt", add_special_tokens=False).to(dev)
                out = wrapper.generate_with_canvas(
                    ids, k_iters=k, max_new_tokens=6, do_sample=False, pad_token_id=tok.eos_token_id
                )
                pred = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip().split()[0] if out.shape[1] > ids.shape[1] else ""
                if pred == str(s["ans"]):
                    ok += 1
            row[f"k{k}"] = ok / args.count
        results[f"depth_{depth}"] = row
        print(f"chain_depth={depth:2d} | " + " ".join(f"k{k}={row[f'k{k}']:.2f}" for k in ks), flush=True)
    json.dump(results, open(args.ckpt + "_eval.json", "w"), indent=1)


def train_jepa(args):
    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = _backbone_dtype(dev)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    wrapper = QwenWithInlineCanvasV2(
        args.model, hook_layer=args.hook_layer, d_canvas=args.d_canvas, heads=args.heads,
        use_lora=args.use_lora, lora_r=args.lora_r, dtype=dtype,
    ).to(dev)
    if args.init_ckpt and os.path.exists(args.init_ckpt + ".pt"):
        wrapper.canvas.load_state_dict(torch.load(args.init_ckpt + ".pt", map_location=dev, weights_only=True))
        print(f"loaded init canvas weights from {args.init_ckpt}.pt", flush=True)

    tr_d, _va_d = prepare_deepseek_jepa_cache(
        args.data_dir, tok, wrapper.backbone, wrapper.hook_layer, dev,
        max_train=args.max_train, max_val=args.max_val, n_chunks=args.n_chunks,
    )
    trainable = [p for p in wrapper.parameters() if p.requires_grad]
    print(f"InlineCanvasV2 JEPA trainable: {sum(p.numel() for p in trainable)/1e6:.2f}M (lora={args.use_lora}) on {dev}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    rng = random.Random(args.seed)
    t0 = time.time()
    hist = []
    N = len(tr_d["prompts"])
    log_every = 50 if args.steps > 50 else 5

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        tot_l, tot_ce, tot_j, tot_ja, tot_fp = 0.0, 0.0, 0.0, 0.0, 0.0
        for _ in range(args.grad_accum):
            idxs = [rng.randrange(N) for _ in range(args.bs)]
            pairs = [(tr_d["prompts"][i], tr_d["targets"][i]) for i in idxs]
            z_b = tr_d["z_chunks"][idxs].to(dev)
            ids, attn, pm, labels = _encode_batch(tok, pairs, dev)
            l, m = jepa_step_loss(
                wrapper, ids, attn, pm, labels, z_b,
                jepa_weight=args.jepa_weight, fp_weight=args.fp_weight,
                backward_scale=1.0 / args.grad_accum,
            )
            tot_l += float(l.detach()) / args.grad_accum
            tot_ce += m["ce"] / args.grad_accum
            tot_j += m["jepa"] / args.grad_accum
            tot_ja += m["j_acc"] / args.grad_accum
            tot_fp += m["fp"] / args.grad_accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        hist.append((tot_l, tot_ce, tot_j, tot_ja, tot_fp))

        if step % log_every == 0 or step == args.steps:
            w = hist[-20:]
            avg = lambda idx: sum(x[idx] for x in w) / len(w)
            el = time.time() - t0
            print(f"step {step}/{args.steps} loss={avg(0):.4f} ce={avg(1):.4f} jepa={avg(2):.4f} j_acc={avg(3):.2f} fp={avg(4):.5f} ({el:.1f}s)",
                  flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(wrapper.canvas.state_dict(), args.out + ".pt")
    if args.use_lora:
        wrapper.backbone.save_pretrained(args.out + "_lora")
    json.dump(
        {"model": args.model, "hook_layer": wrapper.hook_layer, "d_canvas": args.d_canvas, "heads": args.heads,
         "use_lora": args.use_lora, "lora_r": args.lora_r, "n_chunks": args.n_chunks, "steps": args.steps},
        open(args.out + ".json", "w"),
    )
    print(f"saved {args.out}.pt", flush=True)


@torch.no_grad()
def eval_jepa(args):
    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = _backbone_dtype(dev)
    meta = json.load(open(args.ckpt + ".json"))
    tok = AutoTokenizer.from_pretrained(meta["model"])
    lora_dir = args.ckpt + "_lora"
    wrapper = QwenWithInlineCanvasV2(
        meta["model"], hook_layer=meta["hook_layer"], d_canvas=meta["d_canvas"], heads=meta["heads"],
        use_lora=meta.get("use_lora", False), lora_r=meta.get("lora_r", 16),
        lora_path=lora_dir if os.path.exists(lora_dir) else None, dtype=dtype,
    ).to(dev).eval()
    wrapper.canvas.load_state_dict(torch.load(args.ckpt + ".pt", map_location=dev, weights_only=True))

    _tr, va_d = prepare_deepseek_jepa_cache(
        args.data_dir, tok, wrapper.backbone, wrapper.hook_layer, dev,
        max_train=1, max_val=args.max_val, n_chunks=meta.get("n_chunks", 8),
    )

    ks = [int(x) for x in args.ks.split(",")]
    N_va = min(args.max_val, len(va_d["prompts"]))
    res = {}
    for k in ks:
        tot_ce, tot_tok = 0.0, 0
        jepa_accs = []
        for s_idx in range(0, N_va, args.bs):
            e_idx = min(N_va, s_idx + args.bs)
            pairs = [(va_d["prompts"][i], va_d["targets"][i]) for i in range(s_idx, e_idx)]
            ids, attn, pm, labels = _encode_batch(tok, pairs, dev)
            shift_labels = labels[:, 1:].contiguous()
            flat_lbl = shift_labels.reshape(-1)
            valid = flat_lbl != -100
            n_tok = int(valid.sum())
            if n_tok == 0:
                continue
            with wrapper.use_canvas(prompt_mask=pm, k_iters=k, return_trajectory=(k > 0), reuse_cache=False):
                logits_all = wrapper(input_ids=ids, attention_mask=attn).logits[:, :-1, :]
                logits_v = logits_all.reshape(-1, logits_all.shape[-1])[valid].float()
                ce = float(F.cross_entropy(logits_v, flat_lbl[valid], reduction="sum"))
                if k > 0 and wrapper._last_traj is not None:
                    n_cmp = min(k, va_d["z_chunks"].shape[1])
                    pred_emb = wrapper.canvas.jepa_pred(wrapper._last_traj[:, :n_cmp].mean(dim=2))
                    z_sub = va_d["z_chunks"][s_idx:e_idx, :n_cmp].to(dev)
                    _, j_acc = jepa_infonce_loss(pred_emb, z_sub)
                    jepa_accs.append(j_acc)
            del logits_all, logits_v
            tot_ce += ce
            tot_tok += n_tok
        avg_ce = tot_ce / max(1, tot_tok)
        ppl = math.exp(min(avg_ce, 20.0))
        avg_jacc = sum(jepa_accs) / len(jepa_accs) if jepa_accs else None
        res[f"k{k}"] = {"ce": avg_ce, "ppl": ppl, "jepa_acc": avg_jacc}
        ja_s = f" | jepa_step_acc={avg_jacc:.3f}" if avg_jacc is not None else ""
        print(f"JEPA K={k:2d} | val_ce={avg_ce:.4f} ppl={ppl:6.2f}{ja_s}", flush=True)
    json.dump(res, open(args.ckpt + "_eval.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("train_chain", "eval_chain"):
        p = sub.add_parser(name)
        p.add_argument("--model", default="Qwen/Qwen3-0.6B")
        p.add_argument("--hook-layer", type=int, default=None)
        p.add_argument("--d-canvas", type=int, default=256)
        p.add_argument("--heads", type=int, default=8)
        p.add_argument("--use-lora", action="store_true", default=False)
        p.add_argument("--lora-r", type=int, default=16)
        p.add_argument("--steps", type=int, default=2000)
        p.add_argument("--bs", type=int, default=8)
        p.add_argument("--lr", type=float, default=3e-4)
        p.add_argument("--min-depth", type=int, default=3)
        p.add_argument("--max-depth", type=int, default=8)
        p.add_argument("--distractors", type=int, default=3)
        p.add_argument("--step-weight", type=float, default=0.5)
        p.add_argument("--fp-weight", type=float, default=0.05)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", default="ckpt/v2_callchain")
        p.add_argument("--ckpt", default="ckpt/v2_callchain")
        p.add_argument("--ks", default="0,1,2,4,6,8,12,16,20")
        p.add_argument("--depths", default="4,6,8,12,16")
        p.add_argument("--count", type=int, default=60)
        p.add_argument("--cpu", action="store_true")

    for name in ("train_jepa", "eval_jepa"):
        p = sub.add_parser(name)
        p.add_argument("--model", default="Qwen/Qwen3-0.6B")
        p.add_argument("--data-dir", default="data_cache/ds_jepa")
        p.add_argument("--hook-layer", type=int, default=None)
        p.add_argument("--d-canvas", type=int, default=256)
        p.add_argument("--heads", type=int, default=8)
        p.add_argument("--use-lora", action="store_true", default=False)
        p.add_argument("--no-lora", dest="use_lora", action="store_false")
        p.add_argument("--lora-r", type=int, default=16)
        p.add_argument("--init-ckpt", default=None)
        p.add_argument("--max-train", type=int, default=2000)
        p.add_argument("--max-val", type=int, default=200)
        p.add_argument("--n-chunks", type=int, default=8)
        p.add_argument("--steps", type=int, default=800)
        p.add_argument("--bs", type=int, default=4)
        p.add_argument("--grad-accum", type=int, default=2)
        p.add_argument("--lr", type=float, default=3e-4)
        p.add_argument("--jepa-weight", type=float, default=0.4)
        p.add_argument("--fp-weight", type=float, default=0.02)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", default="ckpt/v2_jepa_p1")
        p.add_argument("--ckpt", default="ckpt/v2_jepa_p1")
        p.add_argument("--ks", default="0,1,2,4,8,12,16")
        p.add_argument("--cpu", action="store_true")

    args = ap.parse_args()
    if args.cmd == "train_chain":
        train_chain(args)
    elif args.cmd == "eval_chain":
        eval_chain(args)
    elif args.cmd == "train_jepa":
        train_jepa(args)
    else:
        eval_jepa(args)


if __name__ == "__main__":
    main()
