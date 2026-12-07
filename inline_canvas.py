"""Stage A: Native Inline Bottlenecked Latent Canvas for frozen Qwen3-0.6B.

Inserts a fixed M-slot (local + global register) small-world latent workspace inside
layer 13 of Qwen3-0.6B, reusing ContractiveCore from canvas_v2.py:
  1. Prompt-only causal cross-attention reads hidden states into M latent slots.
  2. ContractiveCore runs K recurrent iterations purely inside the M-slot workspace.
  3. Zero-initialized contextual gated cross-attention writes back ONLY at positions
     >= last_prompt_pos (and during KV-cached decode), preserving 100% strict causality,
     bit-for-bit initial identity with base Qwen3-0.6B, and prefill+decode parity.

  python inline_canvas.py train --steps 2000 --bs 8 --out ckpt/inline_canvas
  python inline_canvas.py eval  --ckpt ckpt/inline_canvas --count 100
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from canvas_v2 import (
    EDGE_VOCAB,
    E_DOWN,
    E_FROM_REG,
    E_LEFT,
    E_REG_REG,
    E_RIGHT,
    E_SELF,
    E_TO_REG,
    E_UP,
    ContractiveCore,
    RMSNorm,
)


def build_small_world_graph(n_local: int = 28, n_reg: int = 4, k_sw: int = 12):
    """Build fixed (1, M, K_sw) neighbor/edge-type tensors for M = n_local + n_reg slots."""
    M = n_local + n_reg
    nbr = torch.zeros((1, M, k_sw), dtype=torch.long)
    et = torch.zeros((1, M, k_sw), dtype=torch.long)

    for i in range(n_local):
        links = [
            (i, E_SELF),
            ((i - 1) % n_local, E_LEFT),
            ((i + 1) % n_local, E_RIGHT),
            ((i - 4) % n_local, E_UP),
            ((i + 4) % n_local, E_DOWN),
            (n_local + (i % n_reg), E_TO_REG),
        ]
        assert len(links) <= k_sw
        for k_idx, (j, t) in enumerate(links):
            nbr[0, i, k_idx] = j
            et[0, i, k_idx] = t

    for r in range(n_reg):
        u = n_local + r
        links = [(u, E_SELF)]
        links += [(i, E_FROM_REG) for i in range(n_local) if i % n_reg == r]
        if n_reg > 1:
            links.append((n_local + (r - 1) % n_reg, E_REG_REG))
        if n_reg > 2:
            links.append((n_local + (r + 1) % n_reg, E_REG_REG))
        assert len(links) <= k_sw, f"register degree {len(links)} > {k_sw}"
        for k_idx, (j, t) in enumerate(links):
            nbr[0, u, k_idx] = j
            et[0, u, k_idx] = t

    return nbr, et


class InlineLatentCanvas(nn.Module):
    """Bottlenecked contractive latent canvas with causal prompt read + zero-init gated write."""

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

        # Prompt-only causal read
        self.read_norm_h = RMSNorm(d_llm)
        self.read_norm_q = RMSNorm(d_canvas)
        self.read_q = nn.Linear(d_canvas, d_canvas, bias=False)
        self.read_k = nn.Linear(d_llm, d_canvas, bias=False)
        self.read_v = nn.Linear(d_llm, d_canvas, bias=False)
        self.read_out = nn.Linear(d_canvas, d_canvas, bias=False)

        # Contractive recurrent core (reused from Stage C)
        self.core = ContractiveCore(d=d_canvas, heads=heads, edge_vocab=EDGE_VOCAB, n_blocks=n_core)

        # Contextual gated write-back (ONLY w_out is zero-initialized)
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

    def read_prompt(self, h_mid: torch.Tensor, prompt_mask: torch.Tensor) -> torch.Tensor:
        """Cross-attend from M learnable slots to prompt positions ONLY."""
        B, T, _ = h_mid.shape
        q_in = self.read_norm_q(self.slot_emb).expand(B, -1, -1)
        h_in = self.read_norm_h(h_mid)

        q = self.read_q(q_in).view(B, self.M, self.heads, self.hd)
        k = self.read_k(h_in).view(B, T, self.heads, self.hd)
        v = self.read_v(h_in).view(B, T, self.heads, self.hd)

        scores = torch.einsum("bmhd,bthd->bmht", q, k) / math.sqrt(self.hd)
        scores = scores.masked_fill(~prompt_mask[:, None, None, :], -1e4)
        attn = torch.softmax(scores.float(), dim=-1).to(v.dtype)
        # Guard all-False prompt_mask rows
        has_prompt = prompt_mask.any(dim=1)[:, None, None, None]
        attn = torch.where(has_prompt, attn, torch.zeros_like(attn))
        ctx = torch.einsum("bmht,bthd->bmhd", attn, v).reshape(B, self.M, self.d_canvas)
        return self.slot_emb.to(ctx.dtype) + self.read_out(ctx)

    def think(
        self,
        e_canvas: torch.Tensor,
        k_iters: int,
        grad_iters: int | None = None,
        eps_halt: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run K contractive iterations purely inside the M-slot latent workspace."""
        B = e_canvas.shape[0]
        dev = e_canvas.device
        s = e_canvas * torch.rsqrt(e_canvas.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(e_canvas.dtype)
        if k_iters <= 0:
            return s, torch.zeros(B, dtype=torch.long, device=dev)

        nbr = self.nbr.expand(B, -1, -1)
        et = self.etype.expand(B, -1, -1)

        if eps_halt > 0.0 and not torch.is_grad_enabled():
            done_at = torch.full((B,), -1, dtype=torch.long, device=dev)
            s_out = s.clone()
            for it in range(1, k_iters + 1):
                s_next = self.core(s, e_canvas, nbr, et)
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
            return s_out, done_at

        n_nograd = max(0, k_iters - grad_iters) if grad_iters is not None else 0
        if n_nograd > 0:
            with torch.no_grad():
                for _ in range(n_nograd):
                    s = self.core(s, e_canvas, nbr, et)
        for _ in range(k_iters - n_nograd):
            s = self.core(s, e_canvas, nbr, et)
        return s, torch.full((B,), k_iters, dtype=torch.long, device=dev)

    def write_back(self, h: torch.Tensor, s_canvas: torch.Tensor) -> torch.Tensor:
        """Compute contextual gated residual delta for hidden states h."""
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


class QwenWithInlineCanvas(nn.Module):
    """Wraps a frozen causal LM (Qwen3-0.6B or dummy transformer) with InlineLatentCanvas."""

    def __init__(
        self,
        model_or_name: str | nn.Module = "Qwen/Qwen3-0.6B",
        hook_layer: int | None = None,
        d_canvas: int = 256,
        heads: int = 8,
        n_local: int = 28,
        n_reg: int = 4,
        n_core: int = 2,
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

        if hasattr(self.backbone, "model") and hasattr(self.backbone.model, "layers"):
            layers = self.backbone.model.layers
            d_llm = int(self.backbone.config.hidden_size)
        elif hasattr(self.backbone, "layers"):
            layers = self.backbone.layers
            d_llm = int(getattr(self.backbone, "d_model", None) or self.backbone.config.hidden_size)
        else:
            raise ValueError("Unsupported backbone architecture: cannot find decoder layers")

        self.hook_layer = (len(layers) // 2 - 1) if hook_layer is None else hook_layer
        self.canvas = InlineLatentCanvas(
            d_llm=d_llm, d_canvas=d_canvas, heads=heads, n_local=n_local, n_reg=n_reg, n_core=n_core
        )
        # Keep tiny 3.58M canvas in fp32 so Kaggle T4 (fp16) never underflows
        first_p = next(self.backbone.parameters(), None)
        if first_p is not None:
            self.canvas.to(device=first_p.device, dtype=torch.float32)

        self._ctx: dict | None = None
        self._cached_s: torch.Tensor | None = None
        self._last_s: torch.Tensor | None = None
        self._last_iters: torch.Tensor | None = None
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
        e_c = self.canvas.read_prompt(h_f, pm)
        s_c, iters_used = self.canvas.think(
            e_c,
            k_iters=int(self._ctx["k_iters"]),
            grad_iters=self._ctx.get("grad_iters"),
            eps_halt=float(self._ctx.get("eps_halt", 0.0)),
        )
        self._last_s = s_c
        self._last_iters = iters_used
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
        eps_halt: float = 0.0,
        reuse_cache: bool = False,
    ):
        prev = self._ctx
        prev_cache = self._cached_s
        self._ctx = {
            "prompt_mask": prompt_mask,
            "k_iters": k_iters,
            "grad_iters": grad_iters,
            "eps_halt": eps_halt,
            "reuse_cache": reuse_cache,
        }
        if not reuse_cache:
            self._cached_s = None
        else:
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


# ----------------------------------------------------------------------------- Verifiable Multi-Step Tasks
def gen_py_trace_sample(rng: random.Random, n_steps: int = 6) -> tuple[str, str]:
    """Generate a deterministic Python execution-trace task with exact integer answer 0..99."""
    vars_ = ["a", "b", "c", "d"]
    init = [rng.randint(1, 20) for _ in range(4)]
    lines = [f"{v} = {val}" for v, val in zip(vars_, init)]
    for _ in range(n_steps):
        op = rng.choice(["add", "sub", "mul", "if_add", "swap"])
        x, y = rng.sample(vars_, 2)
        c = rng.randint(1, 9)
        if op == "add":
            lines.append(f"{x} = ({x} + {y} + {c}) % 100")
        elif op == "sub":
            lines.append(f"{x} = ({x} - {y} + 100) % 100")
        elif op == "mul":
            lines.append(f"{x} = ({x} * {c} + {y}) % 100")
        elif op == "if_add":
            thresh = rng.randint(10, 60)
            lines.append(f"if {x} > {thresh}: {y} = ({y} + {c}) % 100")
        else:
            lines.append(f"{x}, {y} = {y}, ({x} + {c}) % 100")
    target_var = rng.choice(vars_)
    code = "\n".join(lines)
    env = {}
    exec(code, {"__builtins__": {}}, env)
    ans = int(env[target_var])
    prompt = (
        f"Trace this Python code carefully and reply with ONLY the final integer value of `{target_var}`.\n"
        f"```python\n{code}\n```\nAnswer:"
    )
    return prompt, f" {ans}"


def _encode_batch(tok, pairs: list[tuple[str, str]], device: torch.device):
    p_ids_list = [tok.encode(p, add_special_tokens=False) for p, _ in pairs]
    a_ids_list = [tok.encode(a, add_special_tokens=False) + [tok.eos_token_id] for _, a in pairs]
    seqs = [p + a for p, a in zip(p_ids_list, a_ids_list)]
    max_len = max(len(s) for s in seqs)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    B = len(seqs)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    prompt_mask = torch.zeros((B, max_len), dtype=torch.bool, device=device)
    labels = torch.full((B, max_len), -100, dtype=torch.long, device=device)

    for i, (p, a) in enumerate(zip(p_ids_list, a_ids_list)):
        lp, la = len(p), len(a)
        input_ids[i, : lp + la] = torch.tensor(p + a, dtype=torch.long, device=device)
        attn_mask[i, : lp + la] = 1
        prompt_mask[i, :lp] = True
        labels[i, lp : lp + la] = torch.tensor(a, dtype=torch.long, device=device)
    return input_ids, attn_mask, prompt_mask, labels


def _masked_ce(logits: torch.Tensor, shift_labels: torch.Tensor) -> torch.Tensor:
    flat_labels = shift_labels.reshape(-1)
    valid = flat_labels != -100
    if not valid.any():
        return logits.sum() * 0.0
    logits_v = logits.reshape(-1, logits.shape[-1])[valid].float()
    return F.cross_entropy(logits_v, flat_labels[valid])


def cpet_inline_loss(
    model: QwenWithInlineCanvas,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    prompt_mask: torch.Tensor,
    labels: torch.Tensor,
    k1: int,
    grad_iters: int = 4,
    k2_extra: int = 4,
    fp_weight: float = 0.05,
    backward_scale: float | None = None,
):
    """CPET loss for InlineLatentCanvas: Stage 1 (k1) + Stage 2 (k1+k2_extra) + fixed-point loss.
    When `backward_scale` is set, runs backward per stage to halve peak VRAM."""
    shift_labels = labels[:, 1:].contiguous()

    with model.use_canvas(prompt_mask=prompt_mask, k_iters=k1, grad_iters=grad_iters, reuse_cache=False):
        out1 = model(input_ids=input_ids, attention_mask=attn_mask)
        s1_det = model._last_s.detach()
    loss1 = _masked_ce(out1.logits[:, :-1, :], shift_labels)
    l1_val = float(loss1.detach())
    if backward_scale is not None:
        (0.5 * backward_scale * loss1).backward()
        del out1, loss1

    # Stage 2: run k1 + k2_extra iterations (with grad on final k2_extra) to enforce equilibrium
    with model.use_canvas(prompt_mask=prompt_mask, k_iters=k1 + k2_extra, grad_iters=k2_extra, reuse_cache=False):
        out2 = model(input_ids=input_ids, attention_mask=attn_mask)
        s2 = model._last_s
    loss2 = _masked_ce(out2.logits[:, :-1, :], shift_labels)
    l2_val = float(loss2.detach())

    fp_loss = (s2.float() - s1_det.float()).pow(2).mean()
    fp_val = float(fp_loss.detach())
    if backward_scale is not None:
        ((0.5 * loss2 + fp_weight * fp_loss) * backward_scale).backward()
        total_val = 0.5 * l1_val + 0.5 * l2_val + fp_weight * fp_val
        return torch.tensor(total_val, device=input_ids.device), {"loss1": l1_val, "loss2": l2_val, "fp": fp_val}

    loss = 0.5 * loss1 + 0.5 * loss2 + fp_weight * fp_loss
    return loss, {"loss1": l1_val, "loss2": l2_val, "fp": fp_val}


def _backbone_dtype(dev: torch.device) -> torch.dtype:
    if dev.type != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def train(args):
    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = _backbone_dtype(dev)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    wrapper = QwenWithInlineCanvas(
        args.model, hook_layer=args.hook_layer, d_canvas=args.d_canvas, heads=args.heads, dtype=dtype
    ).to(dev)
    trainable = [p for p in wrapper.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable) / 1e6
    print(f"InlineLatentCanvas trainable params: {n_train:.2f}M at layer {wrapper.hook_layer} on {dev}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    rng = random.Random(args.seed)
    t0 = time.time()
    losses = []
    log_every = 50 if args.steps > 50 else 5

    for step in range(1, args.steps + 1):
        pairs = [gen_py_trace_sample(rng, n_steps=rng.randint(3, args.train_depth)) for _ in range(args.bs)]
        input_ids, attn_mask, prompt_mask, labels = _encode_batch(tok, pairs, dev)
        k1 = rng.randint(args.k_min, args.k_max)

        opt.zero_grad(set_to_none=True)
        loss, metrics = cpet_inline_loss(
            wrapper, input_ids, attn_mask, prompt_mask, labels, k1=k1, grad_iters=args.grad_iters
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(float(loss.detach()))

        if step % log_every == 0 or step == args.steps:
            avg = sum(losses[-10:]) / len(losses[-10:])
            print(f"step {step}/{args.steps} loss={avg:.4f} fp={metrics['fp']:.5f} ({time.time() - t0:.1f}s)", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(wrapper.canvas.state_dict(), args.out + ".pt")
    json.dump(
        {"model": args.model, "hook_layer": wrapper.hook_layer, "d_canvas": args.d_canvas,
         "heads": args.heads, "steps": args.steps, "train_depth": args.train_depth},
        open(args.out + ".json", "w"),
    )
    print(f"saved {args.out}.pt", flush=True)


@torch.no_grad()
def evaluate(args):
    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = _backbone_dtype(dev)
    meta = json.load(open(args.ckpt + ".json"))
    tok = AutoTokenizer.from_pretrained(meta["model"])
    wrapper = QwenWithInlineCanvas(
        meta["model"], hook_layer=meta["hook_layer"], d_canvas=meta["d_canvas"], heads=meta["heads"], dtype=dtype
    ).to(dev).eval()
    wrapper.canvas.load_state_dict(torch.load(args.ckpt + ".pt", map_location=dev, weights_only=True))

    ks = [int(x) for x in args.ks.split(",")]
    depths = [int(x) for x in args.depths.split(",")]
    results = {}
    for depth in depths:
        rng = random.Random(9000 + depth)
        samples = [gen_py_trace_sample(rng, n_steps=depth) for _ in range(args.count)]
        row = {}
        for k in ks:
            ok = 0
            for prompt, target in samples:
                ids = tok.encode(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
                out = wrapper.generate_with_canvas(
                    ids, k_iters=k, max_new_tokens=6, do_sample=False, pad_token_id=tok.eos_token_id
                )
                pred = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip().split()[0] if out.shape[1] > ids.shape[1] else ""
                if pred == target.strip():
                    ok += 1
            row[f"k{k}"] = ok / args.count
        results[f"depth_{depth}"] = row
        print(f"depth={depth:2d} " + " ".join(f"k{k}={row[f'k{k}']:.2f}" for k in ks), flush=True)
    json.dump(results, open(args.ckpt + "_eval.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--hook-layer", type=int, default=None)
    ap.add_argument("--d-canvas", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--k-min", type=int, default=2)
    ap.add_argument("--k-max", type=int, default=12)
    ap.add_argument("--grad-iters", type=int, default=4)
    ap.add_argument("--train-depth", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="ckpt/inline_canvas")
    ap.add_argument("--ckpt", default="ckpt/inline_canvas")
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--ks", default="0,1,2,4,8,16,32")
    ap.add_argument("--depths", default="6,10,14")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)
