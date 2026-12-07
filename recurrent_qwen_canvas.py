"""Mid-Layer Recurrent Qwen3 Canvas (`RecurrentQwenCanvas`).

Turns Qwen3's own middle transformer layers (e.g. layers 10..17 out of 28) into a
Contractive Equilibrium Canvas directly inside the LLM's pretrained manifold:
  1. Prelude (`0..core_start-1`) runs once (frozen) to encode prompt representations `e`.
  2. Recurrent Core (`core_start..core_end-1`) loops K times with:
     - Zero-initialized input injection `in_proj(norm_e(e))` for `k >= 2`
     - Conservative contractive convex update `s = (1 - g) * s + g * cand` (`gate_proj.bias = -2.0`)
     - Exact K=1 identity with base Qwen3 at initialization.
  3. Coda (`core_end..N-1`) + `norm` + `lm_head` decode the final equilibrium state.

  python recurrent_qwen_canvas.py train --steps 2000 --out ckpt/rec_qwen_chain
  python recurrent_qwen_canvas.py eval  --ckpt ckpt/rec_qwen_chain --depths 4,6,8,12,16
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3.modeling_qwen3 import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)

from canvas_v2 import RMSNorm
from inline_canvas import _backbone_dtype, _encode_batch, _masked_ce
from inline_canvas_v2 import gen_call_chain_sample


class RecurrentQwenCanvas(nn.Module):
    """Wraps Qwen3 with contractive mid-layer recurrence + LoRA on Core & Coda."""

    def __init__(
        self,
        model_or_name: str | nn.Module = "Qwen/Qwen3-0.6B",
        core_start: int = 10,
        core_end: int = 18,
        use_lora: bool = True,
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

        base = self._qwen_for_causal_lm()
        n_layers = len(base.model.layers)
        assert 0 <= core_start < core_end <= n_layers, f"invalid core slice [{core_start}, {core_end}) for {n_layers} layers"
        self.core_start = core_start
        self.core_end = core_end
        d_llm = int(base.config.hidden_size)
        self.d_llm = d_llm

        if use_lora:
            from peft import LoraConfig, PeftModel, get_peft_model

            if lora_path and os.path.exists(lora_path):
                self.backbone = PeftModel.from_pretrained(self.backbone, lora_path, is_trainable=False)
            else:
                adapt_layers = list(range(core_start, n_layers))
                cfg = LoraConfig(
                    r=lora_r,
                    lora_alpha=2 * lora_r,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                    layers_to_transform=adapt_layers,
                    lora_dropout=0.05,
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                self.backbone = get_peft_model(self.backbone, cfg)

        # Contractive equilibrium controller (fp32 for stability)
        self.norm_s = RMSNorm(d_llm)
        self.norm_c = RMSNorm(d_llm)
        self.norm_e = RMSNorm(d_llm)
        self.in_proj = nn.Linear(d_llm, d_llm, bias=False)
        nn.init.zeros_(self.in_proj.weight)
        self.gate_proj = nn.Linear(3 * d_llm, d_llm, bias=True)
        nn.init.constant_(self.gate_proj.bias, -2.0)

        # Training-only hop milestone probe
        self.step_head = nn.Linear(d_llm, 100)

        first_p = next(self.backbone.parameters(), None)
        if first_p is not None:
            for mod in (self.norm_s, self.norm_c, self.norm_e, self.in_proj, self.gate_proj, self.step_head):
                mod.to(device=first_p.device, dtype=torch.float32)

    def _qwen_for_causal_lm(self):
        if hasattr(self.backbone, "get_base_model"):
            try:
                return self.backbone.get_base_model()
            except Exception:
                pass
        if hasattr(self.backbone, "base_model") and hasattr(self.backbone.base_model, "model"):
            return self.backbone.base_model.model
        return self.backbone

    def ctrl_state_dict(self) -> dict[str, torch.Tensor]:
        mods = ("norm_s", "norm_c", "norm_e", "in_proj", "gate_proj", "step_head")
        return {f"{m}.{k}": v.detach().cpu() for m in mods for k, v in getattr(self, m).state_dict().items()}

    def load_ctrl_state_dict(self, sd: dict[str, torch.Tensor]):
        mods = ("norm_s", "norm_c", "norm_e", "in_proj", "gate_proj", "step_head")
        for m in mods:
            sub = {k[len(m) + 1 :]: v for k, v in sd.items() if k.startswith(m + ".")}
            getattr(self, m).load_state_dict(sub)

    def _prepare_masks_and_rope(self, model, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor | None):
        B, T, _ = inputs_embeds.shape
        pos_ids = torch.arange(T, device=inputs_embeds.device).unsqueeze(0).expand(B, -1)
        mask_kwargs = {
            "config": model.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": None,
            "position_ids": pos_ids,
        }
        masks = {"full_attention": create_causal_mask(**mask_kwargs)}
        if getattr(model, "has_sliding_layers", False):
            masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        pos_emb = model.rotary_emb(inputs_embeds, pos_ids)
        return masks, pos_ids, pos_emb

    def _run_layer_block(self, model, layers_idx: range, h: torch.Tensor, masks: dict, pos_ids, pos_emb):
        for i in layers_idx:
            lt = model.config.layer_types[i]
            h = model.layers[i](
                h,
                attention_mask=masks[lt],
                position_embeddings=pos_emb,
                position_ids=pos_ids,
                cache=None,
                use_cache=False,
            )
        return h

    def _core_step(
        self,
        model,
        s: torch.Tensor,
        e: torch.Tensor,
        it: int,
        masks: dict,
        pos_ids,
        pos_emb,
        with_grad: bool,
        use_ckpt: bool,
    ) -> torch.Tensor:
        if it == 1:
            x_in = s
        else:
            inj = self.in_proj(self.norm_e(e.float())).to(s.dtype)
            x_in = s + inj

        core_rng = range(self.core_start, self.core_end)

        def _block(inp: torch.Tensor) -> torch.Tensor:
            return self._run_layer_block(model, core_rng, inp, masks, pos_ids, pos_emb)

        if with_grad:
            if use_ckpt and self.training:
                if not x_in.requires_grad:
                    x_in = x_in.detach().requires_grad_(True)
                cand = checkpoint(_block, x_in, use_reentrant=False)
            else:
                cand = _block(x_in)
        else:
            with torch.no_grad():
                cand = _block(x_in)

        if it == 1:
            return cand
        g_in = torch.cat([self.norm_s(s.float()), self.norm_c(cand.float()), self.norm_e(e.float())], dim=-1)
        g = torch.sigmoid(self.gate_proj(g_in)).to(s.dtype)
        return (1.0 - g) * s + g * cand

    def forward_recurrent(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        k_iters: int = 4,
        return_trajectory: bool = False,
        grad_iters: int | None = None,
        use_ckpt: bool = True,
    ):
        causal_lm = self._qwen_for_causal_lm()
        model = causal_lm.model
        inputs_embeds = model.embed_tokens(input_ids)
        masks, pos_ids, pos_emb = self._prepare_masks_and_rope(model, inputs_embeds, attention_mask)

        # Prelude runs frozen
        with torch.no_grad():
            e = self._run_layer_block(model, range(0, self.core_start), inputs_embeds, masks, pos_ids, pos_emb)
        e_det = e.detach()

        s = e_det
        n_nograd = max(0, k_iters - grad_iters) if (grad_iters is not None and torch.is_grad_enabled()) else 0
        traj = [] if return_trajectory else None

        for it in range(1, k_iters + 1):
            wg = torch.is_grad_enabled() and (it > n_nograd)
            s = self._core_step(model, s, e_det, it, masks, pos_ids, pos_emb, with_grad=wg, use_ckpt=use_ckpt)
            if traj is not None:
                traj.append(s)

        # Coda + LM head
        coda_rng = range(self.core_end, len(model.layers))
        if self.training and use_ckpt and torch.is_grad_enabled():
            h_in = s if s.requires_grad else s.detach().requires_grad_(True)
            h_coda = checkpoint(
                lambda x: self._run_layer_block(model, coda_rng, x, masks, pos_ids, pos_emb),
                h_in,
                use_reentrant=False,
            )
        else:
            h_coda = self._run_layer_block(model, coda_rng, s, masks, pos_ids, pos_emb)

        h_out = model.norm(h_coda)
        logits = causal_lm.lm_head(h_out)
        traj_t = torch.stack(traj, dim=1) if traj is not None else None
        return logits, s, traj_t, (e_det, masks, pos_ids, pos_emb)

    def tail_step(self, s: torch.Tensor, ctx: tuple) -> torch.Tensor:
        e_det, masks, pos_ids, pos_emb = ctx
        model = self._qwen_for_causal_lm().model
        return self._core_step(model, s, e_det, 2, masks, pos_ids, pos_emb, with_grad=torch.is_grad_enabled(), use_ckpt=False)

    @torch.no_grad()
    def generate_recurrent(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        k_iters: int = 8,
        max_new_tokens: int = 6,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        seq = input_ids
        mask = attention_mask if attention_mask is not None else torch.ones_like(seq)
        for _ in range(max_new_tokens):
            logits, _, _, _ = self.forward_recurrent(seq, mask, k_iters=k_iters, use_ckpt=False)
            nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, nxt], dim=1)
            mask = torch.cat([mask, torch.ones_like(nxt)], dim=1)
            if eos_token_id is not None and (nxt == eos_token_id).all():
                break
        return seq


# ----------------------------------------------------------------------------- Call-Chain Loss & CLI
def recurrent_chain_loss(
    model: RecurrentQwenCanvas,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    prompt_mask: torch.Tensor,
    labels: torch.Tensor,
    milestones: torch.Tensor,
    depth: int,
    step_weight: float = 0.5,
    fp_weight: float = 0.05,
    grad_iters: int | None = None,
    backward_scale: float | None = None,
):
    logits, s_d, traj, ctx = model.forward_recurrent(
        input_ids, attn_mask, k_iters=depth, return_trajectory=True, grad_iters=grad_iters, use_ckpt=True
    )
    ce_loss = _masked_ce(logits[:, :-1, :], labels[:, 1:].contiguous())

    B = input_ids.shape[0]
    last_p = prompt_mask.long().sum(dim=1) - 1
    h_ans = traj[torch.arange(B, device=input_ids.device), :, last_p, :]  # [B, depth, D]
    step_logits = model.step_head(h_ans.float())
    step_loss = F.cross_entropy(step_logits.reshape(-1, 100), milestones.reshape(-1))

    s_tail = model.tail_step(s_d, ctx)
    fp_loss = (s_tail.float() - s_d.detach().float()).pow(2).mean()

    total = ce_loss + step_weight * step_loss + fp_weight * fp_loss
    if backward_scale is not None:
        (total * backward_scale).backward()
    return total, {"ce": float(ce_loss.detach()), "step": float(step_loss.detach()), "fp": float(fp_loss.detach())}


def train(args):
    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = _backbone_dtype(dev)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = RecurrentQwenCanvas(
        args.model, core_start=args.core_start, core_end=args.core_end,
        use_lora=args.use_lora, lora_r=args.lora_r, dtype=dtype,
    ).to(dev)

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"RecurrentQwenCanvas trainable: {sum(p.numel() for p in trainable)/1e6:.2f}M "
          f"(core={args.core_start}..{args.core_end-1}) on {dev}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    rng = random.Random(args.seed)
    t0 = time.time()
    hist = []
    log_every = 50 if args.steps > 50 else 5

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        tot_l, tot_ce, tot_st, tot_fp = 0.0, 0.0, 0.0, 0.0
        for _ in range(args.grad_accum):
            depth = rng.randint(args.min_depth, args.max_depth)
            samples = [gen_call_chain_sample(rng, depth=depth, n_distractors=args.distractors) for _ in range(args.bs)]
            pairs = [(s["prompt"], s["target"]) for s in samples]
            ids, attn, pm, labels = _encode_batch(tok, pairs, dev)
            milestones = torch.tensor([s["milestones"] for s in samples], dtype=torch.long, device=dev)

            loss, m = recurrent_chain_loss(
                model, ids, attn, pm, labels, milestones, depth=depth,
                step_weight=args.step_weight, fp_weight=args.fp_weight,
                grad_iters=args.grad_iters, backward_scale=1.0 / args.grad_accum,
            )
            tot_l += float(loss.detach()) / args.grad_accum
            tot_ce += m["ce"] / args.grad_accum
            tot_st += m["step"] / args.grad_accum
            tot_fp += m["fp"] / args.grad_accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        hist.append((tot_l, tot_ce, tot_st, tot_fp))

        if step % log_every == 0 or step == args.steps:
            w = hist[-20:]
            avg = lambda idx: sum(x[idx] for x in w) / len(w)
            el = time.time() - t0
            print(f"step {step}/{args.steps} loss={avg(0):.4f} ce={avg(1):.4f} step_ce={avg(2):.4f} fp={avg(3):.5f} ({el:.1f}s)",
                  flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(model.ctrl_state_dict(), args.out + ".pt")
    if args.use_lora:
        model.backbone.save_pretrained(args.out + "_lora")
    json.dump(
        {"model": args.model, "core_start": args.core_start, "core_end": args.core_end,
         "use_lora": args.use_lora, "lora_r": args.lora_r, "steps": args.steps},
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
    lora_dir = args.ckpt + "_lora"
    model = RecurrentQwenCanvas(
        meta["model"], core_start=meta["core_start"], core_end=meta["core_end"],
        use_lora=meta.get("use_lora", False), lora_r=meta.get("lora_r", 16),
        lora_path=lora_dir if os.path.exists(lora_dir) else None, dtype=dtype,
    ).to(dev).eval()
    model.load_ctrl_state_dict(torch.load(args.ckpt + ".pt", map_location=dev, weights_only=True))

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
                out = model.generate_recurrent(ids, k_iters=k, max_new_tokens=6, eos_token_id=tok.eos_token_id)
                pred = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip().split()[0] if out.shape[1] > ids.shape[1] else ""
                if pred == str(s["ans"]):
                    ok += 1
            row[f"k{k}"] = ok / args.count
        results[f"depth_{depth}"] = row
        print(f"rec_chain_depth={depth:2d} | " + " ".join(f"k{k}={row[f'k{k}']:.2f}" for k in ks), flush=True)
    json.dump(results, open(args.ckpt + "_eval.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "eval"):
        p = sub.add_parser(name)
        p.add_argument("--model", default="Qwen/Qwen3-0.6B")
        p.add_argument("--core-start", type=int, default=10)
        p.add_argument("--core-end", type=int, default=18)
        p.add_argument("--use-lora", action="store_true", default=True)
        p.add_argument("--no-lora", dest="use_lora", action="store_false")
        p.add_argument("--lora-r", type=int, default=16)
        p.add_argument("--steps", type=int, default=2000)
        p.add_argument("--bs", type=int, default=4)
        p.add_argument("--grad-accum", type=int, default=2)
        p.add_argument("--lr", type=float, default=2e-4)
        p.add_argument("--min-depth", type=int, default=3)
        p.add_argument("--max-depth", type=int, default=8)
        p.add_argument("--distractors", type=int, default=3)
        p.add_argument("--step-weight", type=float, default=0.5)
        p.add_argument("--fp-weight", type=float, default=0.05)
        p.add_argument("--grad-iters", type=int, default=None)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", default="ckpt/rec_qwen_chain")
        p.add_argument("--ckpt", default="ckpt/rec_qwen_chain")
        p.add_argument("--ks", default="1,2,4,6,8,12,16")
        p.add_argument("--depths", default="4,6,8,12,16")
        p.add_argument("--count", type=int, default=60)
        p.add_argument("--cpu", action="store_true")

    args = ap.parse_args()
    train(args) if args.cmd == "train" else evaluate(args)


if __name__ == "__main__":
    main()
