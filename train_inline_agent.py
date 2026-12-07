"""Stage A real-world training on SWE-bench/SWE-smith-trajectories (Claude 3.7 Sonnet, MIT).

Streams `resolved == True` multi-turn coding-agent trajectories, splits strictly by
`instance_id` (zero leakage), and trains Qwen3-0.6B + InlineLatentCanvas (layer 13)
+ lightweight upper-layer LoRA (layers 14..27) with CPET. Evaluates held-out perplexity
and greedy tool-call accuracy across K = 0, 1, 2, 4, 8, 16 latent iterations.

  python train_inline_agent.py train --steps 1500 --out ckpt/inline_agent_swesmith
  python train_inline_agent.py eval  --ckpt ckpt/inline_agent_swesmith --ks 0,1,2,4,8,16
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
import zlib

import torch
import torch.nn.functional as F

from inline_canvas import QwenWithInlineCanvas, _backbone_dtype, _encode_batch, cpet_inline_loss


def normalize_content(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item:
                    parts.append(str(item["content"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    return str(content)


def parse_messages(raw) -> list[dict]:
    if isinstance(raw, str):
        return json.loads(raw)
    return list(raw)


def _format_tool_call(tc: dict) -> tuple[str, str]:
    fn = tc.get("function") or {}
    name = str(fn.get("name") or tc.get("name") or "")
    raw_args = fn.get("arguments", tc.get("arguments", {}))
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            args = {"raw": raw_args}
    else:
        args = raw_args
    payload = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
    return f"<tool_call>\n{payload}\n</tool_call>", name


def format_assistant_target(msg: dict) -> tuple[str, str]:
    text = normalize_content(msg.get("content")).strip()
    tcs = msg.get("tool_calls") or []
    tool_name = "NONE"
    tc_strs = []
    for idx, tc in enumerate(tcs):
        s, name = _format_tool_call(tc)
        if idx == 0 and name:
            tool_name = name
        tc_strs.append(s)
    if tc_strs:
        joined = "\n".join(tc_strs)
        text = f"{text}\n{joined}".strip() if text else joined
    return text, tool_name


def is_val_instance(instance_id: str) -> bool:
    return (zlib.crc32(instance_id.encode("utf-8")) % 20) == 0


def _clip(s: str, max_chars: int) -> str:
    if len(s) <= max_chars:
        return s
    half = max_chars // 2
    return s[:half] + "\n...[truncated]...\n" + s[-half:]


def format_chatml_prompt(turns: list[tuple[str, str]]) -> str:
    parts = [f"<|im_start|>{role}\n{text}<|im_end|>\n" for role, text in turns]
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def extract_turns_from_trajectory(
    row: dict,
    tok,
    max_turns_per_traj: int = 6,
    max_prompt_tokens: int = 1024,
    max_target_tokens: int = 256,
) -> list[dict]:
    if row.get("resolved") is not True:
        return []
    msgs = parse_messages(row["messages"])
    if not msgs:
        return []

    sys_msg = next((_clip(normalize_content(m.get("content")).strip(), 350) for m in msgs if m.get("role") == "system"), "")
    first_user = next((_clip(normalize_content(m.get("content")).strip(), 1400) for m in msgs if m.get("role") == "user"), "")

    asst_indices = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
    if not asst_indices:
        return []

    # Evenly spaced sampling across trajectory steps for diversity
    if len(asst_indices) > max_turns_per_traj:
        step = len(asst_indices) / max_turns_per_traj
        asst_indices = [asst_indices[int(j * step)] for j in range(max_turns_per_traj)]

    iid = str(row.get("instance_id") or row.get("traj_id") or "")
    out = []
    for idx in asst_indices:
        target_text, tool_name = format_assistant_target(msgs[idx])
        if not target_text:
            continue
        t_ids = tok.encode(target_text, add_special_tokens=False)
        if len(t_ids) == 0 or len(t_ids) > max_target_tokens:
            continue

        ctx_turns: list[tuple[str, str]] = []
        if sys_msg:
            ctx_turns.append(("system", sys_msg))
        if first_user:
            ctx_turns.append(("user", first_user))

        recent_start = max(0, idx - 4)
        for j in range(recent_start, idx):
            m = msgs[j]
            r = m.get("role", "user")
            if r == "system" or (r == "user" and j <= 1):
                continue
            if r == "assistant":
                txt, _ = format_assistant_target(m)
            else:
                txt = normalize_content(m.get("content")).strip()
            if txt:
                ctx_turns.append((r, _clip(txt, 900)))

        prompt_text = format_chatml_prompt(ctx_turns)
        p_ids = tok.encode(prompt_text, add_special_tokens=False)
        if len(p_ids) > max_prompt_tokens:
            keep_head = min(256, max_prompt_tokens // 3)
            keep_tail = max_prompt_tokens - keep_head
            p_ids = p_ids[:keep_head] + p_ids[-keep_tail:]
            prompt_text = tok.decode(p_ids, skip_special_tokens=False)

        out.append({
            "instance_id": iid,
            "prompt": prompt_text,
            "target": target_text,
            "tool_name": tool_name,
            "source": "swesmith",
        })
    return out


def extract_deepseek_coding_row(
    row: dict,
    tok,
    max_prompt_tokens: int = 1024,
    max_target_tokens: int = 384,
) -> dict | None:
    """Extract a competitive-coding prompt + stripped solution (Latent Thought Compression)."""
    inp = str(row.get("input") or "").strip()
    out = str(row.get("output") or "").strip()
    if not inp or not out:
        return None
    target_text = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
    if not target_text:
        return None
    t_ids = tok.encode(target_text, add_special_tokens=False)
    if len(t_ids) == 0 or len(t_ids) > max_target_tokens:
        return None

    prompt_text = format_chatml_prompt([("user", inp)])
    p_ids = tok.encode(prompt_text, add_special_tokens=False)
    if len(p_ids) > max_prompt_tokens:
        keep_head = min(256, max_prompt_tokens // 3)
        keep_tail = max_prompt_tokens - keep_head
        p_ids = p_ids[:keep_head] + p_ids[-keep_tail:]
        prompt_text = tok.decode(p_ids, skip_special_tokens=False)

    return {
        "instance_id": str(row.get("id") or ""),
        "prompt": prompt_text,
        "target": target_text,
        "tool_name": "NONE",
        "source": "deepseek_code",
    }


def prepare_mixed_dataset(
    data_dir: str,
    tok,
    max_train: int = 6000,
    max_val: int = 200,
    code_ratio: float = 0.30,
    max_prompt_tokens: int = 1024,
    max_target_tokens: int = 384,
) -> tuple[list[dict], list[dict]]:
    """Build or load cached 70% SWE-smith (Claude) + 30% DeepSeek-V4.1-Flash Coding mix."""
    os.makedirs(data_dir, exist_ok=True)
    tr_path = os.path.join(data_dir, "train.jsonl")
    va_path = os.path.join(data_dir, "val.jsonl")
    if os.path.exists(tr_path) and os.path.exists(va_path):
        tr = [json.loads(line) for line in open(tr_path, encoding="utf-8")]
        va = [json.loads(line) for line in open(va_path, encoding="utf-8")]
        if len(tr) >= max_train and len(va) >= max_val:
            return tr[:max_train], va[:max_val]

    from datasets import load_dataset

    n_code_tr = int(round(max_train * code_ratio))
    n_swe_tr = max_train - n_code_tr
    n_code_va = int(round(max_val * code_ratio))
    n_swe_va = max_val - n_code_va

    swe_tr, swe_va = [], []
    if n_swe_tr > 0 or n_swe_va > 0:
        ds_swe = load_dataset("SWE-bench/SWE-smith-trajectories", split="tool", streaming=True)
        scanned = 0
        for row in ds_swe:
            scanned += 1
            if row.get("resolved") is not True:
                continue
            iid = str(row.get("instance_id") or row.get("traj_id") or scanned)
            val_b = is_val_instance(iid)
            if val_b and len(swe_va) >= n_swe_va:
                if len(swe_tr) >= n_swe_tr:
                    break
                continue
            if (not val_b) and len(swe_tr) >= n_swe_tr:
                if len(swe_va) >= n_swe_va:
                    break
                continue
            turns = extract_turns_from_trajectory(
                row, tok, max_turns_per_traj=6,
                max_prompt_tokens=max_prompt_tokens, max_target_tokens=max_target_tokens,
            )
            if val_b:
                swe_va.extend(turns[: n_swe_va - len(swe_va)])
            else:
                swe_tr.extend(turns[: n_swe_tr - len(swe_tr)])
            if len(swe_tr) >= n_swe_tr and len(swe_va) >= n_swe_va:
                break

    code_tr, code_va = [], []
    if n_code_tr > 0 or n_code_va > 0:
        ds_code = load_dataset("Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill",
                               split="train", streaming=True)
        for idx, row in enumerate(ds_code):
            rid = str(row.get("id") or idx)
            val_b = is_val_instance(rid)
            if val_b and len(code_va) >= n_code_va:
                if len(code_tr) >= n_code_tr:
                    break
                continue
            if (not val_b) and len(code_tr) >= n_code_tr:
                if len(code_va) >= n_code_va:
                    break
                continue
            item = extract_deepseek_coding_row(
                row, tok, max_prompt_tokens=max_prompt_tokens, max_target_tokens=max_target_tokens,
            )
            if item is None:
                continue
            if val_b:
                code_va.append(item)
            else:
                code_tr.append(item)
            if len(code_tr) >= n_code_tr and len(code_va) >= n_code_va:
                break

    tr_rows = swe_tr + code_tr
    va_rows = swe_va + code_va
    shuf = random.Random(0)
    shuf.shuffle(tr_rows)
    shuf.shuffle(va_rows)

    with open(tr_path, "w", encoding="utf-8") as f:
        for r in tr_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(va_path, "w", encoding="utf-8") as f:
        for r in va_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"prepared mixed dataset: train={len(tr_rows)} (swe={len(swe_tr)}, code={len(code_tr)}) "
          f"val={len(va_rows)} (swe={len(swe_va)}, code={len(code_va)})", flush=True)
    return tr_rows, va_rows


def _get_layers(backbone):
    base = backbone.base_model.model if hasattr(backbone, "base_model") and hasattr(backbone.base_model, "model") else backbone
    if hasattr(base, "model") and hasattr(base.model, "layers"):
        return base.model.layers
    if hasattr(base, "layers"):
        return base.layers
    raise ValueError("Cannot locate decoder layers")


def build_agent_model(
    model_or_name="Qwen/Qwen3-0.6B",
    hook_layer: int = 13,
    d_canvas: int = 256,
    heads: int = 8,
    use_lora: bool = True,
    lora_r: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    lora_path: str | None = None,
) -> QwenWithInlineCanvas:
    wrapper = QwenWithInlineCanvas(
        model_or_name, hook_layer=hook_layer, d_canvas=d_canvas, heads=heads, dtype=dtype
    )
    if use_lora:
        from peft import LoraConfig, PeftModel, get_peft_model

        if lora_path and os.path.exists(lora_path):
            wrapper.backbone = PeftModel.from_pretrained(wrapper.backbone, lora_path, is_trainable=False)
        else:
            n_layers = len(_get_layers(wrapper.backbone))
            upper = list(range(wrapper.hook_layer + 1, n_layers))
            cfg = LoraConfig(
                r=lora_r,
                lora_alpha=2 * lora_r,
                target_modules=["q_proj", "v_proj", "o_proj"],
                layers_to_transform=upper if upper else None,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
            )
            wrapper.backbone = get_peft_model(wrapper.backbone, cfg)
        # Re-bind hook cleanly on the underlying decoder layer if needed
        wrapper._hook.remove()
        wrapper._hook = _get_layers(wrapper.backbone)[wrapper.hook_layer].register_forward_hook(wrapper._on_layer)
    return wrapper


def _parse_tool_name(text: str) -> str:
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|$)", text, flags=re.S)
    if not m:
        return "NONE"
    try:
        obj = json.loads(m.group(1))
        return str(obj.get("name") or "NONE")
    except json.JSONDecodeError:
        m2 = re.search(r'"name"\s*:\s*"([^"]+)"', m.group(1))
        return m2.group(1) if m2 else "NONE"


def train(args):
    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = _backbone_dtype(dev)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    tr_rows, va_rows = prepare_mixed_dataset(
        args.data_dir, tok,
        max_train=args.max_train, max_val=args.max_val, code_ratio=args.code_ratio,
        max_prompt_tokens=args.max_prompt_tokens, max_target_tokens=args.max_target_tokens,
    )

    wrapper = build_agent_model(
        args.model, hook_layer=args.hook_layer, d_canvas=args.d_canvas, heads=args.heads,
        use_lora=args.use_lora, lora_r=args.lora_r, dtype=dtype,
    ).to(dev)
    trainable = [p for p in wrapper.parameters() if p.requires_grad]
    n_canvas = sum(p.numel() for p in wrapper.canvas.parameters()) / 1e6
    n_tot = sum(p.numel() for p in trainable) / 1e6
    print(f"Agent trainable: {n_tot:.2f}M (canvas={n_canvas:.2f}M, lora={n_tot - n_canvas:.2f}M) on {dev}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    warm = min(100, max(1, args.steps // 10))

    def lr_at(s):
        if s < warm:
            return args.lr * (s + 1) / warm
        prog = (s - warm) / max(1, args.steps - warm)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def save(step_now):
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        torch.save(wrapper.canvas.state_dict(), args.out + ".pt")
        if args.use_lora:
            wrapper.backbone.save_pretrained(args.out + "_lora")
        json.dump(
            {"model": args.model, "hook_layer": wrapper.hook_layer, "d_canvas": args.d_canvas,
             "heads": args.heads, "use_lora": args.use_lora, "lora_r": args.lora_r, "steps": step_now},
            open(args.out + ".json", "w"),
        )

    rng = random.Random(args.seed)
    t0 = time.time()
    losses, fps = [], []
    log_every = 50 if args.steps > 50 else 2

    for step in range(1, args.steps + 1):
        lr = lr_at(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_loss, step_fp = 0.0, 0.0
        for _ in range(args.grad_accum):
            batch = [tr_rows[rng.randrange(len(tr_rows))] for _ in range(args.bs)]
            pairs = [(b["prompt"], b["target"]) for b in batch]
            input_ids, attn_mask, prompt_mask, labels = _encode_batch(tok, pairs, dev)
            k1 = rng.randint(args.k_min, args.k_max)
            loss, metrics = cpet_inline_loss(
                wrapper, input_ids, attn_mask, prompt_mask, labels,
                k1=k1, grad_iters=args.grad_iters, k2_extra=args.k2_extra,
                backward_scale=1.0 / args.grad_accum,
            )
            step_loss += float(loss.detach()) / args.grad_accum
            step_fp += metrics["fp"] / args.grad_accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(step_loss)
        fps.append(step_fp)

        if step % log_every == 0 or step == args.steps:
            el = time.time() - t0
            avg_l = sum(losses[-20:]) / len(losses[-20:])
            avg_fp = sum(fps[-20:]) / len(fps[-20:])
            eta = (args.steps - step) / max(step / el, 1e-6) / 60
            print(f"step {step}/{args.steps} loss={avg_l:.4f} fp={avg_fp:.5f} | {step/el:.2f} step/s eta {eta:.1f}m",
                  flush=True)

        if args.save_every and step % args.save_every == 0 and step < args.steps:
            save(step)

    save(args.steps)
    print(f"saved {args.out}.pt ({time.time() - t0:.1f}s)", flush=True)


@torch.no_grad()
def evaluate(args):
    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = _backbone_dtype(dev)
    meta = json.load(open(args.ckpt + ".json"))
    tok = AutoTokenizer.from_pretrained(meta["model"])
    va_path = os.path.join(args.data_dir, "val.jsonl")
    if os.path.exists(va_path):
        va_rows = [json.loads(line) for line in open(va_path, encoding="utf-8")][: args.max_val]
    else:
        _, va_rows = prepare_mixed_dataset(
            args.data_dir, tok, max_train=1, max_val=args.max_val, code_ratio=args.code_ratio
        )

    lora_dir = args.ckpt + "_lora"
    wrapper = build_agent_model(
        meta["model"], hook_layer=meta["hook_layer"], d_canvas=meta["d_canvas"], heads=meta["heads"],
        use_lora=meta.get("use_lora", False), lora_r=meta.get("lora_r", 16), dtype=dtype,
        lora_path=lora_dir if os.path.exists(lora_dir) else None,
    ).to(dev).eval()
    wrapper.canvas.load_state_dict(torch.load(args.ckpt + ".pt", map_location=dev, weights_only=True))

    ks = [int(x) for x in args.ks.split(",")]
    gen_rows = [r for r in va_rows if r.get("source", "swesmith") == "swesmith"][: args.gen_eval]
    res = {}
    for k in ks:
        tot_loss, tot_tok = 0.0, 0
        src_loss = {"swesmith": 0.0, "deepseek_code": 0.0}
        src_tok = {"swesmith": 0, "deepseek_code": 0}
        for row in va_rows:
            ids, attn, pm, labels = _encode_batch(tok, [(row["prompt"], row["target"])], dev)
            shift_labels = labels[:, 1:].contiguous()
            flat_labels = shift_labels.reshape(-1)
            valid = flat_labels != -100
            n_tok = int(valid.sum())
            if n_tok == 0:
                continue
            with wrapper.use_canvas(prompt_mask=pm, k_iters=k, reuse_cache=False):
                logits_all = wrapper(input_ids=ids, attention_mask=attn).logits[:, :-1, :]
                logits_v = logits_all.reshape(-1, logits_all.shape[-1])[valid].float()
            ce = float(F.cross_entropy(logits_v, flat_labels[valid], reduction="sum"))
            del logits_all, logits_v
            tot_loss += ce
            tot_tok += n_tok
            src = row.get("source", "swesmith")
            if src in src_loss:
                src_loss[src] += ce
                src_tok[src] += n_tok
        avg_ce = tot_loss / max(1, tot_tok)
        ppl = math.exp(min(avg_ce, 20.0))
        swe_ppl = math.exp(min(src_loss["swesmith"] / max(1, src_tok["swesmith"]), 20.0)) if src_tok["swesmith"] else None
        code_ppl = math.exp(min(src_loss["deepseek_code"] / max(1, src_tok["deepseek_code"]), 20.0)) if src_tok["deepseek_code"] else None

        tool_ok = 0
        for row in gen_rows:
            p_ids = tok.encode(row["prompt"], return_tensors="pt", add_special_tokens=False).to(dev)
            out = wrapper.generate_with_canvas(
                p_ids, k_iters=k, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id
            )
            gen_txt = tok.decode(out[0, p_ids.shape[1]:], skip_special_tokens=False)
            if _parse_tool_name(gen_txt) == row["tool_name"]:
                tool_ok += 1
        tool_acc = tool_ok / max(1, len(gen_rows))
        res[f"k{k}"] = {"ce": avg_ce, "ppl": ppl, "swesmith_ppl": swe_ppl, "code_ppl": code_ppl, "tool_acc": tool_acc}
        sp_s = f" swe_ppl={swe_ppl:6.2f}" if swe_ppl is not None else ""
        cp_s = f" code_ppl={code_ppl:6.2f}" if code_ppl is not None else ""
        print(f"K={k:2d} | val_ce={avg_ce:.4f} ppl={ppl:6.2f}{sp_s}{cp_s} | tool_acc={tool_acc:.3f} ({tool_ok}/{len(gen_rows)})",
              flush=True)

    json.dump(res, open(args.ckpt + "_eval.json", "w"), indent=1)
    print(f"wrote {args.ckpt}_eval.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--data-dir", default="data_cache/swesmith_6k")
    ap.add_argument("--max-train", type=int, default=6000)
    ap.add_argument("--max-val", type=int, default=200)
    ap.add_argument("--code-ratio", type=float, default=0.30)
    ap.add_argument("--max-prompt-tokens", type=int, default=1024)
    ap.add_argument("--max-target-tokens", type=int, default=384)
    ap.add_argument("--hook-layer", type=int, default=13)
    ap.add_argument("--d-canvas", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--use-lora", action="store_true", default=True)
    ap.add_argument("--no-lora", dest="use_lora", action="store_false")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--k-min", type=int, default=2)
    ap.add_argument("--k-max", type=int, default=12)
    ap.add_argument("--grad-iters", type=int, default=3)
    ap.add_argument("--k2-extra", type=int, default=3)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="ckpt/inline_agent_swesmith")
    ap.add_argument("--ckpt", default="ckpt/inline_agent_swesmith")
    ap.add_argument("--ks", default="0,1,2,4,8,16")
    ap.add_argument("--gen-eval", type=int, default=40)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)
