"""Matched Autoregressive Causal LoRA Baseline on Qwen3-0.6B.

Trains a standard causal LoRA (r=32) on the EXACT same 12,000 mixed training split as
QwenTextCanvas / MidLayerQwenTextCanvas, and evaluates on the EXACT same held-out:
  1. GSM8K Math Exact Match (n=300) + batched & bs=1 tok/s and NFE profiling
  2. MBPP Python Full Generation Pass@1 & syntax validity (n=150)
  3. <MASK:N> Suffix-Clamped Python FIM (n=88):
       - Strict fixed-budget prefix-clamped causal completion (`fim_slot_clamped`)
       - Prompted causal FIM (`fim_prompted`) measuring suffix constraint compliance
  4. JSON Schema <MASK:N> Inpainting (n=30):
       - Strict <MASK:N> slot-clamped causal completion (`json_slot_clamped`)
       - Unconstrained greedy JSON generation (`json_free`)

Commands:
  python ar_baseline_qwen.py train --data-dir /content/data/text_canvas --steps 1500 --out /content/ckpt/ar_sft
  python ar_baseline_qwen.py eval  --ckpt /content/ckpt/ar_sft --data-dir /content/data/text_canvas --out /content/ckpt/ar_sft_eval.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from data_text_canvas import extract_gsm8k_num, prepare_text_canvas_dataset
from eval_text_canvas import _norm_num, _run_python_tests
from mid_text_canvas import load_benchmark_suite
from text_canvas import DEFAULT_EOS_ID, DEFAULT_MASK_ID, DEFAULT_PAD_ID


def build_ar_lora_model(
    model_or_name: str | nn.Module = "Qwen/Qwen3-0.6B",
    lora_r: int = 32,
    lora_path: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[nn.Module, int, int, int]:
    """Load Qwen3-0.6B with standard causal LoRA (r=32). Returns (model, pad_id, eos_id, mask_id)."""
    if isinstance(model_or_name, str):
        from transformers import AutoModelForCausalLM

        base = AutoModelForCausalLM.from_pretrained(model_or_name, dtype=dtype)
    else:
        base = model_or_name

    for p in base.parameters():
        p.requires_grad_(False)

    vocab_size = int(base.config.vocab_size)
    if vocab_size >= 151936:
        pad_id, eos_id, mask_id = DEFAULT_PAD_ID, DEFAULT_EOS_ID, DEFAULT_MASK_ID
    else:
        pad_id, eos_id, mask_id = vocab_size - 3, vocab_size - 2, vocab_size - 1

    from peft import LoraConfig, PeftModel, get_peft_model

    if lora_path and os.path.exists(lora_path):
        model = PeftModel.from_pretrained(base, lora_path, is_trainable=False)
    else:
        lcfg = LoraConfig(
            r=lora_r,
            lora_alpha=2 * lora_r,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lcfg)
    return model, pad_id, eos_id, mask_id


def collate_ar_sft_batch(
    rows: list[dict],
    tok,
    pad_id: int,
    eos_id: int,
    max_prompt_len: int = 256,
    max_target_len: int = 128,
    dev: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad causal SFT sequences; mask prompt & padding tokens with -100 in labels."""
    seqs, labs = [], []
    for r in rows:
        p = tok.encode(r["prompt"], add_special_tokens=False)
        if len(p) > max_prompt_len:
            p = p[-max_prompt_len:]
        if not p:
            p = [eos_id]
        t = tok.encode(r["target"], add_special_tokens=False)[: max_target_len - 1]
        t = t + [eos_id]
        seqs.append(p + t)
        labs.append([-100] * len(p) + t)

    B = len(seqs)
    L = max(len(s) for s in seqs)
    input_ids = torch.full((B, L), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((B, L), dtype=torch.long)
    labels = torch.full((B, L), -100, dtype=torch.long)
    for i, (s, lb) in enumerate(zip(seqs, labs)):
        ls = len(s)
        input_ids[i, :ls] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, :ls] = 1
        labels[i, :ls] = torch.tensor(lb, dtype=torch.long)

    return input_ids.to(dev), attn_mask.to(dev), labels.to(dev)


def ar_sft_loss_step(
    model: nn.Module,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Standard next-token cross-entropy loss ONLY on assistant target + EOS tokens."""
    out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), shift_labels.reshape(-1), ignore_index=-100)


def _sync_cuda(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


@torch.no_grad()
def greedy_generate_batch(
    model: nn.Module,
    prompt_id_lists: list[list[int]],
    pad_id: int,
    eos_id: int,
    max_new_tokens: int,
    dev: torch.device,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    stop_on_eos: bool = True,
) -> tuple[list[list[int]], int, float]:
    """Left-padded KV-cached greedy causal decoding.
    Returns (generated_token_id_lists, n_decode_steps_nfe, wall_clock_seconds)."""
    B = len(prompt_id_lists)
    P = max(len(x) for x in prompt_id_lists)
    input_ids = torch.full((B, P), pad_id, dtype=torch.long, device=dev)
    attn_mask = torch.zeros((B, P), dtype=torch.long, device=dev)
    for i, ids in enumerate(prompt_id_lists):
        lp = len(ids)
        input_ids[i, P - lp :] = torch.tensor(ids, dtype=torch.long, device=dev)
        attn_mask[i, P - lp :] = 1

    finished = torch.zeros(B, dtype=torch.bool, device=dev)
    gen_rows: list[list[int]] = [[] for _ in range(B)]

    _sync_cuda(dev)
    t0 = time.time()
    past_key_values = None
    cur_in = input_ids
    cur_mask = attn_mask
    nfe = 0

    for _ in range(max_new_tokens):
        with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
            out = model(
                input_ids=cur_in,
                attention_mask=cur_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
        nfe += 1
        past_key_values = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1)  # [B]
        for b in range(B):
            if not bool(finished[b].item()):
                tid = int(next_tok[b].item())
                if stop_on_eos and tid == eos_id:
                    finished[b] = True
                else:
                    gen_rows[b].append(tid)
        if stop_on_eos and bool(finished.all().item()):
            break
        cur_in = next_tok.unsqueeze(1)
        cur_mask = torch.cat([cur_mask, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=1)

    _sync_cuda(dev)
    elapsed = time.time() - t0
    return gen_rows, nfe, elapsed


def _split_mbpp_fim_parts(code: str) -> tuple[str, str, str] | None:
    """Split MBPP code into (prefix_with_def, middle_body, suffix_from_last_return)."""
    lines = code.splitlines()
    def_idx = next((i for i, ln in enumerate(lines) if ln.strip().startswith("def ") and ln.strip().endswith(":")), None)
    ret_idx = None
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].lstrip().startswith("return "):
            ret_idx = i
            break
    if def_idx is None or ret_idx is None or ret_idx <= def_idx + 1:
        return None
    prefix = "\n".join(lines[: def_idx + 1]) + "\n"
    body = "\n".join(lines[def_idx + 1 : ret_idx]) + "\n"
    suffix = "\n".join(lines[ret_idx:])
    return prefix, body, suffix


@torch.no_grad()
def evaluate_ar_model(
    model: nn.Module,
    tok,
    gsm8k_rows: list[dict],
    mbpp_rows: list[dict],
    mbpp_inpaint_cases: list[dict],
    json_cases: list[dict],
    pad_id: int,
    eos_id: int,
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    bs: int = 16,
    max_new_tokens: int = 128,
    max_prompt_len: int = 256,
    profile_bs1_n: int = 12,
) -> dict:
    """Evaluate causal AR LoRA on the exact matched Stage T suite + FIM/JSON suffix-clamping tests."""
    t_all = time.time()

    def _enc_p(s: str) -> list[int]:
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) > max_prompt_len:
            ids = ids[-max_prompt_len:]
        return ids if ids else [eos_id]

    # 1. GSM8K (n=300) + batched tok/s & NFE
    gsm_ok = 0
    gsm_gen_s = 0.0
    gsm_toks = 0
    gsm_nfe_batches = 0
    gsm_batches = 0
    gsm_samples = []

    for i0 in range(0, len(gsm8k_rows), bs):
        batch = gsm8k_rows[i0 : i0 + bs]
        p_lists = [_enc_p(r["prompt"]) for r in batch]
        gen_rows, nfe, dt = greedy_generate_batch(
            model, p_lists, pad_id, eos_id, max_new_tokens, dev, use_amp=use_amp, amp_dtype=amp_dtype
        )
        gsm_gen_s += dt
        gsm_nfe_batches += nfe
        gsm_batches += 1
        for b, r in enumerate(batch):
            gsm_toks += len(gen_rows[b])
            txt = tok.decode(gen_rows[b], skip_special_tokens=True).strip()
            pred_num = _norm_num(extract_gsm8k_num(txt))
            gold_num = _norm_num(r["answer_num"])
            hit = pred_num is not None and pred_num == gold_num
            gsm_ok += int(hit)
            if len(gsm_samples) < 3:
                gsm_samples.append({"question": r["question"], "gold": r["answer_num"], "pred": pred_num, "ok": hit, "output": txt})

    # Single-sample latency/throughput (bs=1)
    bs1_s = 0.0
    bs1_toks = 0
    bs1_nfe = 0
    n_prof = min(profile_bs1_n, len(gsm8k_rows))
    for i in range(n_prof):
        gen_rows, nfe, dt = greedy_generate_batch(
            model, [_enc_p(gsm8k_rows[i]["prompt"])], pad_id, eos_id, max_new_tokens, dev, use_amp=use_amp, amp_dtype=amp_dtype
        )
        bs1_s += dt
        bs1_nfe += nfe
        bs1_toks += len(gen_rows[0])

    # 2. MBPP full generation (n=150)
    mbpp_syn, mbpp_pass = 0, 0
    for i0 in range(0, len(mbpp_rows), bs):
        batch = mbpp_rows[i0 : i0 + bs]
        p_lists = [_enc_p(r["prompt"]) for r in batch]
        gen_rows, _, _ = greedy_generate_batch(
            model, p_lists, pad_id, eos_id, max_new_tokens, dev, use_amp=use_amp, amp_dtype=amp_dtype
        )
        for b, r in enumerate(batch):
            txt = tok.decode(gen_rows[b], skip_special_tokens=True).strip()
            syn, ok = _run_python_tests(txt, r["test_imports"], r["test_list"])
            mbpp_syn += int(syn)
            mbpp_pass += int(ok)

    # 3. <MASK:N> Suffix-Clamped Python FIM (n=88)
    # (a) Strict fixed-budget prefix-clamped causal completion: generate exactly N_body tokens, then append mandatory suffix
    fim_clamp_syn, fim_clamp_pass, fim_dup_return = 0, 0, 0
    fim_prompted_syn, fim_prompted_pass, fim_prompted_suf_match, fim_prompted_strict_pass = 0, 0, 0, 0
    fim_examples = []

    for r in mbpp_inpaint_cases:
        parts = _split_mbpp_fim_parts(r["code"])
        if parts is None:
            continue
        prefix, _, suffix = parts
        n_body = int(r["n_masked_body"])

        # (a) Strict slot-budget causal completion (AR cannot condition on right-hand suffix!)
        p_pre = _enc_p(r["prompt"] + prefix)
        gen_body_ids, _, _ = greedy_generate_batch(
            model, [p_pre], pad_id, eos_id, max_new_tokens=n_body, dev=dev,
            use_amp=use_amp, amp_dtype=amp_dtype, stop_on_eos=False,
        )
        body_txt = tok.decode(gen_body_ids[0], skip_special_tokens=True)
        stitched = prefix + body_txt + ("\n" if body_txt and not body_txt.endswith("\n") else "") + suffix
        syn_c, ok_c = _run_python_tests(stitched, r["test_imports"], r["test_list"])
        has_dup_ret = "return " in body_txt
        fim_clamp_syn += int(syn_c)
        fim_clamp_pass += int(ok_c)
        fim_dup_return += int(has_dup_ret)

        # (b) Prompted causal FIM (instruct AR to end with the exact mandatory suffix)
        suf_instr = (
            r["prompt"].replace(
                "<|im_end|>\n<|im_start|>assistant\n",
                f"\nYour implementation MUST end with the exact final line(s):\n{suffix}\n<|im_end|>\n<|im_start|>assistant\n",
            )
            + prefix
        )
        gen_free_ids, _, _ = greedy_generate_batch(
            model, [_enc_p(suf_instr)], pad_id, eos_id, max_new_tokens=max_new_tokens, dev=dev,
            use_amp=use_amp, amp_dtype=amp_dtype, stop_on_eos=True,
        )
        free_txt = prefix + tok.decode(gen_free_ids[0], skip_special_tokens=True)
        syn_f, ok_f = _run_python_tests(free_txt, r["test_imports"], r["test_list"])
        suf_ok = free_txt.rstrip().endswith(suffix.strip())
        fim_prompted_syn += int(syn_f)
        fim_prompted_pass += int(ok_f)
        fim_prompted_suf_match += int(suf_ok)
        fim_prompted_strict_pass += int(ok_f and suf_ok)

        if len(fim_examples) < 3:
            fim_examples.append(
                {
                    "task_id": r["task_id"],
                    "n_masked_body": n_body,
                    "suffix": suffix,
                    "slot_clamped_code": stitched,
                    "slot_clamped_syntax": syn_c,
                    "slot_clamped_pass": ok_c,
                    "slot_clamped_dup_return": has_dup_ret,
                    "prompted_suffix_match": suf_ok,
                    "prompted_pass": ok_f,
                }
            )

    # 4. JSON Schema <MASK:N> Inpainting (n=30)
    # (a) Strict <MASK:N> slot-clamped left-to-right completion (splicing mandatory schema literals)
    json_clamp_valid, json_clamp_complete = 0, 0
    json_free_valid, json_free_complete = 0, 0
    json_examples = []
    pat = re.compile(r"<MASK:(\d+)>")

    for r in json_cases:
        tmpl = r["template"]
        # (a) Strict slot-clamped L-to-R completion
        acc = ""
        pos = 0
        for m in pat.finditer(tmpl):
            acc += tmpl[pos : m.start()]
            n_m = int(m.group(1))
            gen_ids, _, _ = greedy_generate_batch(
                model, [_enc_p(r["prompt"] + acc)], pad_id, eos_id, max_new_tokens=n_m,
                dev=dev, use_amp=use_amp, amp_dtype=amp_dtype, stop_on_eos=False,
            )
            acc += tok.decode(gen_ids[0], skip_special_tokens=True)
            pos = m.end()
        acc += tmpl[pos:]

        v_c, comp_c = False, False
        try:
            obj = json.loads(acc)
            if isinstance(obj, dict):
                v_c = True
                if all(isinstance(obj.get(k), str) and len(obj[k].strip()) > 0 for k in ("plan", "tool", "target")):
                    comp_c = True
        except Exception:
            pass
        json_clamp_valid += int(v_c)
        json_clamp_complete += int(comp_c)

        # (b) Unconstrained greedy JSON generation (cannot obey <MASK:N> token-budget constraints)
        gen_free, _, _ = greedy_generate_batch(
            model, [_enc_p(r["prompt"])], pad_id, eos_id, max_new_tokens=max_new_tokens,
            dev=dev, use_amp=use_amp, amp_dtype=amp_dtype, stop_on_eos=True,
        )
        free_txt = tok.decode(gen_free[0], skip_special_tokens=True).strip()
        v_f, comp_f = False, False
        try:
            obj = json.loads(free_txt)
            if isinstance(obj, dict):
                v_f = True
                if all(isinstance(obj.get(k), str) and len(obj[k].strip()) > 0 for k in ("plan", "tool", "target")):
                    comp_f = True
        except Exception:
            pass
        json_free_valid += int(v_f)
        json_free_complete += int(comp_f)

        if len(json_examples) < 3:
            json_examples.append(
                {
                    "template": tmpl,
                    "slot_clamped_out": acc,
                    "slot_clamped_valid": v_c,
                    "free_out": free_txt,
                    "free_valid": v_f,
                }
            )

    n_gsm = len(gsm8k_rows)
    n_mbpp = len(mbpp_rows)
    n_fim = len(mbpp_inpaint_cases)
    n_json = len(json_cases)
    return {
        "gsm8k_em": gsm_ok / max(n_gsm, 1),
        "gsm8k_ok": gsm_ok,
        "gsm8k_n": n_gsm,
        "mbpp_pass1": mbpp_pass / max(n_mbpp, 1),
        "mbpp_pass_cnt": mbpp_pass,
        "mbpp_syntax": mbpp_syn / max(n_mbpp, 1),
        "mbpp_syntax_cnt": mbpp_syn,
        "mbpp_n": n_mbpp,
        "fim_slot_clamped_pass1": fim_clamp_pass / max(n_fim, 1),
        "fim_slot_clamped_pass_cnt": fim_clamp_pass,
        "fim_slot_clamped_syntax": fim_clamp_syn / max(n_fim, 1),
        "fim_slot_clamped_syntax_cnt": fim_clamp_syn,
        "fim_slot_clamped_dup_return_rate": fim_dup_return / max(n_fim, 1),
        "fim_prompted_pass1": fim_prompted_pass / max(n_fim, 1),
        "fim_prompted_syntax": fim_prompted_syn / max(n_fim, 1),
        "fim_prompted_suffix_exact": fim_prompted_suf_match / max(n_fim, 1),
        "fim_prompted_strict_pass1": fim_prompted_strict_pass / max(n_fim, 1),
        "fim_prompted_strict_pass_cnt": fim_prompted_strict_pass,
        "mbpp_inpaint_n": n_fim,
        "json_slot_clamped_valid": json_clamp_valid / max(n_json, 1),
        "json_slot_clamped_valid_cnt": json_clamp_valid,
        "json_slot_clamped_complete": json_clamp_complete / max(n_json, 1),
        "json_slot_clamped_complete_cnt": json_clamp_complete,
        "json_slot_clamped_violation_rate": 1.0 - (json_clamp_valid / max(n_json, 1)),
        "json_free_valid": json_free_valid / max(n_json, 1),
        "json_free_valid_cnt": json_free_valid,
        "json_free_complete": json_free_complete / max(n_json, 1),
        "json_inpaint_n": n_json,
        "gsm8k_batch_tok_s": round(gsm_toks / max(gsm_gen_s, 1e-6), 2),
        "gsm8k_mean_gen_toks": round(gsm_toks / max(n_gsm, 1), 2),
        "gsm8k_mean_nfe_batch": round(gsm_nfe_batches / max(gsm_batches, 1), 2),
        "bs1_tok_s": round(bs1_toks / max(bs1_s, 1e-6), 2),
        "bs1_mean_nfe": round(bs1_nfe / max(n_prof, 1), 2),
        "bs1_latency_s": round(bs1_s / max(n_prof, 1), 3),
        "elapsed_s": round(time.time() - t_all, 1),
        "examples": {"gsm8k": gsm_samples, "fim": fim_examples, "json": json_examples},
    }


def cmd_train(args):
    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    prepare_text_canvas_dataset(args.data_dir, tok, seed=42)
    train_rows = [json.loads(l) for l in open(os.path.join(args.data_dir, "train.jsonl"), encoding="utf-8")]
    print(f"[AR SFT] Loaded {len(train_rows)} train rows from {args.data_dir}", flush=True)

    bf16_ok = dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    use_amp = dev.type == "cuda"
    use_scaler = use_amp and (amp_dtype == torch.float16)
    backbone_dtype = amp_dtype if dev.type == "cuda" else torch.float32

    model, pad_id, eos_id, _ = build_ar_lora_model(args.model, lora_r=args.lora_r, dtype=backbone_dtype)
    model = model.to(dev)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    n_lora = sum(p.numel() for p in lora_params) / 1e6
    print(f"[AR SFT] Qwen3-0.6B Causal LoRA (r={args.lora_r}, {n_lora:.2f}M) on {dev} ({amp_dtype})", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    warm = min(150, max(1, args.steps // 10))

    def lr_scale(step_i: int) -> float:
        if step_i < warm:
            return (step_i + 1) / warm
        prog = (step_i - warm) / max(1, args.steps - warm)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    model.train()
    hist = []
    t0 = time.time()
    log_every = 100 if args.steps >= 200 else 10

    for step in range(1, args.steps + 1):
        opt.param_groups[0]["lr"] = args.lr * lr_scale(step - 1)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            batch_rows = [train_rows[random.randrange(len(train_rows))] for _ in range(args.bs)]
            inp, am, lab = collate_ar_sft_batch(
                batch_rows,
                tok,
                pad_id,
                eos_id,
                max_prompt_len=args.max_prompt_len,
                max_target_len=args.canvas_len,
                dev=dev,
            )
            with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                loss = ar_sft_loss_step(model, inp, am, lab) / args.grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.detach())

        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()

        hist.append(step_loss)
        if step % log_every == 0 or step == args.steps or step == 50:
            el = time.time() - t0
            sps = step / max(el, 1e-6)
            eta = (args.steps - step) / max(sps, 1e-6) / 60.0
            w = min(20, len(hist))
            lm = sum(hist[-w:]) / w
            vram = (torch.cuda.max_memory_allocated() / 1e9) if dev.type == "cuda" else 0.0
            print(
                f"[AR] step {step:5d}/{args.steps} ce={lm:.4f} | {sps:.2f} st/s vram={vram:.2f}GB eta {eta:.1f}m",
                flush=True,
            )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.save_pretrained(args.out + "_lora")
    meta = {
        "arch": "ar_causal_lora_qwen",
        "model_name": args.model,
        "lora_r": args.lora_r,
        "lora_params_m": round(n_lora, 3),
        "canvas_len": args.canvas_len,
        "steps": args.steps,
        "bs": args.bs,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "seed": args.seed,
        "final_loss": round(sum(hist[-20:]) / max(min(20, len(hist)), 1), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(meta, open(args.out + ".json", "w", encoding="utf-8"), indent=1)
    print(f"saved {args.out}_lora ({meta['elapsed_s']}s)", flush=True)


@torch.no_grad()
def cmd_eval(args):
    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    meta = json.load(open(args.ckpt + ".json", encoding="utf-8"))
    bf16_ok = dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    use_amp = dev.type == "cuda"
    backbone_dtype = amp_dtype if dev.type == "cuda" else torch.float32

    model_name = meta.get("model_name", "Qwen/Qwen3-0.6B")
    tok = AutoTokenizer.from_pretrained(model_name)
    model, pad_id, eos_id, mask_id = build_ar_lora_model(
        model_name, lora_r=meta.get("lora_r", 32), lora_path=args.ckpt + "_lora", dtype=backbone_dtype
    )
    model = model.to(dev).eval()

    canvas_len = meta.get("canvas_len", 128)
    gsm8k_rows, mbpp_rows, mbpp_inpaint, json_cases = load_benchmark_suite(
        args.data_dir,
        tok,
        canvas_len,
        mask_id,
        eos_id,
        max_gsm8k=args.max_gsm8k,
        max_mbpp=args.max_mbpp,
        max_fim=args.max_fim,
        n_json=args.n_json,
    )
    print(
        f"[AR EVAL] gsm8k={len(gsm8k_rows)}, mbpp={len(mbpp_rows)}, "
        f"fim={len(mbpp_inpaint)}, json={len(json_cases)}",
        flush=True,
    )
    res = evaluate_ar_model(
        model,
        tok,
        gsm8k_rows,
        mbpp_rows,
        mbpp_inpaint,
        json_cases,
        pad_id=pad_id,
        eos_id=eos_id,
        dev=dev,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        bs=args.bs,
        max_new_tokens=canvas_len,
        profile_bs1_n=args.profile_bs1_n,
    )
    print(
        f"[AR SFT] gsm8k={res['gsm8k_em']*100:.1f}% ({res['gsm8k_ok']}/{res['gsm8k_n']}) "
        f"| mbpp={res['mbpp_pass1']*100:.1f}% (syn {res['mbpp_syntax']*100:.1f}%) "
        f"| fim_clamped={res['fim_slot_clamped_pass1']*100:.1f}% (syn {res['fim_slot_clamped_syntax']*100:.1f}%, dup_ret {res['fim_slot_clamped_dup_return_rate']*100:.1f}%) "
        f"| fim_prompted_strict={res['fim_prompted_strict_pass1']*100:.1f}% (suf_ok {res['fim_prompted_suffix_exact']*100:.1f}%) "
        f"| json_clamped={res['json_slot_clamped_valid']*100:.1f}% (free {res['json_free_valid']*100:.1f}%) "
        f"| tok/s={res['gsm8k_batch_tok_s']} (bs1={res['bs1_tok_s']}, nfe={res['bs1_mean_nfe']})",
        flush=True,
    )
    out_path = args.out or (args.ckpt + "_eval.json")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump({"meta": meta, "results": res}, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p_tr.add_argument("--data-dir", default="data_cache/text_canvas_mix")
    p_tr.add_argument("--out", default="ckpt/ar_sft")
    p_tr.add_argument("--steps", type=int, default=1500)
    p_tr.add_argument("--bs", type=int, default=8)
    p_tr.add_argument("--grad-accum", type=int, default=2)
    p_tr.add_argument("--canvas-len", type=int, default=128)
    p_tr.add_argument("--max-prompt-len", type=int, default=256)
    p_tr.add_argument("--lora-r", type=int, default=32)
    p_tr.add_argument("--lr", type=float, default=2e-4)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--cpu", action="store_true")

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--ckpt", required=True)
    p_ev.add_argument("--data-dir", default="data_cache/text_canvas_mix")
    p_ev.add_argument("--max-gsm8k", type=int, default=300)
    p_ev.add_argument("--max-mbpp", type=int, default=150)
    p_ev.add_argument("--max-fim", type=int, default=88)
    p_ev.add_argument("--n-json", type=int, default=30)
    p_ev.add_argument("--bs", type=int, default=16)
    p_ev.add_argument("--profile-bs1-n", type=int, default=12)
    p_ev.add_argument("--out", default=None)
    p_ev.add_argument("--cpu", action="store_true")

    args = ap.parse_args()
    if args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "eval":
        cmd_eval(args)
