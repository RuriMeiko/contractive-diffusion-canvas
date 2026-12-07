"""2x RTX PRO 6000 (192 GB) Pipeline for `Qwen/Qwen3.8-27B` 1-Body Unified Model.

Supports three production stages producing ONE self-contained HuggingFace model folder
with permanently merged weights and native `RecurrentQwenCanvasForCausalLM` loops:
  1. `sft`:    Multi-teacher verified coding distill (DeepSeek-V4-Pro + Qwen3.8-Max/GLM-5.2
               + SWE-smith) using DDP (`torchrun --nproc_per_node=2`) + tail-only contraction.
  2. `grpo`:   Execution-verified RLVR (GRPO) running Python solutions in sandboxed subprocesses
               with zero-VRAM-overhead KL regularization (`disable_adapter()`).
  3. `export`: Merge LoRA permanently + save standalone 1-body `model.safetensors`.

  torchrun --nproc_per_node=2 train_27b_pro6000.py sft --model Qwen/Qwen3.8-27B --out ckpt/qwen38_27b_sft --export-dir ckpt/qwen38_27b_1body
  python train_27b_pro6000.py grpo --model ckpt/qwen38_27b_sft --out ckpt/qwen38_27b_grpo --export-dir ckpt/qwen38_27b_final
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from inline_canvas import _encode_batch
from modeling_recurrent_qwen import RecurrentQwenCanvasForCausalLM, unwrap_and_export_1body
from train_inline_agent import (
    _clip,
    extract_turns_from_trajectory,
    format_chatml_prompt,
    is_val_instance,
    normalize_content,
    parse_messages,
)


def _init_ddp():
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        return local_rank, dist.get_rank(), dist.get_world_size(), torch.device(f"cuda:{local_rank}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, dev


def _extract_verified_teacher_rows(
    data_dir: str,
    tok,
    max_train: int = 12000,
    max_prompt_tokens: int = 3072,
    max_target_tokens: int = 1024,
) -> list[dict]:
    """Stream verified multi-teacher coding trajectories (`verifier_passed == True`)."""
    os.makedirs(data_dir, exist_ok=True)
    cache_path = os.path.join(data_dir, f"verified_mix_{max_train}.jsonl")
    if os.path.exists(cache_path):
        return [json.loads(line) for line in open(cache_path, encoding="utf-8")]

    from datasets import load_dataset

    rows: list[dict] = []
    # Quota: 40% DeepSeek-V4-Pro, 30% Qwen3.8-Max/GLM-5.2/Kimi-K3, 30% SWE-smith
    specs = [
        ("r0b0tlab/deepseek-v4-pro-0813-agentic", "train", int(max_train * 0.40)),
        ("r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation", "train", int(max_train * 0.30)),
        ("SWE-bench/SWE-smith-trajectories", "tool", max_train - int(max_train * 0.70)),
    ]

    for ds_name, split, limit in specs:
        if limit <= 0:
            continue
        collected = 0
        ds = load_dataset(ds_name, split=split, streaming=True)
        for idx, row in enumerate(ds):
            if collected >= limit:
                break
            iid = str(row.get("instance_id") or row.get("id") or f"{ds_name}:{idx}")
            if is_val_instance(iid):
                continue

            if ds_name == "SWE-bench/SWE-smith-trajectories":
                for item in extract_turns_from_trajectory(
                    row, tok, max_turns_per_traj=4,
                    max_prompt_tokens=max_prompt_tokens, max_target_tokens=max_target_tokens,
                ):
                    rows.append(item)
                    collected += 1
                    if collected >= limit:
                        break
                continue

            if row.get("verifier_passed") is not True:
                continue
            msgs = parse_messages(row["messages"]) if "messages" in row else []
            if not msgs:
                continue
            asst_idx = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
            if not asst_idx:
                continue
            last_a = asst_idx[-1]
            target = normalize_content(msgs[last_a].get("content")).strip()
            target = re.sub(r"<think>.*?</think>", "", target, flags=re.S).strip()
            if not target:
                continue
            if len(tok.encode(target, add_special_tokens=False)) > max_target_tokens:
                continue
            turns = [(m.get("role", "user"), _clip(normalize_content(m.get("content")).strip(), 2000))
                     for m in msgs[:last_a] if normalize_content(m.get("content")).strip()]
            if not turns:
                continue
            prompt = format_chatml_prompt(turns)
            p_ids = tok.encode(prompt, add_special_tokens=False)
            if len(p_ids) > max_prompt_tokens:
                head = max_prompt_tokens // 3
                prompt = tok.decode(p_ids[:head] + p_ids[-(max_prompt_tokens - head):], skip_special_tokens=False)
            rows.append({"instance_id": iid, "prompt": prompt, "target": target, "source": ds_name})
            collected += 1

    random.Random(0).shuffle(rows)
    with open(cache_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def _attach_unified_lora(model: RecurrentQwenCanvasForCausalLM, lora_r: int = 32):
    from peft import LoraConfig, get_peft_model

    n_layers = len(model.model.layers)
    adapt_layers = list(range(model.config.core_start, n_layers))
    cands = ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "gate_proj", "up_proj", "down_proj"]
    existing = {
        name.rsplit(".", 1)[-1]
        for i in adapt_layers
        for name, mod in model.model.layers[i].named_modules()
        if isinstance(mod, torch.nn.Linear)
    }
    targets = [c for c in cands if c in existing]
    for p in model.parameters():
        p.requires_grad_(False)

    cfg = LoraConfig(
        r=lora_r,
        lora_alpha=2 * lora_r,
        target_modules=targets,
        layers_to_transform=adapt_layers,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    wrapped = get_peft_model(model, cfg)
    base = wrapped.get_base_model()
    for mod in (base.canvas_norm_s, base.canvas_norm_c, base.canvas_norm_e, base.canvas_in_proj, base.canvas_gate_proj):
        for p in mod.parameters():
            p.requires_grad_(True)
    return wrapped


def cmd_sft(args):
    from transformers import AutoTokenizer

    local_rank, rank, world, dev = _init_ddp()
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if rank == 0:
        rows = _extract_verified_teacher_rows(
            args.data_dir, tok, max_train=args.max_train,
            max_prompt_tokens=args.max_prompt_tokens, max_target_tokens=args.max_target_tokens,
        )
    if world > 1:
        dist.barrier()
    if rank != 0:
        rows = _extract_verified_teacher_rows(args.data_dir, tok, max_train=args.max_train)

    base = RecurrentQwenCanvasForCausalLM.from_base_model(
        args.model, core_start=args.core_start, core_end=args.core_end,
        default_k_iters=args.default_k, dtype=dtype,
    ).to(dev)
    model = _attach_unified_lora(base, lora_r=args.lora_r)
    if world > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    raw_m = model.module if isinstance(model, DDP) else model
    trainable = [p for p in raw_m.parameters() if p.requires_grad]
    if rank == 0:
        print(f"SFT 1-body trainable: {sum(p.numel() for p in trainable)/1e6:.2f}M across {world}x {dev}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    rng = random.Random(args.seed + rank * 101)
    t0 = time.time()

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        tot_loss, tot_fp = 0.0, 0.0
        for _ in range(args.grad_accum):
            batch = [rows[rng.randrange(len(rows))] for _ in range(args.bs)]
            ids, attn, _pm, labels = _encode_batch(tok, [(b["prompt"], b["target"]) for b in batch], dev)
            k_it = rng.randint(args.k_min, args.k_max)
            out = model(
                input_ids=ids, attention_mask=attn, labels=labels,
                k_iters=k_it, return_trajectory=True, use_ckpt=True, freeze_prelude=True,
            )
            base_u = raw_m.get_base_model() if hasattr(raw_m, "get_base_model") else raw_m
            s_tail = base_u.tail_step(out.last_core_state, out.loop_ctx)
            fp_loss = (s_tail.float() - out.last_core_state.detach().float()).pow(2).mean()
            loss = (out.loss + args.fp_weight * fp_loss) / args.grad_accum
            loss.backward()
            tot_loss += float(out.loss.detach()) / args.grad_accum
            tot_fp += float(fp_loss.detach()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if rank == 0 and (step % max(1, args.log_every) == 0 or step == args.steps):
            print(f"sft step {step}/{args.steps} ce={tot_loss:.4f} fp={tot_fp:.5f} ({time.time()-t0:.1f}s)", flush=True)

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        raw_m.save_pretrained(args.out)
        base_u = raw_m.get_base_model() if hasattr(raw_m, "get_base_model") else raw_m
        torch.save(
            {k: v.cpu() for k, v in base_u.state_dict().items() if k.startswith("canvas_")},
            os.path.join(args.out, "canvas_ctrl.pt"),
        )
        tok.save_pretrained(args.out)
        if args.export_dir:
            unwrap_and_export_1body(raw_m, args.export_dir, tokenizer=tok)
            print(f"exported unified 1-body model -> {args.export_dir}", flush=True)

    if world > 1:
        dist.destroy_process_group()


def _verify_python_reward(completion: str, tests: list[str]) -> float:
    m = re.search(r"```python\s*(.*?)```", completion, flags=re.S)
    code = m.group(1) if m else completion
    prog = code + "\n" + "\n".join(tests)
    try:
        r = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True, timeout=3)
        if r.returncode == 0:
            return 1.0
        return 0.1 if "SyntaxError" not in (r.stderr or "") else 0.0
    except subprocess.TimeoutExpired:
        return 0.0


def _seq_logprobs(logits: torch.Tensor, seq: torch.Tensor, prompt_len: int) -> torch.Tensor:
    shift_logits = logits[:, prompt_len - 1 : -1, :].float()
    targets = seq[:, prompt_len:]
    lp = F.log_softmax(shift_logits, dim=-1)
    tok_lp = torch.gather(lp, -1, targets.unsqueeze(-1)).squeeze(-1)
    return tok_lp.sum(dim=-1)


def cmd_grpo(args):
    from peft import PeftModel
    from transformers import AutoTokenizer

    _, _, _, dev = _init_ddp()
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # Load either an existing 1-body folder or a base+LoRA SFT dir
    if os.path.exists(os.path.join(args.model, "adapter_config.json")):
        from peft import PeftConfig
        pcfg = PeftConfig.from_pretrained(args.model)
        base = RecurrentQwenCanvasForCausalLM.from_base_model(pcfg.base_model_name_or_path, dtype=dtype).to(dev)
        ctrl_p = os.path.join(args.model, "canvas_ctrl.pt")
        if os.path.exists(ctrl_p):
            base.load_state_dict(torch.load(ctrl_p, map_location=dev, weights_only=True), strict=False)
        model = PeftModel.from_pretrained(base, args.model, is_trainable=True).to(dev)
        for p in model.get_base_model().parameters():
            if not any(n.startswith("canvas_") for n, tp in model.get_base_model().named_parameters() if tp is p):
                pass
    else:
        base = RecurrentQwenCanvasForCausalLM.from_pretrained(args.model, trust_remote_code=True, dtype=dtype).to(dev)
        model = _attach_unified_lora(base, lora_r=args.lora_r).to(dev)

    tasks = [json.loads(line) for line in open(args.tasks_jsonl, encoding="utf-8")]
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    rng = random.Random(args.seed)

    for step in range(1, args.steps + 1):
        task = tasks[rng.randrange(len(tasks))]
        p_ids = tok.encode(task["prompt"], return_tensors="pt", add_special_tokens=False).to(dev)
        p_len = p_ids.shape[1]

        rollouts, rewards = [], []
        model.eval()
        with torch.no_grad():
            for _ in range(args.group_size):
                seq = model.generate_with_loops(
                    p_ids, k_iters=args.k_iters, max_new_tokens=args.max_new_tokens,
                    eos_token_id=tok.eos_token_id, temperature=0.8,
                )
                txt = tok.decode(seq[0, p_len:], skip_special_tokens=True)
                rollouts.append(seq)
                rewards.append(_verify_python_reward(txt, task.get("tests", [])))

        r_t = torch.tensor(rewards, dtype=torch.float32, device=dev)
        if r_t.std() < 1e-6:
            continue
        adv = (r_t - r_t.mean()) / (r_t.std() + 1e-6)

        model.train()
        opt.zero_grad(set_to_none=True)
        for seq, a_i in zip(rollouts, adv):
            attn = torch.ones_like(seq)
            with torch.no_grad(), model.disable_adapter():
                ref_lp = _seq_logprobs(model(seq, attention_mask=attn, k_iters=args.k_iters).logits, seq, p_len)
            cur_lp = _seq_logprobs(model(seq, attention_mask=attn, k_iters=args.k_iters, use_ckpt=True).logits, seq, p_len)
            kl = cur_lp - ref_lp
            pg_loss = (-(a_i * cur_lp) + args.kl_coef * kl.pow(2)) / len(rollouts)
            pg_loss.backward()

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % max(1, args.log_every) == 0 or step == args.steps:
            print(f"grpo step {step}/{args.steps} mean_r={float(r_t.mean()):.3f}", flush=True)

    if args.export_dir:
        unwrap_and_export_1body(model, args.export_dir, tokenizer=tok)
        print(f"exported GRPO unified 1-body model -> {args.export_dir}", flush=True)


def cmd_export(args):
    from peft import PeftConfig, PeftModel
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.ckpt_dir, trust_remote_code=True)
    pcfg = PeftConfig.from_pretrained(args.ckpt_dir)
    dtype = getattr(torch, args.dtype)
    base = RecurrentQwenCanvasForCausalLM.from_base_model(
        pcfg.base_model_name_or_path, core_start=args.core_start, core_end=args.core_end, dtype=dtype
    )
    ctrl_p = os.path.join(args.ckpt_dir, "canvas_ctrl.pt")
    if os.path.exists(ctrl_p):
        base.load_state_dict(torch.load(ctrl_p, map_location="cpu", weights_only=True), strict=False)
    peft_m = PeftModel.from_pretrained(base, args.ckpt_dir)
    unwrap_and_export_1body(peft_m, args.export_dir, tokenizer=tok)
    print(f"exported standalone 1-body model -> {args.export_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sft = sub.add_parser("sft")
    p_sft.add_argument("--model", default="Qwen/Qwen3.8-27B")
    p_sft.add_argument("--data-dir", default="data_cache/pro6000_mix")
    p_sft.add_argument("--max-train", type=int, default=12000)
    p_sft.add_argument("--max-prompt-tokens", type=int, default=3072)
    p_sft.add_argument("--max-target-tokens", type=int, default=1024)
    p_sft.add_argument("--core-start", type=int, default=None)
    p_sft.add_argument("--core-end", type=int, default=None)
    p_sft.add_argument("--default-k", type=int, default=4)
    p_sft.add_argument("--lora-r", type=int, default=32)
    p_sft.add_argument("--steps", type=int, default=2000)
    p_sft.add_argument("--bs", type=int, default=1)
    p_sft.add_argument("--grad-accum", type=int, default=8)
    p_sft.add_argument("--lr", type=float, default=1e-4)
    p_sft.add_argument("--k-min", type=int, default=2)
    p_sft.add_argument("--k-max", type=int, default=4)
    p_sft.add_argument("--fp-weight", type=float, default=0.05)
    p_sft.add_argument("--log-every", type=int, default=20)
    p_sft.add_argument("--seed", type=int, default=0)
    p_sft.add_argument("--out", default="ckpt/qwen38_27b_sft")
    p_sft.add_argument("--export-dir", default="ckpt/qwen38_27b_1body")

    p_grpo = sub.add_parser("grpo")
    p_grpo.add_argument("--model", required=True)
    p_grpo.add_argument("--tasks-jsonl", required=True)
    p_grpo.add_argument("--lora-r", type=int, default=32)
    p_grpo.add_argument("--steps", type=int, default=200)
    p_grpo.add_argument("--group-size", type=int, default=8)
    p_grpo.add_argument("--k-iters", type=int, default=4)
    p_grpo.add_argument("--max-new-tokens", type=int, default=256)
    p_grpo.add_argument("--lr", type=float, default=2e-5)
    p_grpo.add_argument("--kl-coef", type=float, default=0.04)
    p_grpo.add_argument("--log-every", type=int, default=10)
    p_grpo.add_argument("--seed", type=int, default=0)
    p_grpo.add_argument("--export-dir", default="ckpt/qwen38_27b_grpo_1body")

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--ckpt-dir", required=True)
    p_exp.add_argument("--export-dir", required=True)
    p_exp.add_argument("--core-start", type=int, default=None)
    p_exp.add_argument("--core-end", type=int, default=None)
    p_exp.add_argument("--dtype", default="bfloat16")

    args = ap.parse_args()
    if args.cmd == "sft":
        cmd_sft(args)
    elif args.cmd == "grpo":
        cmd_grpo(args)
    else:
        cmd_export(args)


if __name__ == "__main__":
    main()
