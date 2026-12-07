"""Pure-JAX TPU-optimized InlineCanvas v2: Active-Retrieval Loop + Latent Thought JEPA.

Combines all three algorithmic upgrades with 8-chip TPU data parallelism (`bf16` MXU):
  1. Single backbone pass per step (`qwen3_lower` frozen ONCE under `stop_gradient`,
     `qwen3_upper` checkpointed ONCE, and 2 tail-contraction steps inside the 32-slot canvas).
  2. Active-Retrieval Loop (`v2_prepare_kv` once, then dynamic `active_read` per step via `lax.scan`).
  3. Batched TPU `prepare` precomputing `<think>` milestone embeddings `z_chunks` at high speed,
     plus symmetric InfoNCE JEPA loss contrasting all `(bs * n_chunks)` step representations.

  python jax_inline_v2.py prepare --model Qwen/Qwen3-0.6B --data-dir /tmp/ds_jepa_tpu
  python jax_inline_v2.py train   --data-dir /tmp/ds_jepa_tpu --no-lora --steps 600 --bs 64 --out ckpt/tpu_v2_p1
  python jax_inline_v2.py eval    --ckpt ckpt/tpu_v2_p1 --data-dir /tmp/ds_jepa_tpu --ks 0,1,2,4,8,12,16
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jax_inline_qwen import (
    BF16,
    F16,
    F32,
    _lin_f32,
    _lin_init,
    _make_mesh,
    _resolve_dtype,
    _rms_init,
    build_small_world_graph_np,
    canvas_write_back_f32,
    contractive_core_f32,
    init_canvas_params,
    init_lora_params,
    load_qwen3_jax,
    load_trainable_from_prefix,
    precompute_rope,
    qwen3_lower,
    qwen3_upper_logits,
    rms_norm,
    save_checkpoint,
)


def init_canvas_v2_params(
    key: jax.Array,
    d_llm: int = 1024,
    d_canvas: int = 256,
    heads: int = 8,
    n_local: int = 28,
    n_reg: int = 4,
    n_core: int = 2,
) -> dict:
    """Initialize InlineCanvasV2 pytree matching PyTorch `InlineCanvasV2.state_dict()` 1-to-1."""
    k_base, k_step, k_j1, k_j3 = jax.random.split(key, 4)
    cp = init_canvas_params(
        k_base, d_llm=d_llm, d_canvas=d_canvas, heads=heads, n_local=n_local, n_reg=n_reg, n_core=n_core
    )
    cp["core"]["gate_proj"]["bias"] = jnp.full((d_canvas,), -0.5, F32)
    cp["step_head"] = _lin_init(k_step, 100, d_canvas, bias=0.0)
    cp["jepa_pred"] = {
        "0": _rms_init(d_canvas),
        "1": _lin_init(k_j1, d_canvas, d_canvas, bias=0.0),
        "3": _lin_init(k_j3, d_llm, d_canvas, bias=0.0),
    }
    return cp


def v2_prepare_kv(cp: dict, h_mid: jax.Array, prompt_mask: jax.Array, heads: int):
    B, T, _ = h_mid.shape
    d_c = cp["slot_emb"].shape[2]
    hd = d_c // heads
    h_in = rms_norm(h_mid.astype(F32), cp["read_norm_h"]["weight"], 1e-6)
    K_p = _lin_f32(h_in, cp["read_k"]).reshape(B, T, heads, hd)
    V_p = _lin_f32(h_in, cp["read_v"]).reshape(B, T, heads, hd)
    has_p = jnp.any(prompt_mask, axis=1)[:, None, None, None]
    return K_p, V_p, has_p


def v2_active_read(
    cp: dict,
    s: jax.Array,
    K_p: jax.Array,
    V_p: jax.Array,
    prompt_mask: jax.Array,
    has_p: jax.Array,
    heads: int,
) -> tuple[jax.Array, jax.Array]:
    B = s.shape[0]
    M, d_c = cp["slot_emb"].shape[1], cp["slot_emb"].shape[2]
    hd = d_c // heads
    q = _lin_f32(rms_norm(s.astype(F32), cp["read_norm_q"]["weight"], 1e-6), cp["read_q"]).reshape(B, M, heads, hd)
    scores = jnp.einsum("bmhd,bthd->bmht", q, K_p) / math.sqrt(hd)
    scores = jnp.where(prompt_mask[:, None, None, :], scores, -1e4)
    attn = jax.nn.softmax(scores, axis=-1)
    attn = jnp.where(has_p, attn, 0.0)
    ctx = jnp.einsum("bmht,bthd->bmhd", attn, V_p).reshape(B, M, d_c)
    return _lin_f32(ctx, cp["read_out"]), attn


def v2_think_active(
    cp: dict,
    h_mid: jax.Array,
    prompt_mask: jax.Array,
    nbr: jax.Array,
    et: jax.Array,
    k_iters: int,
    heads: int,
    return_attns: bool = False,
    active_read: bool = True,
):
    B = h_mid.shape[0]
    s0_unit = cp["slot_emb"] * jax.lax.rsqrt(jnp.mean(cp["slot_emb"] ** 2, axis=-1, keepdims=True) + 1e-6)
    s0 = jnp.broadcast_to(s0_unit, (B, s0_unit.shape[1], s0_unit.shape[2]))
    kv = v2_prepare_kv(cp, h_mid, prompt_mask, heads)
    K_p, V_p, has_p = kv

    if k_iters <= 0:
        traj = s0[:, None, :, :]
        return (s0, traj, kv, None) if return_attns else (s0, traj, kv)

    r_static, attn_static = (
        (None, None) if active_read else v2_active_read(cp, s0, K_p, V_p, prompt_mask, has_p, heads)
    )

    def body(s, _):
        if active_read:
            r_k, attn = v2_active_read(cp, s, K_p, V_p, prompt_mask, has_p, heads)
        else:
            r_k, attn = r_static, attn_static
        s_next = contractive_core_f32(cp["core"], s, r_k + cp["slot_emb"], nbr, et, heads)
        return s_next, (s_next, attn) if return_attns else s_next

    s_final, ys = jax.lax.scan(body, s0, None, length=k_iters)
    if return_attns:
        traj = ys[0].transpose(1, 0, 2, 3)
        attns = ys[1].transpose(1, 0, 2, 3, 4)
        return s_final, traj, kv, attns
    return s_final, ys.transpose(1, 0, 2, 3), kv


def v2_think_more(
    cp: dict,
    s_init: jax.Array,
    K_p: jax.Array,
    V_p: jax.Array,
    has_p: jax.Array,
    prompt_mask: jax.Array,
    nbr: jax.Array,
    et: jax.Array,
    n_extra: int,
    heads: int,
    active_read: bool = True,
    s0_ref: jax.Array | None = None,
) -> jax.Array:
    s = s_init
    r_static = None if active_read else v2_active_read(
        cp, s0_ref if s0_ref is not None else s_init, K_p, V_p, prompt_mask, has_p, heads
    )[0]
    for _ in range(n_extra):
        r_k = v2_active_read(cp, s, K_p, V_p, prompt_mask, has_p, heads)[0] if active_read else r_static
        s = contractive_core_f32(cp["core"], s, r_k + cp["slot_emb"], nbr, et, heads)
    return s


def v2_jepa_pred(cp: dict, traj_mean: jax.Array) -> jax.Array:
    jp = cp["jepa_pred"]
    x = rms_norm(traj_mean.astype(F32), jp["0"]["weight"], 1e-6)
    x = jax.nn.silu(_lin_f32(x, jp["1"]))
    return _lin_f32(x, jp["3"])


def apply_inline_canvas_v2(
    cp: dict,
    h_mid: jax.Array,
    prompt_mask: jax.Array,
    nbr: jax.Array,
    et: jax.Array,
    k_iters: int,
    heads: int,
    active_read: bool = True,
):
    s_c, traj, kv = v2_think_active(cp, h_mid, prompt_mask, nbr, et, k_iters, heads, active_read=active_read)
    if k_iters <= 0:
        return h_mid, s_c, traj, kv
    delta = canvas_write_back_f32(cp, h_mid, s_c, heads)
    T = h_mid.shape[1]
    pos_idx = jnp.arange(T)[None, :]
    last_p = jnp.max(jnp.where(prompt_mask, pos_idx, -1), axis=1, keepdims=True)
    write_mask = ((pos_idx >= last_p) & (last_p >= 0))[..., None].astype(F32)
    h_new = (h_mid.astype(F32) + delta * write_mask).astype(h_mid.dtype)
    return h_new, s_c, traj, kv


# ----------------------------------------------------------------------------- InfoNCE JEPA + Single-Pass Loss
def jepa_infonce_jax(pred: jax.Array, target: jax.Array, tau: float = 0.1) -> tuple[jax.Array, jax.Array]:
    B, K_steps, D = pred.shape
    p = pred.astype(F32).reshape(B * K_steps, D)
    t = target.astype(F32).reshape(B * K_steps, D)
    p = p * jax.lax.rsqrt(jnp.sum(p * p, axis=-1, keepdims=True) + 1e-12)
    t = t * jax.lax.rsqrt(jnp.sum(t * t, axis=-1, keepdims=True) + 1e-12)
    logits = jnp.matmul(p, t.T) / tau
    labels = jnp.arange(B * K_steps)
    l_pt = optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()
    l_tp = optax.softmax_cross_entropy_with_integer_labels(logits.T, labels).mean()
    loss = 0.5 * (l_pt + l_tp)
    acc = jnp.mean((jnp.argmax(logits, axis=-1) == labels).astype(F32))
    return loss, acc


def jepa_v2_loss(
    trainable: dict,
    frozen_qwen: dict,
    batch: dict,
    cfg: dict,
    hook_layer: int,
    nbr: jax.Array,
    et: jax.Array,
    heads: int,
    n_chunks: int,
    jepa_weight: float,
    fp_weight: float,
    lora_scale: float,
    compute_dtype,
    active_read: bool = True,
):
    T = batch["input_ids"].shape[1]
    cos, sin = precompute_rope(T, cfg["head_dim"], cfg["rope_theta"])
    # Frozen lower layers run ONCE under stop_gradient
    h_mid = jax.lax.stop_gradient(
        qwen3_lower(frozen_qwen, batch["input_ids"], batch["attn_mask"], cos, sin, cfg, hook_layer, compute_dtype)
    )

    cp = trainable["canvas"]
    lp = trainable.get("lora")

    h_c, s_k, traj, kv = apply_inline_canvas_v2(
        cp, h_mid, batch["prompt_mask"], nbr, et, n_chunks, heads, active_read=active_read
    )

    @jax.checkpoint
    def upper_ce(h_in: jax.Array, lora_p: dict | None) -> jax.Array:
        logits = qwen3_upper_logits(
            frozen_qwen, h_in, batch["attn_mask"], cos, sin, cfg,
            hook_layer, lora_p, lora_scale, compute_dtype, remat_layers=True,
        )
        shift_logits = logits[:, :-1, :].astype(F32)
        shift_labels = batch["labels"][:, 1:]
        valid = shift_labels != -100
        safe_lbl = jnp.where(valid, shift_labels, 0)
        per_tok = optax.softmax_cross_entropy_with_integer_labels(shift_logits, safe_lbl)
        return jnp.sum(jnp.where(valid, per_tok, 0.0)) / jnp.maximum(jnp.sum(valid.astype(F32)), 1.0)

    ce = upper_ce(h_c, lp)
    pred_emb = v2_jepa_pred(cp, jnp.mean(traj, axis=2))
    j_loss, j_acc = jepa_infonce_jax(pred_emb, batch["z_chunks"], tau=0.1)

    K_p, V_p, has_p = kv
    s_tail = v2_think_more(
        cp, s_k, K_p, V_p, has_p, batch["prompt_mask"], nbr, et, n_extra=2, heads=heads, active_read=active_read
    )
    fp_loss = jnp.mean((s_tail.astype(F32) - jax.lax.stop_gradient(s_k).astype(F32)) ** 2)

    total = ce + jepa_weight * j_loss + fp_weight * fp_loss
    return total, (ce, j_loss, j_acc, fp_loss)


# ----------------------------------------------------------------------------- TPU-Batched Prepare
def _split_chunks(text: str, n_chunks: int = 8) -> list[str]:
    text = text.strip()
    L = len(text)
    if L <= n_chunks:
        return [text] * n_chunks
    return [text[(k * L) // n_chunks : ((k + 1) * L) // n_chunks] or text[-1:] for k in range(n_chunks)]


def cmd_prepare(args):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from train_inline_agent import format_chatml_prompt, is_val_instance

    devs, data_sh, rep = _make_mesh()
    n_dev = len(devs)
    dtype = _resolve_dtype(args.dtype, args.fp32, devs)

    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = tok.eos_token_id
    max_t = min(args.max_target_tokens, max(64, args.seq_len // 2))
    max_p = max(64, args.seq_len - max_t)

    ds = load_dataset("Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill", split="train", streaming=True)
    tr_raw, va_raw = [], []
    for idx, row in enumerate(ds):
        if len(tr_raw) >= args.max_train and len(va_raw) >= args.max_val:
            break
        rid = str(row.get("id") or idx)
        is_va = is_val_instance(rid)
        if is_va and len(va_raw) >= args.max_val:
            continue
        if (not is_va) and len(tr_raw) >= args.max_train:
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
        a_ids = tok.encode(target, add_special_tokens=False) + [eos_id]
        if len(a_ids) < 2 or len(a_ids) > max_t:
            continue

        prompt = format_chatml_prompt([("user", inp)])
        p_ids = tok.encode(prompt, add_special_tokens=False)
        if len(p_ids) > max_p:
            head = min(128, max_p // 3)
            p_ids = p_ids[:head] + p_ids[-(max_p - head) :]
        if len(p_ids) + len(a_ids) > args.seq_len:
            continue

        ids = np.full((args.seq_len,), pad_id, dtype=np.int32)
        attn = np.zeros((args.seq_len,), dtype=bool)
        pm = np.zeros((args.seq_len,), dtype=bool)
        lbl = np.full((args.seq_len,), -100, dtype=np.int32)
        lp, la = len(p_ids), len(a_ids)
        ids[: lp + la] = np.asarray(p_ids + a_ids, dtype=np.int32)
        attn[: lp + la] = True
        pm[:lp] = True
        lbl[lp : lp + la] = np.asarray(a_ids, dtype=np.int32)
        if not np.any(lbl[1:] != -100):
            continue

        chunks = _split_chunks(think, n_chunks=args.n_chunks)
        (va_raw if is_va else tr_raw).append((ids, attn, pm, lbl, chunks))

    print(f"streamed DeepSeek rows: train={len(tr_raw)} val={len(va_raw)}, encoding think chunks on {n_dev}x {devs[0].platform}...",
          flush=True)

    frozen_qwen, cfg = load_qwen3_jax(args.model, compute_dtype=dtype)
    hook_layer = (cfg["num_hidden_layers"] // 2 - 1) if args.hook_layer is None else args.hook_layer
    frozen_qwen = jax.device_put(frozen_qwen, rep)
    T_c = args.chunk_len
    cos_c, sin_c = precompute_rope(T_c, cfg["head_dim"], cfg["rope_theta"])

    @jax.jit
    def encode_chunk_batch(c_ids: jax.Array, c_mask: jax.Array) -> jax.Array:
        c_ids = jax.lax.with_sharding_constraint(c_ids, data_sh)
        c_mask = jax.lax.with_sharding_constraint(c_mask, data_sh)
        h = qwen3_lower(frozen_qwen, c_ids, c_mask, cos_c, sin_c, cfg, hook_layer, dtype).astype(F32)
        w = c_mask[..., None].astype(F32)
        emb = jnp.sum(h * w, axis=1) / jnp.maximum(jnp.sum(w, axis=1), 1.0)
        emb = emb * jax.lax.rsqrt(jnp.sum(emb * emb, axis=-1, keepdims=True) + 1e-12)
        return emb.astype(jnp.float16)

    def _encode_split(items):
        N = len(items)
        flat_chunks = [c for x in items for c in x[4]]
        enc = tok(flat_chunks, padding="max_length", truncation=True, max_length=T_c, return_tensors="np", add_special_tokens=False)
        all_ids = enc["input_ids"].astype(np.int32)
        all_mask = enc["attention_mask"].astype(bool)

        bs_enc = max(n_dev, (256 // n_dev) * n_dev)
        embs = []
        for s_idx in range(0, len(all_ids), bs_enc):
            e_idx = min(len(all_ids), s_idx + bs_enc)
            cur = e_idx - s_idx
            pad_n = (n_dev - (cur % n_dev)) % n_dev
            b_ids = all_ids[s_idx:e_idx]
            b_mask = all_mask[s_idx:e_idx]
            if pad_n > 0:
                b_ids = np.pad(b_ids, ((0, pad_n), (0, 0)), constant_values=pad_id)
                b_mask = np.pad(b_mask, ((0, pad_n), (0, 0)), constant_values=False)
            out = np.asarray(encode_chunk_batch(jnp.asarray(b_ids), jnp.asarray(b_mask)))[:cur]
            embs.append(out)
        z_chunks = np.concatenate(embs, axis=0).reshape(N, args.n_chunks, cfg["hidden_size"]).astype(np.float16)
        return {
            "input_ids": np.stack([x[0] for x in items]),
            "attn_mask": np.stack([x[1] for x in items]),
            "prompt_mask": np.stack([x[2] for x in items]),
            "labels": np.stack([x[3] for x in items]),
            "z_chunks": z_chunks,
        }

    t0 = time.time()
    os.makedirs(args.data_dir, exist_ok=True)
    tr_np = _encode_split(tr_raw)
    va_np = _encode_split(va_raw)
    np.savez(os.path.join(args.data_dir, "train.npz"), **tr_np)
    np.savez(os.path.join(args.data_dir, "val.npz"), **va_np)
    print(f"prepared {args.data_dir} in {time.time() - t0:.1f}s: train={tr_np['z_chunks'].shape} val={va_np['z_chunks'].shape}",
          flush=True)


# ----------------------------------------------------------------------------- Train & Eval
def cmd_train(args):
    devs, data_sh, rep = _make_mesh()
    assert args.bs % len(devs) == 0, f"batch size {args.bs} must divide cleanly by {len(devs)} devices"
    dtype = _resolve_dtype(args.dtype, args.fp32, devs)

    frozen_qwen, cfg = load_qwen3_jax(args.model, compute_dtype=dtype)
    hook_layer = (cfg["num_hidden_layers"] // 2 - 1) if args.hook_layer is None else args.hook_layer
    nbr_np, et_np = build_small_world_graph_np(args.n_local, args.n_reg, args.k_sw)
    nbr = jax.device_put(jnp.asarray(nbr_np, dtype=jnp.int32), rep)
    et = jax.device_put(jnp.asarray(et_np, dtype=jnp.int32), rep)

    key = jax.random.key(args.seed)
    key, k_can, k_lor = jax.random.split(key, 3)
    trainable = {
        "canvas": init_canvas_v2_params(
            k_can, d_llm=cfg["hidden_size"], d_canvas=args.d_canvas, heads=args.heads,
            n_local=args.n_local, n_reg=args.n_reg, n_core=args.n_core,
        )
    }
    if args.use_lora:
        trainable["lora"] = init_lora_params(k_lor, cfg, hook_layer=hook_layer, r=args.lora_r)

    if args.init_ckpt:
        trainable = load_trainable_from_prefix(args.init_ckpt, trainable)
        print(f"loaded init weights from {args.init_ckpt}", flush=True)

    n_can = sum(x.size for x in jax.tree.leaves(trainable["canvas"])) / 1e6
    n_lor = sum(x.size for x in jax.tree.leaves(trainable.get("lora", {}))) / 1e6
    print(
        f"JAX InlineCanvasV2 on {len(devs)}x {devs[0].platform} (dtype={jnp.dtype(dtype).name}): "
        f"canvas={n_can:.2f}M lora={n_lor:.2f}M bs={args.bs} hook={hook_layer} active_read={args.active_read} jepa_w={args.jepa_weight}",
        flush=True,
    )

    z = np.load(os.path.join(args.data_dir, "train.npz"))
    tr_data = {
        k: jax.device_put(jnp.asarray(z[k]), rep)
        for k in ("input_ids", "attn_mask", "prompt_mask", "labels", "z_chunks")
    }
    N = int(z["input_ids"].shape[0])
    n_chunks = int(z["z_chunks"].shape[1])

    frozen_qwen = jax.device_put(frozen_qwen, rep)
    trainable = jax.device_put(trainable, rep)

    warm = min(60, max(1, args.steps // 10))
    sched = optax.join_schedules(
        [optax.linear_schedule(0.0, args.lr, warm),
         optax.cosine_decay_schedule(args.lr, max(1, args.steps - warm), alpha=0.1)],
        [warm],
    )
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, b1=0.9, b2=0.95, weight_decay=0.05))
    opt_state = jax.device_put(tx.init(trainable), rep)

    def one_step(carry, step_key):
        params, o_st = carry
        idx = jax.random.randint(step_key, (args.bs,), 0, N)
        batch = {k: jax.lax.with_sharding_constraint(v[idx], data_sh) for k, v in tr_data.items()}

        def fn(p):
            return jepa_v2_loss(
                p, frozen_qwen, batch, cfg, hook_layer, nbr, et, args.heads, n_chunks,
                args.jepa_weight, args.fp_weight, 2.0, dtype, active_read=args.active_read,
            )

        (loss, (ce, jl, ja, fp)), grads = jax.value_and_grad(fn, has_aux=True)(params)
        updates, o_st = tx.update(grads, o_st, params)
        return (optax.apply_updates(params, updates), o_st), jnp.stack([loss, ce, jl, ja, fp])

    @partial(jax.jit, donate_argnums=(0, 1))
    def chunk_fn(params, o_st, chunk_key):
        (params, o_st), stats = jax.lax.scan(one_step, (params, o_st), jax.random.split(chunk_key, args.k_scan))
        return params, o_st, stats.mean(axis=0)

    meta = {
        "model": args.model,
        "hook_layer": hook_layer,
        "d_canvas": args.d_canvas,
        "heads": args.heads,
        "n_local": args.n_local,
        "n_reg": args.n_reg,
        "n_core": args.n_core,
        "n_chunks": n_chunks,
        "use_lora": bool(args.use_lora),
        "lora_r": int(args.lora_r),
        "active_read": bool(args.active_read),
        "jepa_weight": float(args.jepa_weight),
        "steps": 0,
        "trainer": "jax_inline_v2",
    }

    step, t0, hist = 0, time.time(), []
    t_warm, s_warm = None, 0
    log_every = max(args.k_scan, min(50, args.steps))

    while step < args.steps:
        key, sub = jax.random.split(key)
        trainable, opt_state, stats = chunk_fn(trainable, opt_state, sub)
        step += args.k_scan
        hist.append(stats)

        if t_warm is None:
            jax.block_until_ready(stats)
            t_warm, s_warm = time.time(), step
            print(f"XLA compiled + first {args.k_scan} steps in {t_warm - t0:.1f}s", flush=True)

        if step % log_every == 0 or step >= args.steps:
            avg = jnp.stack(hist[-5:]).mean(axis=0)
            el = max(time.time() - t_warm, 1e-6)
            rate_step = (step - s_warm) / el if step > s_warm else step / max(time.time() - t0, 1e-6)
            sps = rate_step * args.bs
            eta = (args.steps - step) / max(rate_step, 1e-6) / 60.0
            print(
                f"step {step}/{args.steps} loss={float(avg[0]):.4f} ce={float(avg[1]):.4f} "
                f"jepa={float(avg[2]):.3f} j_acc={float(avg[3]):.2f} fp={float(avg[4]):.5f} | "
                f"{rate_step:.2f} step/s {sps:.0f} samp/s eta {eta:.1f}m",
                flush=True,
            )

        if args.save_every and step % args.save_every == 0 and step < args.steps:
            meta["steps"] = step
            save_checkpoint(args.out, jax.device_get(trainable), meta)

    meta["steps"] = step
    save_checkpoint(args.out, jax.device_get(trainable), meta)
    print(f"saved {args.out}_canvas.npz ({time.time() - t0:.1f}s)", flush=True)


def cmd_eval(args):
    devs, data_sh, rep = _make_mesh()
    n_dev = len(devs)
    meta = json.load(open(args.ckpt + ".json", encoding="utf-8"))
    dtype = _resolve_dtype(args.dtype, args.fp32, devs)

    frozen_qwen, cfg = load_qwen3_jax(meta["model"], compute_dtype=dtype)
    hook_layer = int(meta["hook_layer"])
    heads = int(meta["heads"])
    nbr_np, et_np = build_small_world_graph_np(meta.get("n_local", 28), meta.get("n_reg", 4), 12)
    nbr = jax.device_put(jnp.asarray(nbr_np, dtype=jnp.int32), rep)
    et = jax.device_put(jnp.asarray(et_np, dtype=jnp.int32), rep)

    template = {
        "canvas": init_canvas_v2_params(
            jax.random.key(0), d_llm=cfg["hidden_size"], d_canvas=meta["d_canvas"], heads=heads,
            n_local=meta.get("n_local", 28), n_reg=meta.get("n_reg", 4), n_core=meta.get("n_core", 2),
        )
    }
    if meta.get("use_lora"):
        template["lora"] = init_lora_params(jax.random.key(0), cfg, hook_layer=hook_layer, r=meta.get("lora_r", 16))
    trainable = load_trainable_from_prefix(args.ckpt, template)
    frozen_qwen = jax.device_put(frozen_qwen, rep)
    trainable = jax.device_put(trainable, rep)

    va = np.load(os.path.join(args.data_dir, "val.npz"))
    N = int(va["input_ids"].shape[0])
    T = int(va["input_ids"].shape[1])
    n_chunks = int(va["z_chunks"].shape[1])
    bs = args.bs
    assert bs % n_dev == 0
    cos, sin = precompute_rope(T, cfg["head_dim"], cfg["rope_theta"])

    def make_eval_fn(k_val: int):
        @jax.jit
        def eval_batch(params, ids, attn, pm, lbls, z_c):
            ids = jax.lax.with_sharding_constraint(ids, data_sh)
            attn = jax.lax.with_sharding_constraint(attn, data_sh)
            pm = jax.lax.with_sharding_constraint(pm, data_sh)
            lbls = jax.lax.with_sharding_constraint(lbls, data_sh)
            z_c = jax.lax.with_sharding_constraint(z_c, data_sh)

            h_mid = qwen3_lower(frozen_qwen, ids, attn, cos, sin, cfg, hook_layer, dtype)
            h_mid, _s, traj, _kv = apply_inline_canvas_v2(
                params["canvas"], h_mid, pm, nbr, et, k_val, heads, active_read=meta.get("active_read", True)
            )
            logits = qwen3_upper_logits(
                frozen_qwen, h_mid, attn, cos, sin, cfg, hook_layer, params.get("lora"), 2.0, dtype, remat_layers=False
            )
            shift_logits = logits[:, :-1, :].astype(F32)
            shift_labels = lbls[:, 1:]
            valid = shift_labels != -100
            safe_lbl = jnp.where(valid, shift_labels, 0)
            per_tok = optax.softmax_cross_entropy_with_integer_labels(shift_logits, safe_lbl)
            ce_ex = jnp.sum(jnp.where(valid, per_tok, 0.0), axis=1)
            tok_ex = jnp.sum(valid.astype(F32), axis=1)

            if k_val > 0:
                n_cmp = min(k_val, n_chunks)
                pred_emb = v2_jepa_pred(params["canvas"], jnp.mean(traj[:, :n_cmp], axis=2))
                _, j_acc = jepa_infonce_jax(pred_emb, z_c[:, :n_cmp], tau=0.1)
            else:
                j_acc = jnp.asarray(-1.0, F32)
            return ce_ex, tok_ex, j_acc

        return eval_batch

    ks = [int(x) for x in args.ks.split(",")]
    results = {}
    for k in ks:
        fn = make_eval_fn(k)
        tot_ce, tot_tok = 0.0, 0.0
        j_accs = []
        for s_idx in range(0, N, bs):
            e_idx = min(N, s_idx + bs)
            cur = e_idx - s_idx
            pad_n = bs - cur

            def _pad(arr, val=0):
                sub = arr[s_idx:e_idx]
                if pad_n == 0:
                    return jnp.asarray(sub)
                pad_shape = ((0, pad_n),) + ((0, 0),) * (sub.ndim - 1)
                return jnp.asarray(np.pad(sub, pad_shape, mode="constant", constant_values=val))

            ce_ex, tok_ex, j_acc = fn(
                trainable,
                _pad(va["input_ids"], 0),
                _pad(va["attn_mask"], False),
                _pad(va["prompt_mask"], False),
                _pad(va["labels"], -100),
                _pad(va["z_chunks"], 0),
            )
            tot_ce += float(np.asarray(ce_ex)[:cur].sum())
            tot_tok += float(np.asarray(tok_ex)[:cur].sum())
            if float(j_acc) >= 0.0 and pad_n == 0:
                j_accs.append(float(j_acc))

        avg_ce = tot_ce / max(1.0, tot_tok)
        ppl = math.exp(min(avg_ce, 20.0))
        avg_ja = (sum(j_accs) / len(j_accs)) if j_accs else None
        results[f"k{k}"] = {"ce": avg_ce, "ppl": ppl, "jepa_acc": avg_ja}
        ja_s = f" | jepa_step_acc={avg_ja:.3f}" if avg_ja is not None else ""
        print(f"V2 K={k:2d} | val_ce={avg_ce:.4f} ppl={ppl:6.2f}{ja_s}", flush=True)

    out_json = args.ckpt + "_v2_eval.json"
    json.dump(results, open(out_json, "w", encoding="utf-8"), indent=1)
    print(f"wrote {out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p_prep.add_argument("--data-dir", default="data_cache/ds_jepa_tpu")
    p_prep.add_argument("--hook-layer", type=int, default=None)
    p_prep.add_argument("--seq-len", type=int, default=512)
    p_prep.add_argument("--max-train", type=int, default=4000)
    p_prep.add_argument("--max-val", type=int, default=200)
    p_prep.add_argument("--max-target-tokens", type=int, default=224)
    p_prep.add_argument("--n-chunks", type=int, default=8)
    p_prep.add_argument("--chunk-len", type=int, default=96)
    p_prep.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p_prep.add_argument("--fp32", action="store_true")

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p_tr.add_argument("--data-dir", default="data_cache/ds_jepa_tpu")
    p_tr.add_argument("--hook-layer", type=int, default=None)
    p_tr.add_argument("--d-canvas", type=int, default=256)
    p_tr.add_argument("--heads", type=int, default=8)
    p_tr.add_argument("--n-local", type=int, default=28)
    p_tr.add_argument("--n-reg", type=int, default=4)
    p_tr.add_argument("--n-core", type=int, default=2)
    p_tr.add_argument("--k-sw", type=int, default=12)
    p_tr.add_argument("--use-lora", action="store_true", default=False)
    p_tr.add_argument("--no-lora", dest="use_lora", action="store_false")
    p_tr.add_argument("--lora-r", type=int, default=16)
    p_tr.add_argument("--init-ckpt", default=None)
    p_tr.add_argument("--steps", type=int, default=600)
    p_tr.add_argument("--bs", type=int, default=64)
    p_tr.add_argument("--k-scan", type=int, default=10)
    p_tr.add_argument("--lr", type=float, default=3e-4)
    p_tr.add_argument("--jepa-weight", type=float, default=0.4)
    p_tr.add_argument("--no-active-read", dest="active_read", action="store_false", default=True)
    p_tr.add_argument("--fp-weight", type=float, default=0.02)
    p_tr.add_argument("--save-every", type=int, default=600)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p_tr.add_argument("--fp32", action="store_true")
    p_tr.add_argument("--out", default="ckpt/tpu_v2_p1")

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--ckpt", default="ckpt/tpu_v2_p1")
    p_ev.add_argument("--data-dir", default="data_cache/ds_jepa_tpu")
    p_ev.add_argument("--ks", default="0,1,2,4,8,12,16")
    p_ev.add_argument("--bs", type=int, default=32)
    p_ev.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p_ev.add_argument("--fp32", action="store_true")

    args = ap.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "train":
        cmd_train(args)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()
