"""Split-Stage Pure-JAX TPU v5e trainer for Qwen3 + InlineLatentCanvas + Upper-Layer LoRA.

Splits training into static-shape TPU stages while remaining 100% weight-compatible
with PyTorch `inline_canvas.py`, `train_inline_agent.py`, and `agent/universal_server.py`:
  1. `prepare`: Tokenize & right-pad datasets (`py_trace` or `agent_mix`) to static `[N, T]`.
  2. `train`:   Load HF Qwen3 safetensors (`0.6B` / `1.7B` / `4B`) directly into JAX, run frozen
                lower layers `0..hook_layer` ONCE per step under `stop_gradient`, train
                `InlineLatentCanvas` (+ optional upper-layer LoRA) via CPET on all TPU chips
                with `jax.lax.scan`, and support 2-phase warm-up via `--init-ckpt`.
  3. `eval`:    Fast multi-K (`0,1,2,4,8,16`) validation perplexity & CE on TPU.
  4. `export`:  Convert `<ckpt>_canvas.npz` (+ optional `<ckpt>_lora/`) to PyTorch `<ckpt>.pt`.
"""
from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import random
import struct
import time
from functools import partial

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import optax

F32, BF16, F16 = jnp.float32, jnp.bfloat16, jnp.float16


def _resolve_dtype(dtype_arg: str, fp32_flag: bool, devs):
    if fp32_flag or dtype_arg == "fp32":
        return F32
    if dtype_arg == "bf16":
        return BF16
    if dtype_arg == "fp16":
        return F16
    plat = devs[0].platform
    if plat == "tpu":
        return BF16
    if plat == "gpu":
        kind = str(getattr(devs[0], "device_kind", "")).upper()
        return F16 if ("T4" in kind or "P100" in kind or "V100" in kind) else BF16
    return F32


def _cast_compute(x: jax.Array, compute_dtype) -> jax.Array:
    if compute_dtype == F16:
        return jnp.clip(x.astype(F32), -65000.0, 65000.0).astype(F16)
    return x.astype(compute_dtype)

# Small-world graph constants matching canvas_v2.py & inline_canvas.py
EDGE_VOCAB = 24
E_PAD, E_SELF = 0, 1
E_UP, E_DOWN, E_LEFT, E_RIGHT = 2, 3, 4, 5
E_TO_REG, E_FROM_REG, E_REG_REG = 19, 20, 21


def build_small_world_graph_np(n_local: int = 28, n_reg: int = 4, k_sw: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Build fixed `(M, k_sw)` int32 neighbor & edge-type arrays matching inline_canvas.py."""
    M = n_local + n_reg
    nbr = np.zeros((M, k_sw), dtype=np.int32)
    et = np.zeros((M, k_sw), dtype=np.int32)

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
            nbr[i, k_idx] = j
            et[i, k_idx] = t

    for r in range(n_reg):
        u = n_local + r
        links = [(u, E_SELF)]
        links += [(i, E_FROM_REG) for i in range(n_local) if i % n_reg == r]
        if n_reg > 1:
            links.append((n_local + (r - 1) % n_reg, E_REG_REG))
        if n_reg > 2:
            links.append((n_local + (r + 1) % n_reg, E_REG_REG))
        assert len(links) <= k_sw
        for k_idx, (j, t) in enumerate(links):
            nbr[u, k_idx] = j
            et[u, k_idx] = t
    return nbr, et


# ----------------------------------------------------------------------------- Safetensors + Qwen3 Loader
_SF_DTYPE_MAP = {
    "BF16": ml_dtypes.bfloat16,
    "F16": np.float16,
    "F32": np.float32,
    "F64": np.float64,
    "I32": np.int32,
    "I64": np.int64,
    "U8": np.uint8,
    "BOOL": np.bool_,
}


def _read_safetensors_jax(path: str, target_dtype=BF16) -> dict[str, jax.Array]:
    """Read any safetensors file (including BF16) directly into JAX arrays without PyTorch."""
    out: dict[str, jax.Array] = {}
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for k, meta in header.items():
                if k == "__metadata__":
                    continue
                np_dt = _SF_DTYPE_MAP[meta["dtype"]]
                shape = tuple(meta["shape"])
                start, end = meta["data_offsets"]
                count = int(np.prod(shape)) if shape else 1
                arr = np.frombuffer(mm, dtype=np_dt, count=count, offset=data_offset + start).reshape(shape).copy()
                out[k] = jnp.asarray(arr).astype(target_dtype)
    return out


def resolve_model_dir(model_name_or_path: str) -> str:
    if os.path.isdir(model_name_or_path):
        return model_name_or_path
    from huggingface_hub import snapshot_download

    return snapshot_download(
        model_name_or_path,
        allow_patterns=["config.json", "*.safetensors", "model.safetensors.index.json", "tokenizer*"],
    )


def parse_qwen3_config(cfg_dict: dict) -> dict:
    rope_theta = cfg_dict.get("rope_theta")
    if rope_theta is None:
        rope_theta = (cfg_dict.get("rope_parameters") or {}).get("rope_theta", 1000000.0)
    hidden = int(cfg_dict["hidden_size"])
    n_heads = int(cfg_dict["num_attention_heads"])
    return {
        "hidden_size": hidden,
        "intermediate_size": int(cfg_dict["intermediate_size"]),
        "num_hidden_layers": int(cfg_dict["num_hidden_layers"]),
        "num_attention_heads": n_heads,
        "num_key_value_heads": int(cfg_dict.get("num_key_value_heads", n_heads)),
        "head_dim": int(cfg_dict.get("head_dim") or (hidden // n_heads)),
        "vocab_size": int(cfg_dict["vocab_size"]),
        "rms_norm_eps": float(cfg_dict.get("rms_norm_eps", 1e-6)),
        "rope_theta": float(rope_theta),
        "tie_word_embeddings": bool(cfg_dict.get("tie_word_embeddings", True)),
    }


def load_qwen3_jax(model_name_or_path: str, compute_dtype=BF16) -> tuple[dict, dict]:
    """Load HF Qwen3 (`0.6B`/`1.7B`/`4B`) directly into a pure-JAX pytree."""
    model_dir = resolve_model_dir(model_name_or_path)
    cfg = parse_qwen3_config(json.load(open(os.path.join(model_dir, "config.json"), encoding="utf-8")))

    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    raw: dict[str, jax.Array] = {}
    if os.path.exists(idx_path):
        weight_map = json.load(open(idx_path, encoding="utf-8"))["weight_map"]
        for sf_name in sorted(set(weight_map.values())):
            raw.update(_read_safetensors_jax(os.path.join(model_dir, sf_name), target_dtype=compute_dtype))
    else:
        raw.update(_read_safetensors_jax(os.path.join(model_dir, "model.safetensors"), target_dtype=compute_dtype))

    layers = []
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}"
        layers.append({
            "input_layernorm": raw[f"{p}.input_layernorm.weight"],
            "post_attention_layernorm": raw[f"{p}.post_attention_layernorm.weight"],
            "q_proj": raw[f"{p}.self_attn.q_proj.weight"],
            "k_proj": raw[f"{p}.self_attn.k_proj.weight"],
            "v_proj": raw[f"{p}.self_attn.v_proj.weight"],
            "o_proj": raw[f"{p}.self_attn.o_proj.weight"],
            "q_norm": raw[f"{p}.self_attn.q_norm.weight"],
            "k_norm": raw[f"{p}.self_attn.k_norm.weight"],
            "gate_proj": raw[f"{p}.mlp.gate_proj.weight"],
            "up_proj": raw[f"{p}.mlp.up_proj.weight"],
            "down_proj": raw[f"{p}.mlp.down_proj.weight"],
        })

    emb = raw["model.embed_tokens.weight"]
    lm_head = raw.get("lm_head.weight", emb)
    weights = {
        "embed_tokens": emb,
        "norm": raw["model.norm.weight"],
        "lm_head": lm_head,
        "layers": layers,
    }
    return weights, cfg


# ----------------------------------------------------------------------------- Qwen3 Forward in JAX
def rms_norm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    xf = x.astype(F32)
    n = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (n * weight.astype(F32)).astype(x.dtype)


def precompute_rope(seq_len: int, head_dim: int, rope_theta: float) -> tuple[jax.Array, jax.Array]:
    inv_freq = 1.0 / (rope_theta ** (jnp.arange(0, head_dim, 2, dtype=F32) / head_dim))
    pos = jnp.arange(seq_len, dtype=F32)
    freqs = jnp.einsum("i,j->ij", pos, inv_freq)
    emb = jnp.concatenate([freqs, freqs], axis=-1)
    return jnp.cos(emb), jnp.sin(emb)


def apply_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    hd = x.shape[-1]
    rot = jnp.concatenate([-x[..., hd // 2 :], x[..., : hd // 2]], axis=-1)
    c = cos[None, None, :, :].astype(F32)
    s = sin[None, None, :, :].astype(F32)
    return (x.astype(F32) * c + rot.astype(F32) * s).astype(x.dtype)


def _linear_qwen(x: jax.Array, w: jax.Array, compute_dtype, lora_ab: dict | None = None, lora_scale: float = 2.0):
    y = jnp.einsum("...i,oi->...o", x.astype(compute_dtype), w.astype(compute_dtype), preferred_element_type=F32)
    if lora_ab is not None:
        a = lora_ab["lora_A"].astype(compute_dtype)
        b = lora_ab["lora_B"].astype(compute_dtype)
        h_r = jnp.einsum("...i,ri->...r", x.astype(compute_dtype), a, preferred_element_type=F32).astype(compute_dtype)
        y = y + lora_scale * jnp.einsum("...r,or->...o", h_r, b, preferred_element_type=F32)
    return _cast_compute(y, compute_dtype)


def qwen3_layer(
    lw: dict,
    h: jax.Array,
    attn_mask: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    cfg: dict,
    lora_lw: dict | None = None,
    lora_scale: float = 2.0,
    compute_dtype=BF16,
) -> jax.Array:
    B, T, _ = h.shape
    n_h = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    n_rep = n_h // n_kv

    h_norm = rms_norm(h, lw["input_layernorm"], eps)
    q = _linear_qwen(h_norm, lw["q_proj"], compute_dtype, lora_lw["q_proj"] if lora_lw else None, lora_scale)
    k = _linear_qwen(h_norm, lw["k_proj"], compute_dtype, None, lora_scale)
    v = _linear_qwen(h_norm, lw["v_proj"], compute_dtype, lora_lw["v_proj"] if lora_lw else None, lora_scale)

    q = rms_norm(q.reshape(B, T, n_h, hd), lw["q_norm"], eps).transpose(0, 2, 1, 3)
    k = rms_norm(k.reshape(B, T, n_kv, hd), lw["k_norm"], eps).transpose(0, 2, 1, 3)
    v = v.reshape(B, T, n_kv, hd).transpose(0, 2, 1, 3)

    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)

    if n_rep > 1:
        k = jnp.repeat(k, n_rep, axis=1)
        v = jnp.repeat(v, n_rep, axis=1)

    causal = jnp.tril(jnp.ones((T, T), dtype=bool))[None, None, :, :]
    key_ok = attn_mask[:, None, None, :].astype(bool) | jnp.eye(T, dtype=bool)[None, None, :, :]
    mask = causal & key_ok

    scores = jnp.einsum("bhqd,bhkd->bhqk", q.astype(compute_dtype), k.astype(compute_dtype), preferred_element_type=F32)
    scores = scores / math.sqrt(hd)
    scores = jnp.where(mask, scores, -1e9)
    attn = jax.nn.softmax(scores, axis=-1)
    y = jnp.einsum("bhqk,bhkd->bhqd", attn.astype(compute_dtype), v.astype(compute_dtype), preferred_element_type=F32)
    y = y.transpose(0, 2, 1, 3).reshape(B, T, n_h * hd).astype(compute_dtype)

    h = h.astype(compute_dtype) + _linear_qwen(
        y, lw["o_proj"], compute_dtype, lora_lw["o_proj"] if lora_lw else None, lora_scale
    )

    m = rms_norm(h, lw["post_attention_layernorm"], eps)
    gate = _linear_qwen(m, lw["gate_proj"], compute_dtype)
    up = _linear_qwen(m, lw["up_proj"], compute_dtype)
    act = _cast_compute(jax.nn.silu(gate.astype(F32)) * up.astype(F32), compute_dtype)
    h = h.astype(F32) + _linear_qwen(act, lw["down_proj"], compute_dtype).astype(F32)
    return _cast_compute(h, compute_dtype)


def qwen3_lower(
    qw: dict,
    input_ids: jax.Array,
    attn_mask: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    cfg: dict,
    hook_layer: int,
    compute_dtype=BF16,
) -> jax.Array:
    h = _cast_compute(qw["embed_tokens"][input_ids], compute_dtype)
    for i in range(hook_layer + 1):
        h = qwen3_layer(qw["layers"][i], h, attn_mask, cos, sin, cfg, None, 0.0, compute_dtype)
    return h


def qwen3_upper_logits(
    qw: dict,
    h: jax.Array,
    attn_mask: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    cfg: dict,
    hook_layer: int,
    lora_params: dict | None = None,
    lora_scale: float = 2.0,
    compute_dtype=BF16,
    remat_layers: bool = True,
) -> jax.Array:
    for i in range(hook_layer + 1, cfg["num_hidden_layers"]):
        lora_lw = lora_params.get(str(i)) if lora_params else None
        if remat_layers:
            layer_fn = jax.checkpoint(lambda x, _lw=qw["layers"][i], _lora=lora_lw: qwen3_layer(
                _lw, x, attn_mask, cos, sin, cfg, _lora, lora_scale, compute_dtype
            ))
            h = layer_fn(h)
        else:
            h = qwen3_layer(qw["layers"][i], h, attn_mask, cos, sin, cfg, lora_lw, lora_scale, compute_dtype)
    h = rms_norm(h, qw["norm"], cfg["rms_norm_eps"])
    return _linear_qwen(h, qw["lm_head"], compute_dtype).astype(F32)


def qwen3_full(
    qw: dict,
    input_ids: jax.Array,
    attn_mask: jax.Array,
    cfg: dict,
    lora_params: dict | None = None,
    hook_layer: int = 13,
    lora_scale: float = 2.0,
    compute_dtype=BF16,
) -> jax.Array:
    T = input_ids.shape[1]
    cos, sin = precompute_rope(T, cfg["head_dim"], cfg["rope_theta"])
    h = qwen3_lower(qw, input_ids, attn_mask, cos, sin, cfg, hook_layer, compute_dtype)
    return qwen3_upper_logits(
        qw, h, attn_mask, cos, sin, cfg, hook_layer, lora_params, lora_scale, compute_dtype, remat_layers=False
    )


# ----------------------------------------------------------------------------- InlineLatentCanvas + LoRA in JAX
def _lin_init(key: jax.Array, out_f: int, in_f: int, bias: float | None = None, zeros: bool = False) -> dict:
    if zeros:
        w = jnp.zeros((out_f, in_f), F32)
    else:
        b = 1.0 / math.sqrt(in_f)
        w = jax.random.uniform(key, (out_f, in_f), F32, -b, b)
    p = {"weight": w}
    if bias is not None:
        p["bias"] = jnp.full((out_f,), bias, F32)
    return p


def _rms_init(d: int) -> dict:
    return {"weight": jnp.ones((d,), F32)}


def _graph_block_init(key: jax.Array, d: int, heads: int, edge_vocab: int = EDGE_VOCAB) -> dict:
    hd = d // heads
    inter = 8 * d // 3
    ks = jax.random.split(key, 6)
    return {
        "norm1": _rms_init(d),
        "norm2": _rms_init(d),
        "qkv_proj": _lin_init(ks[0], 3 * d, d),
        "ek": jax.random.normal(ks[1], (edge_vocab, heads, hd), F32) * 0.02,
        "ev": jax.random.normal(ks[2], (edge_vocab, heads, hd), F32) * 0.02,
        "o_proj": _lin_init(ks[3], d, 2 * d),
        "up_proj": _lin_init(ks[4], 2 * inter, d),
        "down_proj": _lin_init(ks[5], d, inter),
    }


def init_canvas_params(
    key: jax.Array,
    d_llm: int = 1024,
    d_canvas: int = 256,
    heads: int = 8,
    n_local: int = 28,
    n_reg: int = 4,
    n_core: int = 2,
    edge_vocab: int = EDGE_VOCAB,
) -> dict:
    """Initialize InlineLatentCanvas pytree matching PyTorch `state_dict()` names 1-to-1."""
    M = n_local + n_reg
    ks = iter(jax.random.split(key, 16 + n_core))
    return {
        "slot_emb": jax.random.normal(next(ks), (1, M, d_canvas), F32) * 0.02,
        "read_norm_h": _rms_init(d_llm),
        "read_norm_q": _rms_init(d_canvas),
        "read_q": _lin_init(next(ks), d_canvas, d_canvas),
        "read_k": _lin_init(next(ks), d_canvas, d_llm),
        "read_v": _lin_init(next(ks), d_canvas, d_llm),
        "read_out": _lin_init(next(ks), d_canvas, d_canvas),
        "core": {
            "norm_s": _rms_init(d_canvas),
            "norm_c": _rms_init(d_canvas),
            "norm_out": _rms_init(d_canvas),
            "in_proj": _lin_init(next(ks), d_canvas, d_canvas),
            "blocks": [_graph_block_init(next(ks), d_canvas, heads, edge_vocab) for _ in range(n_core)],
            "gate_proj": _lin_init(next(ks), d_canvas, 3 * d_canvas, bias=-1.0),
        },
        "write_norm_h": _rms_init(d_llm),
        "write_norm_s": _rms_init(d_canvas),
        "write_q": _lin_init(next(ks), d_canvas, d_llm),
        "write_k": _lin_init(next(ks), d_canvas, d_canvas),
        "write_v": _lin_init(next(ks), d_canvas, d_canvas),
        "norm_ctx": _rms_init(d_canvas),
        "gate_k": _lin_init(next(ks), d_llm, d_canvas),
        "norm_gk": _rms_init(d_llm),
        "norm_gq": _rms_init(d_llm),
        "w_out": _lin_init(next(ks), d_llm, d_canvas, zeros=True),
    }


def init_lora_params(key: jax.Array, cfg: dict, hook_layer: int, r: int = 16) -> dict:
    """Initialize PEFT-compatible upper-layer LoRA (layers `hook_layer+1..N-1`)."""
    d_llm = cfg["hidden_size"]
    q_out = cfg["num_attention_heads"] * cfg["head_dim"]
    v_out = cfg["num_key_value_heads"] * cfg["head_dim"]
    o_in = q_out

    dims = {
        "q_proj": (d_llm, q_out),
        "v_proj": (d_llm, v_out),
        "o_proj": (o_in, d_llm),
    }
    lora = {}
    layer_ids = range(hook_layer + 1, cfg["num_hidden_layers"])
    ks = iter(jax.random.split(key, max(1, len(layer_ids) * 3)))
    for l_idx in layer_ids:
        l_dict = {}
        for proj, (in_f, out_f) in dims.items():
            bound = 1.0 / math.sqrt(in_f)
            l_dict[proj] = {
                "lora_A": jax.random.uniform(next(ks), (r, in_f), F32, -bound, bound),
                "lora_B": jnp.zeros((out_f, r), F32),
            }
        lora[str(l_idx)] = l_dict
    return lora


def _lin_f32(x: jax.Array, p: dict) -> jax.Array:
    y = jnp.einsum("...i,oi->...o", x.astype(F32), p["weight"].astype(F32), preferred_element_type=F32)
    return y + p["bias"].astype(F32) if "bias" in p else y


def _graph_core_block_f32(bp: dict, x: jax.Array, nbr: jax.Array, et: jax.Array, heads: int) -> jax.Array:
    B, M, D = x.shape
    hd = D // heads
    h = rms_norm(x, bp["norm1"]["weight"], 1e-6)
    q, k_all, v_all = jnp.split(_lin_f32(h, bp["qkv_proj"]), 3, axis=-1)
    q = q.reshape(B, M, heads, hd)

    k_g = k_all[:, nbr, :].reshape(B, M, nbr.shape[1], heads, hd) + bp["ek"][et][None, ...]
    v_g = v_all[:, nbr, :].reshape(B, M, nbr.shape[1], heads, hd) + bp["ev"][et][None, ...]

    valid = (et != E_PAD)[None, :, :, None]
    scores = jnp.einsum("bmhd,bmkhd->bmkh", q, k_g) / math.sqrt(hd)
    scores = jnp.where(valid, scores, -1e4)
    attn = jax.nn.softmax(scores, axis=2)
    y_attn = jnp.einsum("bmkh,bmkhd->bmhd", attn, v_g).reshape(B, M, D)

    v_flat = v_g.reshape(B, M, nbr.shape[1], D)
    y_max = jnp.max(jnp.where(valid, v_flat, -1e4), axis=2)
    y_max = jnp.where(jnp.any(valid, axis=2), y_max, 0.0)

    x = x + _lin_f32(jnp.concatenate([y_attn, y_max], axis=-1), bp["o_proj"])
    g, u = jnp.split(_lin_f32(rms_norm(x, bp["norm2"]["weight"], 1e-6), bp["up_proj"]), 2, axis=-1)
    return x + _lin_f32(jax.nn.silu(g) * u, bp["down_proj"])


def contractive_core_f32(cp_core: dict, s: jax.Array, e: jax.Array, nbr: jax.Array, et: jax.Array, heads: int) -> jax.Array:
    ns = rms_norm(s, cp_core["norm_s"]["weight"], 1e-6)
    cand = ns + _lin_f32(e, cp_core["in_proj"])
    for bp in cp_core["blocks"]:
        cand = _graph_core_block_f32(bp, cand, nbr, et, heads)
    g_in = jnp.concatenate([ns, rms_norm(cand, cp_core["norm_c"]["weight"], 1e-6), e], axis=-1)
    g = jax.nn.sigmoid(_lin_f32(g_in, cp_core["gate_proj"]))
    return rms_norm((1.0 - g) * s + g * cand, cp_core["norm_out"]["weight"], 1e-6)


def canvas_read_prompt_f32(cp: dict, h_mid: jax.Array, prompt_mask: jax.Array, heads: int) -> jax.Array:
    B, T, _ = h_mid.shape
    M, d_c = cp["slot_emb"].shape[1], cp["slot_emb"].shape[2]
    hd = d_c // heads

    q_in = jnp.broadcast_to(rms_norm(cp["slot_emb"], cp["read_norm_q"]["weight"], 1e-6), (B, M, d_c))
    h_in = rms_norm(h_mid.astype(F32), cp["read_norm_h"]["weight"], 1e-6)

    q = _lin_f32(q_in, cp["read_q"]).reshape(B, M, heads, hd)
    k = _lin_f32(h_in, cp["read_k"]).reshape(B, T, heads, hd)
    v = _lin_f32(h_in, cp["read_v"]).reshape(B, T, heads, hd)

    scores = jnp.einsum("bmhd,bthd->bmht", q, k) / math.sqrt(hd)
    scores = jnp.where(prompt_mask[:, None, None, :], scores, -1e4)
    attn = jax.nn.softmax(scores, axis=-1)
    has_p = jnp.any(prompt_mask, axis=1)[:, None, None, None]
    attn = jnp.where(has_p, attn, 0.0)
    ctx = jnp.einsum("bmht,bthd->bmhd", attn, v).reshape(B, M, d_c)
    return cp["slot_emb"] + _lin_f32(ctx, cp["read_out"])


def canvas_think_f32(
    cp: dict, e_c: jax.Array, nbr: jax.Array, et: jax.Array, k_iters, grad_iters: int, heads: int
) -> jax.Array:
    s = e_c * jax.lax.rsqrt(jnp.mean(e_c * e_c, axis=-1, keepdims=True) + 1e-6)
    if isinstance(k_iters, int) and k_iters <= 0:
        return s

    cp_core = cp["core"]
    core_ng, e_ng = jax.lax.stop_gradient(cp_core), jax.lax.stop_gradient(e_c)
    n_nograd = jnp.maximum(k_iters - grad_iters, 0)
    s = jax.lax.fori_loop(
        0, n_nograd, lambda _, st: contractive_core_f32(core_ng, st, e_ng, nbr, et, heads), s
    )
    s = jax.lax.stop_gradient(s)
    n_active = jnp.minimum(k_iters, grad_iters)
    step_fn = jax.checkpoint(lambda st: contractive_core_f32(cp_core, st, e_c, nbr, et, heads))
    for i in range(grad_iters):
        s = jnp.where(i >= grad_iters - n_active, step_fn(s), s)
    return s


def canvas_write_back_f32(cp: dict, h_mid: jax.Array, s_c: jax.Array, heads: int) -> jax.Array:
    B, T, d_llm = h_mid.shape
    M, d_c = s_c.shape[1], s_c.shape[2]
    hd = d_c // heads

    h_f = h_mid.astype(F32)
    q = _lin_f32(rms_norm(h_f, cp["write_norm_h"]["weight"], 1e-6), cp["write_q"]).reshape(B, T, heads, hd)
    s_in = rms_norm(s_c.astype(F32), cp["write_norm_s"]["weight"], 1e-6)
    k = _lin_f32(s_in, cp["write_k"]).reshape(B, M, heads, hd)
    v = _lin_f32(s_in, cp["write_v"]).reshape(B, M, heads, hd)

    scores = jnp.einsum("bthd,bmhd->bthm", q, k) / math.sqrt(hd)
    attn = jax.nn.softmax(scores, axis=-1)
    ctx = jnp.einsum("bthm,bmhd->bthd", attn, v).reshape(B, T, d_c)
    ctx_n = rms_norm(ctx, cp["norm_ctx"]["weight"], 1e-6)

    key = rms_norm(_lin_f32(ctx_n, cp["gate_k"]), cp["norm_gk"]["weight"], 1e-6)
    qry = rms_norm(h_f, cp["norm_gq"]["weight"], 1e-6)
    g_raw = jnp.sum(key * qry, axis=-1) / math.sqrt(d_llm)
    g = jax.nn.sigmoid(jnp.sign(g_raw) * jnp.sqrt(jnp.maximum(jnp.abs(g_raw), 1e-6)))[..., None]
    return g * _lin_f32(ctx_n, cp["w_out"])


def apply_inline_canvas(
    cp: dict,
    h_mid: jax.Array,
    prompt_mask: jax.Array,
    nbr: jax.Array,
    et: jax.Array,
    k_iters,
    grad_iters: int,
    heads: int,
) -> tuple[jax.Array, jax.Array]:
    e_c = canvas_read_prompt_f32(cp, h_mid, prompt_mask, heads)
    if isinstance(k_iters, int) and k_iters <= 0:
        s0 = e_c * jax.lax.rsqrt(jnp.mean(e_c * e_c, axis=-1, keepdims=True) + 1e-6)
        return h_mid, s0
    s_c = canvas_think_f32(cp, e_c, nbr, et, k_iters, grad_iters, heads)
    delta = canvas_write_back_f32(cp, h_mid, s_c, heads)
    T = h_mid.shape[1]
    pos_idx = jnp.arange(T)[None, :]
    last_p = jnp.max(jnp.where(prompt_mask, pos_idx, -1), axis=1, keepdims=True)
    write_mask = ((pos_idx >= last_p) & (last_p >= 0))[..., None].astype(F32)
    h_new = (h_mid.astype(F32) + delta * write_mask).astype(h_mid.dtype)
    return h_new, s_c


# ----------------------------------------------------------------------------- Loss & Checkpoint Helpers
def _masked_ce_sum_and_cnt(logits: jax.Array, labels: jax.Array) -> tuple[jax.Array, jax.Array]:
    shift_logits = logits[:, :-1, :].astype(F32)
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    safe_labels = jnp.where(valid, shift_labels, 0)
    per_tok = optax.softmax_cross_entropy_with_integer_labels(shift_logits, safe_labels)
    ce_sum = jnp.sum(jnp.where(valid, per_tok, 0.0))
    cnt = jnp.sum(valid.astype(F32))
    return ce_sum, cnt


def cpet_split_loss(
    trainable: dict,
    frozen_qwen: dict,
    batch: dict,
    key: jax.Array,
    cfg: dict,
    hook_layer: int,
    nbr: jax.Array,
    et: jax.Array,
    heads: int,
    k_min: int,
    k_max: int,
    grad_iters: int,
    k2_extra: int,
    fp_weight: float,
    lora_scale: float,
    compute_dtype=BF16,
):
    T = batch["input_ids"].shape[1]
    cos, sin = precompute_rope(T, cfg["head_dim"], cfg["rope_theta"])
    # Run frozen lower layers 0..hook_layer ONCE per batch
    h_mid = jax.lax.stop_gradient(
        qwen3_lower(frozen_qwen, batch["input_ids"], batch["attn_mask"], cos, sin, cfg, hook_layer, compute_dtype)
    )

    @jax.checkpoint
    def upper_ce(h_in: jax.Array, lora_p: dict | None) -> jax.Array:
        logits = qwen3_upper_logits(
            frozen_qwen, h_in, batch["attn_mask"], cos, sin, cfg,
            hook_layer, lora_p, lora_scale, compute_dtype, remat_layers=True,
        )
        ce_sum, cnt = _masked_ce_sum_and_cnt(logits, batch["labels"])
        return ce_sum / jnp.maximum(cnt, 1.0)

    k1 = jax.random.randint(key, (), k_min, k_max + 1)
    cp = trainable["canvas"]
    lp = trainable.get("lora")

    h1, s1 = apply_inline_canvas(cp, h_mid, batch["prompt_mask"], nbr, et, k1, grad_iters, heads)
    loss1 = upper_ce(h1, lp)
    s1_det = jax.lax.stop_gradient(s1)

    h2, s2 = apply_inline_canvas(cp, h_mid, batch["prompt_mask"], nbr, et, k1 + k2_extra, k2_extra, heads)
    loss2 = upper_ce(h2, lp)

    fp_loss = jnp.mean((s2.astype(F32) - s1_det.astype(F32)) ** 2)
    total = 0.5 * loss1 + 0.5 * loss2 + fp_weight * fp_loss
    return total, (loss1, loss2, fp_loss)


def flatten_torch(p, prefix: str = "") -> dict[str, np.ndarray]:
    out = {}
    if isinstance(p, dict):
        for k, v in p.items():
            out.update(flatten_torch(v, f"{prefix}{k}."))
    elif isinstance(p, list):
        for i, v in enumerate(p):
            out.update(flatten_torch(v, f"{prefix}{i}."))
    else:
        out[prefix[:-1]] = np.asarray(p, dtype=np.float32)
    return out


def unflatten_from_flat(template, flat: dict[str, np.ndarray], prefix: str = ""):
    if isinstance(template, dict):
        return {k: unflatten_from_flat(v, flat, f"{prefix}{k}.") for k, v in template.items()}
    if isinstance(template, list):
        return [unflatten_from_flat(v, flat, f"{prefix}{i}.") for i, v in enumerate(template)]
    key = prefix[:-1]
    if key in flat:
        return jnp.asarray(flat[key], dtype=F32)
    return template


def save_checkpoint(out_prefix: str, trainable_host: dict, meta: dict):
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    flat_canvas = flatten_torch(trainable_host["canvas"])
    np.savez(out_prefix + "_canvas.npz", **flat_canvas)
    json.dump(meta, open(out_prefix + ".json", "w", encoding="utf-8"), indent=1)

    if meta.get("use_lora") and trainable_host.get("lora"):
        from safetensors.numpy import save_file

        lora_dir = out_prefix + "_lora"
        os.makedirs(lora_dir, exist_ok=True)
        tensors = {}
        for l_str, projs in trainable_host["lora"].items():
            for proj, ab in projs.items():
                tensors[f"base_model.model.model.layers.{l_str}.self_attn.{proj}.lora_A.weight"] = np.asarray(
                    ab["lora_A"], dtype=np.float32
                )
                tensors[f"base_model.model.model.layers.{l_str}.self_attn.{proj}.lora_B.weight"] = np.asarray(
                    ab["lora_B"], dtype=np.float32
                )
        save_file(tensors, os.path.join(lora_dir, "adapter_model.safetensors"))
        r = int(meta["lora_r"])
        upper = sorted(int(k) for k in trainable_host["lora"].keys())
        adapter_cfg = {
            "base_model_name_or_path": meta["model"],
            "bias": "none",
            "fan_in_fan_out": False,
            "inference_mode": True,
            "layers_to_transform": upper,
            "lora_alpha": 2 * r,
            "lora_dropout": 0.05,
            "peft_type": "LORA",
            "r": r,
            "target_modules": ["q_proj", "v_proj", "o_proj"],
            "task_type": "CAUSAL_LM",
            "use_dora": False,
            "use_rslora": False,
        }
        json.dump(adapter_cfg, open(os.path.join(lora_dir, "adapter_config.json"), "w", encoding="utf-8"), indent=2)

    try:
        export_to_pytorch(out_prefix)
    except ImportError:
        pass


def export_to_pytorch(ckpt_prefix: str) -> str:
    import torch

    npz = np.load(ckpt_prefix + "_canvas.npz")
    sd = {k: torch.from_numpy(npz[k].copy()) for k in npz.files}
    pt_path = ckpt_prefix + ".pt"
    torch.save(sd, pt_path)
    return pt_path


def load_trainable_from_prefix(ckpt_prefix: str, template: dict) -> dict:
    trainable = dict(template)
    c_npz_path = ckpt_prefix + "_canvas.npz"
    if os.path.exists(c_npz_path):
        z = np.load(c_npz_path)
        trainable["canvas"] = unflatten_from_flat(template["canvas"], {k: z[k] for k in z.files})
    lora_sf = os.path.join(ckpt_prefix + "_lora", "adapter_model.safetensors")
    if trainable.get("lora") is not None and os.path.exists(lora_sf):
        raw = _read_safetensors_jax(lora_sf, target_dtype=F32)
        for l_str, projs in trainable["lora"].items():
            for proj in projs:
                ka = f"base_model.model.model.layers.{l_str}.self_attn.{proj}.lora_A.weight"
                kb = f"base_model.model.model.layers.{l_str}.self_attn.{proj}.lora_B.weight"
                if ka in raw and kb in raw:
                    projs[proj]["lora_A"] = raw[ka]
                    projs[proj]["lora_B"] = raw[kb]
    return trainable


# ----------------------------------------------------------------------------- Stage 1: Data Prep
SOURCE_ID = {"swesmith": 0, "deepseek_code": 1, "py_trace": 2}


def _pack_static_arrays(rows: list[dict], tok, seq_len: int) -> dict[str, np.ndarray]:
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = tok.eos_token_id
    packed_ids, packed_attn, packed_pm, packed_lbl, packed_src = [], [], [], [], []

    for r in rows:
        p_ids = tok.encode(r["prompt"], add_special_tokens=False)
        a_ids = tok.encode(r["target"], add_special_tokens=False) + [eos_id]
        if len(p_ids) >= seq_len - 4:
            keep_p = max(16, seq_len - min(len(a_ids), seq_len // 2))
            head = min(128, keep_p // 3)
            tail = keep_p - head
            p_ids = p_ids[:head] + p_ids[-tail:]
        max_a = seq_len - len(p_ids)
        if max_a < 2:
            continue
        a_ids = a_ids[:max_a]
        full = p_ids + a_ids
        lp, la = len(p_ids), len(a_ids)
        if la == 0:
            continue

        ids = np.full((seq_len,), pad_id, dtype=np.int32)
        attn = np.zeros((seq_len,), dtype=bool)
        pm = np.zeros((seq_len,), dtype=bool)
        lbl = np.full((seq_len,), -100, dtype=np.int32)

        ids[: lp + la] = np.asarray(full, dtype=np.int32)
        attn[: lp + la] = True
        pm[:lp] = True
        lbl[lp : lp + la] = np.asarray(a_ids, dtype=np.int32)
        if not np.any(lbl[1:] != -100):
            continue

        packed_ids.append(ids)
        packed_attn.append(attn)
        packed_pm.append(pm)
        packed_lbl.append(lbl)
        packed_src.append(SOURCE_ID.get(r.get("source", "swesmith"), 0))

    return {
        "input_ids": np.stack(packed_ids),
        "attn_mask": np.stack(packed_attn),
        "prompt_mask": np.stack(packed_pm),
        "labels": np.stack(packed_lbl),
        "source_id": np.asarray(packed_src, dtype=np.int32),
    }


def cmd_prepare(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    os.makedirs(args.data_dir, exist_ok=True)
    if args.task == "py_trace":
        from inline_canvas import gen_py_trace_sample

        rng_tr = random.Random(args.seed)
        rng_va = random.Random(9000 + args.seed)
        tr_rows = [
            {"prompt": p, "target": t, "source": "py_trace"}
            for p, t in (gen_py_trace_sample(rng_tr, n_steps=rng_tr.randint(3, args.train_depth)) for _ in range(args.max_train))
        ]
        va_rows = [
            {"prompt": p, "target": t, "source": "py_trace"}
            for p, t in (gen_py_trace_sample(rng_va, n_steps=args.val_depth) for _ in range(args.max_val))
        ]
    else:
        from train_inline_agent import prepare_mixed_dataset

        max_t = min(args.max_target_tokens, max(64, args.seq_len // 3))
        max_p = max(64, args.seq_len - max_t)
        tr_rows, va_rows = prepare_mixed_dataset(
            args.data_dir,
            tok,
            max_train=args.max_train,
            max_val=args.max_val,
            code_ratio=args.code_ratio,
            max_prompt_tokens=max_p,
            max_target_tokens=max_t,
        )

    tr_np = _pack_static_arrays(tr_rows, tok, args.seq_len)
    va_np = _pack_static_arrays(va_rows, tok, args.seq_len)
    np.savez(os.path.join(args.data_dir, "train.npz"), **tr_np)
    np.savez(os.path.join(args.data_dir, "val.npz"), **va_np)
    print(f"prepared static arrays T={args.seq_len}: train={len(tr_np['input_ids'])} val={len(va_np['input_ids'])}", flush=True)


# ----------------------------------------------------------------------------- Stage 2: TPU Train
def _make_mesh():
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    devs = jax.devices()
    mesh = Mesh(np.array(devs), ("data",))
    return devs, NamedSharding(mesh, P("data")), NamedSharding(mesh, P())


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
        "canvas": init_canvas_params(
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
        f"JAX Split-Stage on {len(devs)}x {devs[0].platform} (dtype={jnp.dtype(dtype).name}): "
        f"canvas={n_can:.2f}M lora={n_lor:.2f}M hook={hook_layer}",
        flush=True,
    )

    z = np.load(os.path.join(args.data_dir, "train.npz"))
    tr_data = {
        k: jax.device_put(jnp.asarray(z[k]), rep)
        for k in ("input_ids", "attn_mask", "prompt_mask", "labels")
    }
    N = int(z["input_ids"].shape[0])

    frozen_qwen = jax.device_put(frozen_qwen, rep)
    trainable = jax.device_put(trainable, rep)

    warm = min(100, max(1, args.steps // 10))
    sched = optax.join_schedules(
        [optax.linear_schedule(0.0, args.lr, warm),
         optax.cosine_decay_schedule(args.lr, max(1, args.steps - warm), alpha=0.1)],
        [warm],
    )
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, b1=0.9, b2=0.95, weight_decay=0.05))
    opt_state = jax.device_put(tx.init(trainable), rep)

    lora_scale = 2.0

    def one_step(carry, step_key):
        params, o_st = carry
        k_idx, k_cpet = jax.random.split(step_key)
        idx = jax.random.randint(k_idx, (args.bs,), 0, N)
        batch = {k: jax.lax.with_sharding_constraint(v[idx], data_sh) for k, v in tr_data.items()}

        def fn(p):
            return cpet_split_loss(
                p, frozen_qwen, batch, k_cpet, cfg, hook_layer, nbr, et,
                args.heads, args.k_min, args.k_max, args.grad_iters, args.k2_extra,
                args.fp_weight, lora_scale, dtype,
            )

        (loss, (_l1, _l2, fp)), grads = jax.value_and_grad(fn, has_aux=True)(params)
        updates, o_st = tx.update(grads, o_st, params)
        return (optax.apply_updates(params, updates), o_st), jnp.stack([loss, fp])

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
        "use_lora": bool(args.use_lora),
        "lora_r": int(args.lora_r),
        "steps": 0,
        "trainer": "jax_tpu",
    }

    step, t0, losses, fps = 0, time.time(), [], []
    t_warm, s_warm = None, 0
    log_every = max(args.k_scan, min(50, args.steps))

    while step < args.steps:
        key, sub = jax.random.split(key)
        trainable, opt_state, stats = chunk_fn(trainable, opt_state, sub)
        step += args.k_scan
        losses.append(stats[0])
        fps.append(stats[1])

        if t_warm is None:
            jax.block_until_ready(stats)
            t_warm, s_warm = time.time(), step
            print(f"XLA compiled + first {args.k_scan} steps in {t_warm - t0:.1f}s", flush=True)

        if step % log_every == 0 or step >= args.steps:
            avg_l = float(jnp.stack(losses[-5:]).mean())
            avg_fp = float(jnp.stack(fps[-5:]).mean())
            el = max(time.time() - t_warm, 1e-6)
            sps = ((step - s_warm) * args.bs / el) if step > s_warm else (step * args.bs / max(time.time() - t0, 1e-6))
            rate_step = (step - s_warm) / el if step > s_warm else step / max(time.time() - t0, 1e-6)
            eta = (args.steps - step) / max(rate_step, 1e-6) / 60.0
            print(f"step {step}/{args.steps} loss={avg_l:.4f} fp={avg_fp:.5f} | {rate_step:.2f} step/s {sps:.0f} samp/s eta {eta:.1f}m",
                  flush=True)

        if args.save_every and step % args.save_every == 0 and step < args.steps:
            meta["steps"] = step
            save_checkpoint(args.out, jax.device_get(trainable), meta)

    meta["steps"] = step
    save_checkpoint(args.out, jax.device_get(trainable), meta)
    print(f"saved {args.out}_canvas.npz ({time.time() - t0:.1f}s)", flush=True)


# ----------------------------------------------------------------------------- Stage 3: Eval & Export
def cmd_eval(args):
    devs, data_sh, rep = _make_mesh()
    n_dev = len(devs)
    meta = json.load(open(args.ckpt + ".json", encoding="utf-8"))
    dtype = _resolve_dtype(args.dtype, args.fp32, devs)

    frozen_qwen, cfg = load_qwen3_jax(meta["model"], compute_dtype=dtype)
    hook_layer = int(meta["hook_layer"])
    heads = int(meta["heads"])
    nbr_np, et_np = build_small_world_graph_np(
        meta.get("n_local", 28), meta.get("n_reg", 4), 12
    )
    nbr = jax.device_put(jnp.asarray(nbr_np, dtype=jnp.int32), rep)
    et = jax.device_put(jnp.asarray(et_np, dtype=jnp.int32), rep)

    key = jax.random.key(0)
    template = {
        "canvas": init_canvas_params(
            key, d_llm=cfg["hidden_size"], d_canvas=meta["d_canvas"], heads=heads,
            n_local=meta.get("n_local", 28), n_reg=meta.get("n_reg", 4), n_core=meta.get("n_core", 2),
        )
    }
    if meta.get("use_lora"):
        template["lora"] = init_lora_params(key, cfg, hook_layer=hook_layer, r=meta.get("lora_r", 16))
    trainable = load_trainable_from_prefix(args.ckpt, template)
    frozen_qwen = jax.device_put(frozen_qwen, rep)
    trainable = jax.device_put(trainable, rep)

    va = np.load(os.path.join(args.data_dir, "val.npz"))
    N = int(va["input_ids"].shape[0])
    T = int(va["input_ids"].shape[1])
    bs = args.bs
    assert bs % n_dev == 0
    cos, sin = precompute_rope(T, cfg["head_dim"], cfg["rope_theta"])
    lora_scale = 2.0

    def make_eval_fn(k_val: int):
        @jax.jit
        def eval_batch(params, ids, attn, pm, lbls):
            ids = jax.lax.with_sharding_constraint(ids, data_sh)
            attn = jax.lax.with_sharding_constraint(attn, data_sh)
            pm = jax.lax.with_sharding_constraint(pm, data_sh)
            lbls = jax.lax.with_sharding_constraint(lbls, data_sh)
            h_mid = qwen3_lower(frozen_qwen, ids, attn, cos, sin, cfg, hook_layer, dtype)
            if k_val > 0:
                h_mid, _ = apply_inline_canvas(params["canvas"], h_mid, pm, nbr, et, k_val, k_val, heads)
            logits = qwen3_upper_logits(
                frozen_qwen, h_mid, attn, cos, sin, cfg,
                hook_layer, params.get("lora"), lora_scale, dtype, remat_layers=False,
            )
            shift_logits = logits[:, :-1, :].astype(F32)
            shift_labels = lbls[:, 1:]
            valid = shift_labels != -100
            safe_lbl = jnp.where(valid, shift_labels, 0)
            per_tok = optax.softmax_cross_entropy_with_integer_labels(shift_logits, safe_lbl)
            ce_per_ex = jnp.sum(jnp.where(valid, per_tok, 0.0), axis=1)
            tok_per_ex = jnp.sum(valid.astype(F32), axis=1)
            return ce_per_ex, tok_per_ex

        return eval_batch

    ks = [int(x) for x in args.ks.split(",")]
    src_arr = va["source_id"] if "source_id" in va.files else np.zeros((N,), dtype=np.int32)
    results = {}

    for k in ks:
        fn = make_eval_fn(k)
        tot_ce, tot_tok = 0.0, 0.0
        src_ce, src_tok = {0: 0.0, 1: 0.0, 2: 0.0}, {0: 0.0, 1: 0.0, 2: 0.0}
        for s_idx in range(0, N, bs):
            e_idx = min(N, s_idx + bs)
            cur = e_idx - s_idx
            pad_n = bs - cur

            def _pad(arr):
                sub = arr[s_idx:e_idx]
                if pad_n == 0:
                    return jnp.asarray(sub)
                pad_shape = ((0, pad_n),) + ((0, 0),) * (sub.ndim - 1)
                return jnp.asarray(np.pad(sub, pad_shape, mode="constant", constant_values=0))

            lbl_sub = va["labels"][s_idx:e_idx]
            if pad_n > 0:
                lbl_sub = np.pad(lbl_sub, ((0, pad_n), (0, 0)), mode="constant", constant_values=-100)

            ce_ex, tok_ex = fn(
                trainable, _pad(va["input_ids"]), _pad(va["attn_mask"]), _pad(va["prompt_mask"]), jnp.asarray(lbl_sub)
            )
            ce_np = np.asarray(ce_ex)[:cur]
            tk_np = np.asarray(tok_ex)[:cur]
            tot_ce += float(ce_np.sum())
            tot_tok += float(tk_np.sum())
            for sid in (0, 1, 2):
                m = src_arr[s_idx:e_idx] == sid
                if np.any(m):
                    src_ce[sid] += float(ce_np[m].sum())
                    src_tok[sid] += float(tk_np[m].sum())

        avg_ce = tot_ce / max(1.0, tot_tok)
        ppl = math.exp(min(avg_ce, 20.0))
        swe_ppl = math.exp(min(src_ce[0] / max(1.0, src_tok[0]), 20.0)) if src_tok[0] > 0 else None
        code_ppl = math.exp(min(src_ce[1] / max(1.0, src_tok[1]), 20.0)) if src_tok[1] > 0 else None
        results[f"k{k}"] = {"ce": avg_ce, "ppl": ppl, "swesmith_ppl": swe_ppl, "code_ppl": code_ppl}
        sp_s = f" swe_ppl={swe_ppl:6.2f}" if swe_ppl is not None else ""
        cp_s = f" code_ppl={code_ppl:6.2f}" if code_ppl is not None else ""
        print(f"TPU K={k:2d} | val_ce={avg_ce:.4f} ppl={ppl:6.2f}{sp_s}{cp_s}", flush=True)

    out_json = args.ckpt + "_tpu_eval.json"
    json.dump(results, open(out_json, "w", encoding="utf-8"), indent=1)
    print(f"wrote {out_json}", flush=True)


def cmd_export(args):
    pt_path = export_to_pytorch(args.ckpt)
    print(f"exported PyTorch checkpoint: {pt_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--task", choices=["py_trace", "agent_mix"], default="agent_mix")
    p_prep.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p_prep.add_argument("--data-dir", default="data_cache/tpu512")
    p_prep.add_argument("--seq-len", type=int, default=512)
    p_prep.add_argument("--max-train", type=int, default=6000)
    p_prep.add_argument("--max-val", type=int, default=200)
    p_prep.add_argument("--code-ratio", type=float, default=0.30)
    p_prep.add_argument("--max-target-tokens", type=int, default=192)
    p_prep.add_argument("--train-depth", type=int, default=6)
    p_prep.add_argument("--val-depth", type=int, default=6)
    p_prep.add_argument("--seed", type=int, default=0)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p_tr.add_argument("--data-dir", default="data_cache/tpu512")
    p_tr.add_argument("--hook-layer", type=int, default=None)
    p_tr.add_argument("--d-canvas", type=int, default=256)
    p_tr.add_argument("--heads", type=int, default=8)
    p_tr.add_argument("--n-local", type=int, default=28)
    p_tr.add_argument("--n-reg", type=int, default=4)
    p_tr.add_argument("--n-core", type=int, default=2)
    p_tr.add_argument("--k-sw", type=int, default=12)
    p_tr.add_argument("--use-lora", action="store_true", default=True)
    p_tr.add_argument("--no-lora", dest="use_lora", action="store_false")
    p_tr.add_argument("--lora-r", type=int, default=16)
    p_tr.add_argument("--init-ckpt", default=None)
    p_tr.add_argument("--steps", type=int, default=1200)
    p_tr.add_argument("--bs", type=int, default=32)
    p_tr.add_argument("--k-scan", type=int, default=10)
    p_tr.add_argument("--lr", type=float, default=2e-4)
    p_tr.add_argument("--k-min", type=int, default=2)
    p_tr.add_argument("--k-max", type=int, default=12)
    p_tr.add_argument("--grad-iters", type=int, default=3)
    p_tr.add_argument("--k2-extra", type=int, default=3)
    p_tr.add_argument("--fp-weight", type=float, default=0.05)
    p_tr.add_argument("--save-every", type=int, default=600)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p_tr.add_argument("--fp32", action="store_true")
    p_tr.add_argument("--out", default="ckpt/tpu_inline")

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--ckpt", default="ckpt/tpu_inline")
    p_ev.add_argument("--data-dir", default="data_cache/tpu512")
    p_ev.add_argument("--ks", default="0,1,2,4,8,16")
    p_ev.add_argument("--bs", type=int, default=32)
    p_ev.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p_ev.add_argument("--fp32", action="store_true")

    p_ex = sub.add_parser("export")
    p_ex.add_argument("--ckpt", default="ckpt/tpu_inline")

    args = ap.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    else:
        cmd_export(args)


if __name__ == "__main__":
    main()
