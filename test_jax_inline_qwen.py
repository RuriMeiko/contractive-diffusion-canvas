"""Parity and smoke tests for Pure-JAX TPU trainer (`jax_inline_qwen.py`)."""
import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import torch

from inline_canvas import InlineLatentCanvas
from jax_inline_qwen import (
    BF16,
    F16,
    F32,
    apply_inline_canvas,
    build_small_world_graph_np,
    canvas_read_prompt_f32,
    canvas_think_f32,
    canvas_write_back_f32,
    export_to_pytorch,
    init_canvas_params,
    init_lora_params,
    load_qwen3_jax,
    precompute_rope,
    qwen3_full,
    qwen3_lower,
    qwen3_upper_logits,
    save_checkpoint,
    unflatten_from_flat,
)
from train_inline_agent import build_agent_model


def test_qwen3_jax_matches_hf_pytorch():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "Qwen/Qwen3-0.6B"
    tok = AutoTokenizer.from_pretrained(model_id)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    ids1 = tok.encode("def gcd(a, b):\n    while b:", add_special_tokens=False)[:16]
    ids2 = tok.encode("Fix the bug in repository module foo/bar.py by updating return types.", add_special_tokens=False)[:24]
    T = max(len(ids1), len(ids2))

    ids_np = np.full((2, T), pad_id, dtype=np.int32)
    mask_np = np.zeros((2, T), dtype=np.int64)
    ids_np[0, : len(ids1)] = ids1
    mask_np[0, : len(ids1)] = 1
    ids_np[1, : len(ids2)] = ids2
    mask_np[1, : len(ids2)] = 1

    pt_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()
    with torch.no_grad():
        pt_logits = pt_model(
            input_ids=torch.from_numpy(ids_np).long(),
            attention_mask=torch.from_numpy(mask_np),
        ).logits.numpy()
    del pt_model

    qw_f32, cfg = load_qwen3_jax(model_id, compute_dtype=F32)
    jax_logits = np.asarray(
        qwen3_full(qw_f32, jnp.asarray(ids_np), jnp.asarray(mask_np, dtype=bool), cfg, compute_dtype=F32)
    )

    valid = mask_np.astype(bool)
    max_diff = np.abs(pt_logits[valid] - jax_logits[valid]).max()
    assert max_diff < 2e-3, f"fp32 logit max_abs_diff={max_diff}"
    assert np.array_equal(pt_logits[valid].argmax(-1), jax_logits[valid].argmax(-1))

    # Also verify bf16 and fp16 inference preserve valid argmax closely
    qw_bf16, _ = load_qwen3_jax(model_id, compute_dtype=BF16)
    bf16_logits = np.asarray(
        qwen3_full(qw_bf16, jnp.asarray(ids_np), jnp.asarray(mask_np, dtype=bool), cfg, compute_dtype=BF16)
    )
    agree = float(np.mean(pt_logits[valid].argmax(-1) == bf16_logits[valid].argmax(-1)))
    assert agree >= 0.90, f"bf16 top-1 agreement too low: {agree}"

    qw_f16, _ = load_qwen3_jax(model_id, compute_dtype=F16)
    f16_logits = np.asarray(
        qwen3_full(qw_f16, jnp.asarray(ids_np), jnp.asarray(mask_np, dtype=bool), cfg, compute_dtype=F16)
    )
    assert np.isfinite(f16_logits[valid]).all(), "fp16 logits produced NaN/Inf"
    agree16 = float(np.mean(pt_logits[valid].argmax(-1) == f16_logits[valid].argmax(-1)))
    assert agree16 >= 0.95, f"fp16 top-1 agreement too low: {agree16}"


def test_jax_canvas_matches_pytorch_canvas():
    torch.manual_seed(7)
    d_llm, d_canvas, heads, n_local, n_reg, n_core = 64, 32, 4, 12, 2, 2
    pt_c = InlineLatentCanvas(
        d_llm=d_llm, d_canvas=d_canvas, heads=heads, n_local=n_local, n_reg=n_reg, n_core=n_core
    ).eval()

    flat_pt = {k: v.detach().numpy() for k, v in pt_c.state_dict().items()}
    template = init_canvas_params(
        jax.random.key(0), d_llm=d_llm, d_canvas=d_canvas, heads=heads,
        n_local=n_local, n_reg=n_reg, n_core=n_core,
    )
    jax_cp = unflatten_from_flat(template, flat_pt)
    nbr_np, et_np = build_small_world_graph_np(n_local=n_local, n_reg=n_reg, k_sw=12)
    nbr, et = jnp.asarray(nbr_np), jnp.asarray(et_np)

    rng = np.random.default_rng(11)
    h_np = rng.normal(size=(2, 12, d_llm)).astype(np.float32)
    pm_np = np.zeros((2, 12), dtype=bool)
    pm_np[0, :6] = True
    pm_np[1, :8] = True

    h_pt = torch.from_numpy(h_np)
    pm_pt = torch.from_numpy(pm_np)
    h_jx = jnp.asarray(h_np)
    pm_jx = jnp.asarray(pm_np)

    # Zero-init identity check
    with torch.no_grad():
        h_z, _ = apply_inline_canvas(jax_cp, h_jx, pm_jx, nbr, et, k_iters=4, grad_iters=4, heads=heads)
        assert float(np.abs(np.asarray(h_z) - h_np).max()) == 0.0

    # Perturb w_out and check exact mathematical parity + strict causality
    with torch.no_grad():
        pt_c.w_out.weight.normal_(std=0.25)
        e_pt = pt_c.read_prompt(h_pt, pm_pt)
        s0_pt, _ = pt_c.think(e_pt, k_iters=0)
        s4_pt, _ = pt_c.think(e_pt, k_iters=4)
        d_pt = pt_c.write_back(h_pt, s4_pt)

    jax_cp = unflatten_from_flat(template, {k: v.detach().numpy() for k, v in pt_c.state_dict().items()})
    e_jx = canvas_read_prompt_f32(jax_cp, h_jx, pm_jx, heads)
    s0_jx = canvas_think_f32(jax_cp, e_jx, nbr, et, k_iters=0, grad_iters=4, heads=heads)
    s4_jx = canvas_think_f32(jax_cp, e_jx, nbr, et, k_iters=4, grad_iters=4, heads=heads)
    d_jx = canvas_write_back_f32(jax_cp, h_jx, s4_jx, heads)

    assert np.abs(e_pt.numpy() - np.asarray(e_jx)).max() < 1e-5
    assert np.abs(s0_pt.numpy() - np.asarray(s0_jx)).max() < 1e-5
    assert np.abs(s4_pt.numpy() - np.asarray(s4_jx)).max() < 1e-4
    assert np.abs(d_pt.numpy() - np.asarray(d_jx)).max() < 1e-4

    # Strict causality: mutating answer tokens does not affect latent s or prompt outputs
    h_mut = h_np.copy()
    h_mut[0, 6:] += 3.0
    h_mut[1, 8:] -= 2.5
    h_out_a, s_a = apply_inline_canvas(jax_cp, h_jx, pm_jx, nbr, et, 4, 4, heads)
    h_out_b, s_b = apply_inline_canvas(jax_cp, jnp.asarray(h_mut), pm_jx, nbr, et, 4, 4, heads)
    assert np.abs(np.asarray(s_a) - np.asarray(s_b)).max() < 1e-6
    assert np.abs(np.asarray(h_out_a)[0, :6] - np.asarray(h_out_b)[0, :6]).max() == 0.0


def _make_tiny_qwen3_dir(root_dir: str):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )
    torch.manual_seed(3)
    m = Qwen3ForCausalLM(cfg).float()
    m.save_pretrained(root_dir)
    return root_dir


def test_lora_export_roundtrip_parity(tmp_path):
    model_dir = _make_tiny_qwen3_dir(str(tmp_path / "tiny_qwen3"))
    qw, cfg = load_qwen3_jax(model_dir, compute_dtype=F32)

    hook_layer, d_canvas, heads, lora_r = 0, 16, 4, 4
    cp = init_canvas_params(jax.random.key(1), d_llm=32, d_canvas=d_canvas, heads=heads)
    cp["w_out"]["weight"] = jax.random.normal(jax.random.key(2), cp["w_out"]["weight"].shape, F32) * 0.2
    lp = init_lora_params(jax.random.key(3), cfg, hook_layer=hook_layer, r=lora_r)
    for proj in lp["1"]:
        lp["1"][proj]["lora_B"] = jax.random.normal(jax.random.key(4), lp["1"][proj]["lora_B"].shape, F32) * 0.2

    ckpt = str(tmp_path / "ckpt_rt")
    meta = {
        "model": model_dir, "hook_layer": hook_layer, "d_canvas": d_canvas, "heads": heads,
        "use_lora": True, "lora_r": lora_r, "steps": 1,
    }
    save_checkpoint(ckpt, {"canvas": cp, "lora": lp}, meta)
    assert os.path.exists(ckpt + ".pt")
    assert os.path.exists(os.path.join(ckpt + "_lora", "adapter_model.safetensors"))

    pt_wrap = build_agent_model(
        model_dir, hook_layer=hook_layer, d_canvas=d_canvas, heads=heads,
        use_lora=True, lora_r=lora_r, dtype=torch.float32, lora_path=ckpt + "_lora",
    ).eval()
    pt_wrap.canvas.load_state_dict(torch.load(ckpt + ".pt", map_location="cpu", weights_only=True))

    ids_np = np.array([[5, 11, 17, 23, 29, 31, 37, 41], [7, 13, 19, 0, 0, 0, 0, 0]], dtype=np.int32)
    attn_np = np.array([[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0, 0, 0]], dtype=bool)
    pm_np = np.array([[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0]], dtype=bool)

    with torch.no_grad(), pt_wrap.use_canvas(prompt_mask=torch.from_numpy(pm_np), k_iters=4, reuse_cache=False):
        pt_logits = pt_wrap(
            input_ids=torch.from_numpy(ids_np).long(),
            attention_mask=torch.from_numpy(attn_np.astype(np.int64)),
        ).logits.numpy()

    nbr_np, et_np = build_small_world_graph_np()
    cos, sin = precompute_rope(ids_np.shape[1], cfg["head_dim"], cfg["rope_theta"])
    h_mid = qwen3_lower(qw, jnp.asarray(ids_np), jnp.asarray(attn_np), cos, sin, cfg, hook_layer, F32)
    h_c, _ = apply_inline_canvas(cp, h_mid, jnp.asarray(pm_np), jnp.asarray(nbr_np), jnp.asarray(et_np), 4, 4, heads)
    jx_logits = np.asarray(
        qwen3_upper_logits(qw, h_c, jnp.asarray(attn_np), cos, sin, cfg, hook_layer, lp, 2.0, F32, remat_layers=False)
    )

    valid = attn_np
    diff = np.abs(pt_logits[valid] - jx_logits[valid]).max()
    assert diff < 5e-3, f"end-to-end LoRA+Canvas roundtrip diff={diff}"


def test_8device_sharded_smoke_train_and_eval(tmp_path):
    model_dir = _make_tiny_qwen3_dir(str(tmp_path / "tiny_qwen3"))
    data_dir = str(tmp_path / "data")
    os.makedirs(data_dir, exist_ok=True)

    # Write static pre-tokenized [N, T=16] arrays matching cmd_prepare output
    rng = np.random.default_rng(0)
    for split, N in (("train", 16), ("val", 12)):
        ids = rng.integers(1, 60, size=(N, 16), dtype=np.int32)
        attn = np.ones((N, 16), dtype=bool)
        pm = np.zeros((N, 16), dtype=bool)
        pm[:, :8] = True
        lbl = np.full((N, 16), -100, dtype=np.int32)
        lbl[:, 8:] = ids[:, 8:]
        np.savez(
            os.path.join(data_dir, f"{split}.npz"),
            input_ids=ids, attn_mask=attn, prompt_mask=pm, labels=lbl, source_id=np.zeros((N,), dtype=np.int32),
        )

    out_prefix = str(tmp_path / "ckpt_8dev" / "run")
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    env["PYTHONPATH"] = os.path.dirname(os.path.abspath(__file__))

    py = sys.executable
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jax_inline_qwen.py")

    subprocess.run(
        [
            py, script, "train", "--model", model_dir, "--data-dir", data_dir,
            "--hook-layer", "0", "--d-canvas", "16", "--heads", "4", "--lora-r", "4",
            "--steps", "2", "--bs", "8", "--k-scan", "2", "--k-min", "2", "--k-max", "3",
            "--grad-iters", "2", "--k2-extra", "1", "--fp32", "--out", out_prefix,
        ],
        check=True, env=env,
    )
    subprocess.run(
        [py, script, "eval", "--ckpt", out_prefix, "--data-dir", data_dir, "--ks", "0,2", "--bs", "8", "--fp32"],
        check=True, env=env,
    )

    assert os.path.exists(out_prefix + "_canvas.npz")
    assert os.path.exists(out_prefix + ".pt")
    assert os.path.exists(out_prefix + "_tpu_eval.json")
    ev = json.load(open(out_prefix + "_tpu_eval.json"))
    assert np.isfinite(ev["k0"]["ce"]) and np.isfinite(ev["k2"]["ce"])
    npz = np.load(out_prefix + "_canvas.npz")
    assert np.abs(npz["w_out.weight"]).sum() >= 0.0
    # After 2 steps with zero-init w_out, step 1 updates w_out away from 0, step 2 propagates into core/lora
    assert np.abs(npz["w_out.weight"]).sum() > 0.0, "w_out remained zero after 2 training steps"
