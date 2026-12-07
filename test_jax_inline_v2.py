"""Parity & 8-device sharded smoke tests for `jax_inline_v2.py`."""
import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import torch

from inline_canvas_v2 import InlineCanvasV2
from jax_inline_qwen import (
    F32,
    build_small_world_graph_np,
    canvas_write_back_f32,
    unflatten_from_flat,
)
from jax_inline_v2 import (
    apply_inline_canvas_v2,
    init_canvas_v2_params,
    v2_jepa_pred,
    v2_think_active,
    v2_think_more,
)
from test_jax_inline_qwen import _make_tiny_qwen3_dir


def test_jax_v2_matches_pytorch_v2():
    torch.manual_seed(17)
    d_llm, d_canvas, heads, n_local, n_reg, n_core = 64, 32, 4, 12, 2, 2
    pt_c = InlineCanvasV2(
        d_llm=d_llm, d_canvas=d_canvas, heads=heads, n_local=n_local, n_reg=n_reg, n_core=n_core
    ).eval()
    with torch.no_grad():
        pt_c.w_out.weight.normal_(std=0.2)

    flat_pt = {k: v.detach().numpy() for k, v in pt_c.state_dict().items()}
    template = init_canvas_v2_params(
        jax.random.key(0), d_llm=d_llm, d_canvas=d_canvas, heads=heads,
        n_local=n_local, n_reg=n_reg, n_core=n_core,
    )
    jax_cp = unflatten_from_flat(template, flat_pt)
    nbr_np, et_np = build_small_world_graph_np(n_local=n_local, n_reg=n_reg, k_sw=12)
    nbr, et = jnp.asarray(nbr_np), jnp.asarray(et_np)

    rng = np.random.default_rng(5)
    h_np = rng.normal(size=(2, 12, d_llm)).astype(np.float32)
    pm_np = np.zeros((2, 12), dtype=bool)
    pm_np[0, :6] = True
    pm_np[1, :8] = True

    with torch.no_grad():
        s_pt, traj_pt, _it, attns_pt = pt_c.think_active(
            torch.from_numpy(h_np), torch.from_numpy(pm_np), k_iters=4, return_trajectory=True, return_attns=True
        )
        s_tail_pt = pt_c.think_more(s_pt, torch.from_numpy(h_np), torch.from_numpy(pm_np), n_extra=2)
        d_pt = pt_c.write_back(torch.from_numpy(h_np), s_pt)
        jp_pt = pt_c.jepa_pred(traj_pt.mean(dim=2))

    s_jx, traj_jx, kv_jx, attns_jx = v2_think_active(
        jax_cp, jnp.asarray(h_np), jnp.asarray(pm_np), nbr, et, k_iters=4, heads=heads, return_attns=True
    )
    K_p, V_p, has_p = kv_jx
    s_tail_jx = v2_think_more(jax_cp, s_jx, K_p, V_p, has_p, jnp.asarray(pm_np), nbr, et, n_extra=2, heads=heads)
    d_jx = canvas_write_back_f32(jax_cp, jnp.asarray(h_np), s_jx, heads)
    jp_jx = v2_jepa_pred(jax_cp, jnp.mean(traj_jx, axis=2))

    assert np.abs(s_pt.numpy() - np.asarray(s_jx)).max() < 1e-4
    assert np.abs(traj_pt.numpy() - np.asarray(traj_jx)).max() < 1e-4
    assert np.abs(s_tail_pt.numpy() - np.asarray(s_tail_jx)).max() < 1e-4
    assert np.abs(d_pt.numpy() - np.asarray(d_jx)).max() < 1e-4
    assert np.abs(jp_pt.numpy() - np.asarray(jp_jx)).max() < 1e-4
    assert np.abs(np.asarray(attns_jx)[:, -1] - np.asarray(attns_jx)[:, 0]).max() > 1e-4

    # Strict causality: mutating suffix tokens leaves s & prompt positions untouched
    h_mut = h_np.copy()
    h_mut[0, 6:] += 5.0
    h_mut[1, 8:] -= 3.0
    h_a, s_a, _, _ = apply_inline_canvas_v2(jax_cp, jnp.asarray(h_np), jnp.asarray(pm_np), nbr, et, 4, heads)
    h_b, s_b, _, _ = apply_inline_canvas_v2(jax_cp, jnp.asarray(h_mut), jnp.asarray(pm_np), nbr, et, 4, heads)
    assert np.abs(np.asarray(s_a) - np.asarray(s_b)).max() < 1e-6
    assert np.abs(np.asarray(h_a)[0, :6] - np.asarray(h_b)[0, :6]).max() == 0.0


def test_jax_v2_8device_smoke_train_and_eval(tmp_path):
    model_dir = _make_tiny_qwen3_dir(str(tmp_path / "tiny_qwen3"))
    data_dir = str(tmp_path / "data_jepa")
    os.makedirs(data_dir, exist_ok=True)

    rng = np.random.default_rng(1)
    for split, N in (("train", 16), ("val", 16)):
        ids = rng.integers(1, 60, size=(N, 16), dtype=np.int32)
        attn = np.ones((N, 16), dtype=bool)
        pm = np.zeros((N, 16), dtype=bool)
        pm[:, :8] = True
        lbl = np.full((N, 16), -100, dtype=np.int32)
        lbl[:, 8:] = ids[:, 8:]
        z = rng.normal(size=(N, 4, 32)).astype(np.float16)
        z = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-6)
        np.savez(
            os.path.join(data_dir, f"{split}.npz"),
            input_ids=ids, attn_mask=attn, prompt_mask=pm, labels=lbl, z_chunks=z.astype(np.float16),
        )

    out_prefix = str(tmp_path / "ckpt_v2" / "run")
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    env["PYTHONPATH"] = os.path.dirname(os.path.abspath(__file__))

    py = sys.executable
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jax_inline_v2.py")

    subprocess.run(
        [
            py, script, "train", "--model", model_dir, "--data-dir", data_dir,
            "--hook-layer", "0", "--d-canvas", "16", "--heads", "4", "--use-lora", "--lora-r", "4",
            "--steps", "2", "--bs", "8", "--k-scan", "2", "--fp32", "--out", out_prefix,
        ],
        check=True, env=env,
    )
    subprocess.run(
        [py, script, "eval", "--ckpt", out_prefix, "--data-dir", data_dir, "--ks", "0,2,4", "--bs", "8", "--fp32"],
        check=True, env=env,
    )

    assert os.path.exists(out_prefix + ".pt")
    assert os.path.exists(out_prefix + "_v2_eval.json")
    ev = json.load(open(out_prefix + "_v2_eval.json"))
    assert np.isfinite(ev["k0"]["ce"]) and np.isfinite(ev["k4"]["ce"])
    assert ev["k4"]["jepa_acc"] is not None
    npz = np.load(out_prefix + "_canvas.npz")
    assert float(np.abs(npz["w_out.weight"]).sum()) > 0.0
