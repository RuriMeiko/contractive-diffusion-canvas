"""Unit tests for InlineCanvas v2 (Active-Retrieval, Streaming Tick, Call-Chain, JEPA)."""
import random

import torch

from inline_canvas_v2 import (
    QwenWithInlineCanvasV2,
    call_chain_loss,
    gen_call_chain_sample,
    jepa_step_loss,
)
from test_inline_canvas import TinyCausalLM


def test_v2_zero_init_exact_identity():
    torch.manual_seed(0)
    base = TinyCausalLM(vocab=64, d=32, n_layers=2)
    ids = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        base_logits = base(ids).logits.clone()

    wrap = QwenWithInlineCanvasV2(base, hook_layer=0, d_canvas=32, heads=4, n_local=12, n_reg=2)
    pm = torch.zeros_like(ids, dtype=torch.bool)
    pm[:, :7] = True
    with torch.no_grad(), wrap.use_canvas(prompt_mask=pm, k_iters=6):
        wrap_logits = wrap(ids).logits
    assert (base_logits - wrap_logits).abs().max().item() == 0.0


def test_v2_strict_causality_zero_future_leakage():
    torch.manual_seed(1)
    base = TinyCausalLM(vocab=64, d=32, n_layers=2)
    wrap = QwenWithInlineCanvasV2(base, hook_layer=0, d_canvas=32, heads=4, n_local=12, n_reg=2)
    with torch.no_grad():
        wrap.canvas.w_out.weight.normal_(std=0.2)

    prompt_len = 6
    ids_a = torch.randint(0, 64, (2, 12))
    ids_b = ids_a.clone()
    ids_b[:, prompt_len:] = (ids_b[:, prompt_len:] + 13) % 64

    pm = torch.zeros_like(ids_a, dtype=torch.bool)
    pm[:, :prompt_len] = True

    with torch.no_grad():
        with wrap.use_canvas(prompt_mask=pm, k_iters=6, return_trajectory=True):
            log_a = wrap(ids_a).logits
            s_a = wrap._last_s.clone()
            traj_a = wrap._last_traj.clone()
        with wrap.use_canvas(prompt_mask=pm, k_iters=6, return_trajectory=True):
            log_b = wrap(ids_b).logits
            s_b = wrap._last_s.clone()
            traj_b = wrap._last_traj.clone()

    assert (s_a - s_b).abs().max().item() == 0.0
    assert (traj_a - traj_b).abs().max().item() == 0.0
    assert (log_a[:, :prompt_len] - log_b[:, :prompt_len]).abs().max().item() == 0.0


def test_v2_active_retrieval_attention_evolves():
    torch.manual_seed(2)
    base = TinyCausalLM(vocab=64, d=32, n_layers=2)
    wrap = QwenWithInlineCanvasV2(base, hook_layer=0, d_canvas=32, heads=4, n_local=12, n_reg=2)
    h_mid = torch.randn(2, 10, 32)
    pm = torch.zeros(2, 10, dtype=torch.bool)
    pm[:, :8] = True
    with torch.no_grad():
        _s, traj, _it, attns = wrap.canvas.think_active(h_mid, pm, k_iters=4, return_trajectory=True, return_attns=True)
    assert traj.shape == (2, 4, 14, 32)
    assert len(attns) == 4
    # Because s evolves through ContractiveCore, query read attention on step 4 differs from step 1
    assert (attns[-1] - attns[0]).abs().max().item() > 1e-4


def test_v2_kv_cache_parity_and_streaming_tick():
    torch.manual_seed(3)
    base = TinyCausalLM(vocab=64, d=32, n_layers=2)
    wrap = QwenWithInlineCanvasV2(base, hook_layer=0, d_canvas=32, heads=4, n_local=12, n_reg=2)
    with torch.no_grad():
        wrap.canvas.w_out.weight.normal_(std=0.2)

    prompt_len = 6
    seq = torch.randint(0, 64, (1, 10))
    pm_full = torch.zeros_like(seq, dtype=torch.bool)
    pm_full[:, :prompt_len] = True

    with torch.no_grad():
        with wrap.use_canvas(prompt_mask=pm_full, k_iters=4, reuse_cache=False):
            full_logits = wrap(seq).logits

        pm_prefill = torch.ones((1, prompt_len), dtype=torch.bool)
        with wrap.use_canvas(prompt_mask=pm_prefill, k_iters=4, reuse_cache=True):
            out = wrap.backbone(seq[:, :prompt_len], use_cache=True)
            step_logits = [out.logits]
            pkv = out.past_key_values
            for pos in range(prompt_len, seq.shape[1]):
                out = wrap.backbone(seq[:, pos : pos + 1], past_key_values=pkv, use_cache=True)
                step_logits.append(out.logits)
                pkv = out.past_key_values
            cat_logits = torch.cat(step_logits, dim=1)

        assert (full_logits - cat_logits).abs().max().item() < 1e-4

        # Streaming working-memory tick updates latent state from a newly observed chunk
        s0 = torch.randn(2, 14, 32)
        h_chunk = torch.randn(2, 5, 32)
        c_mask = torch.ones(2, 5, dtype=torch.bool)
        s1 = wrap.canvas.tick_update(s0, h_chunk, c_mask, k_tick=2)
        assert s1.shape == s0.shape
        assert (s1 - s0).abs().max().item() > 1e-3


def test_call_chain_generator_uncheatable_and_exact():
    rng = random.Random(123)
    for depth in (3, 6, 12, 16):
        s = gen_call_chain_sample(rng, depth=depth, n_distractors=3)
        assert s["prompt"].count("def ") == depth + 3
        assert len(s["milestones"]) == depth
        assert all(0 <= m < 100 for m in s["milestones"])
        assert s["milestones"][-1] == s["ans"]
        assert s["target"] == f" {s['ans']}"


def test_call_chain_and_jepa_grad_flow():
    torch.manual_seed(4)
    base = TinyCausalLM(vocab=100, d=32, n_layers=2)
    wrap = QwenWithInlineCanvasV2(base, hook_layer=0, d_canvas=32, heads=4, n_local=12, n_reg=2)

    ids = torch.randint(0, 100, (4, 12))
    attn = torch.ones_like(ids)
    pm = torch.zeros_like(ids, dtype=torch.bool)
    pm[:, :8] = True
    labels = ids.clone()
    labels[:, :8] = -100
    milestones = torch.randint(0, 100, (4, 4))

    opt = torch.optim.AdamW([p for p in wrap.parameters() if p.requires_grad], lr=1e-2)
    # 2 steps of call_chain_loss
    for step in range(2):
        opt.zero_grad()
        loss, metrics = call_chain_loss(wrap, ids, attn, pm, labels, milestones, depth=4)
        assert torch.isfinite(loss)
        loss.backward()
        if step == 1:
            for pname in ("read_q.weight", "core.gate_proj.weight", "w_out.weight", "step_head.weight"):
                p = dict(wrap.canvas.named_parameters())[pname]
                assert p.grad is not None and p.grad.abs().sum() > 0, f"missing grad on {pname}"
        opt.step()
        assert metrics["step"] > 0

    # 1 step of jepa_step_loss
    z_chunks = torch.nn.functional.normalize(torch.randn(4, 6, 32), dim=-1)
    opt.zero_grad()
    jloss, jmet = jepa_step_loss(wrap, ids, attn, pm, labels, z_chunks)
    assert torch.isfinite(jloss) and jmet["jepa"] > 0
    jloss.backward()
    for p in wrap.canvas.jepa_pred.parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0
