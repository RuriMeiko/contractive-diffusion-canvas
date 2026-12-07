"""Unit tests for QwenTextCanvas (Shift-1 diffusion mask, zero leakage, left-pad invariance,
contractive norms, step-1 gradients, toy overfit, and Clamp & Inpaint)."""
from __future__ import annotations

import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from text_canvas import (
    QwenTextCanvas,
    parse_inpaint_template,
    text_cpet_step,
)


def _tiny_text_canvas(use_lora: bool = True, **kwargs) -> QwenTextCanvas:
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    base = Qwen3ForCausalLM(cfg)
    return QwenTextCanvas(
        model_or_name=base,
        d_canvas=32,
        heads=4,
        n_core=2,
        use_lora=use_lora,
        lora_r=4,
        dtype=torch.float32,
        **kwargs,
    )


def test_zero_target_leakage_and_mask_invariance():
    torch.manual_seed(0)
    m = _tiny_text_canvas(use_lora=False).eval()
    B, P, M = 2, 6, 8
    p_ids = torch.randint(0, 200, (B, P))
    p_val = torch.ones((B, P), dtype=torch.bool)
    tgt1 = torch.randint(0, 200, (B, M))
    tgt2 = tgt1.clone()
    is_masked = torch.zeros((B, M), dtype=torch.bool)
    is_masked[:, [1, 2, 4, 6]] = True
    tgt2[is_masked] = (tgt2[is_masked] + 37) % 200

    c1 = torch.where(is_masked, m.mask_token_id, tgt1)
    c2 = torch.where(is_masked, m.mask_token_id, tgt2)
    assert torch.equal(c1, c2)

    H1, E1 = m.encode_backbone(p_ids, p_val, c1)
    H2, E2 = m.encode_backbone(p_ids, p_val, c2)
    l1 = m.decode_logits(E1)
    l2 = m.decode_logits(E2)
    assert (l1 - l2).abs().max().item() == 0.0
    # Masked vocab limit prevents predicting mask_token_id
    assert (l1[..., m.mask_token_id] <= -1e3).all()


def test_left_pad_invariance_and_nan_free_backward():
    torch.manual_seed(1)
    m = _tiny_text_canvas(use_lora=True)
    m.eval()

    # Single sample unpadded (P=4) vs same sample left-padded with 3 PADs (P=7)
    p_raw = torch.tensor([[10, 20, 30, 40]])
    c_raw = torch.tensor([[m.mask_token_id, 55, m.mask_token_id, 66, m.eos_token_id, m.eos_token_id]])

    p_unpad_val = torch.ones_like(p_raw, dtype=torch.bool)
    _, E_unpad = m.encode_backbone(p_raw, p_unpad_val, c_raw)

    p_pad = torch.tensor([[m.pad_token_id, m.pad_token_id, m.pad_token_id, 10, 20, 30, 40]])
    p_pad_val = torch.tensor([[False, False, False, True, True, True, True]])
    _, E_pad = m.encode_backbone(p_pad, p_pad_val, c_raw)

    assert torch.isfinite(E_pad).all()
    assert (E_unpad - E_pad).abs().max().item() < 1e-4

    # Backward with left padding must produce finite gradients everywhere
    m.train()
    tgt = torch.tensor([[12, 55, 14, 66, m.eos_token_id, m.eos_token_id]])
    t_len = torch.tensor([4])
    loss, _ = text_cpet_step(m, p_pad, p_pad_val, tgt, t_len, fp_weight=0.05)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in m.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"


def test_step1_grads_and_k16_contractive_stability():
    torch.manual_seed(2)
    m = _tiny_text_canvas(use_lora=True)
    B, P, M = 2, 5, 10
    p_ids = torch.randint(0, 200, (B, P))
    p_val = torch.ones((B, P), dtype=torch.bool)
    tgt = torch.randint(0, 200, (B, M))
    t_lens = torch.tensor([7, 8])

    loss, metrics = text_cpet_step(m, p_ids, p_val, tgt, t_lens, fp_weight=0.0)
    assert torch.isfinite(loss) and metrics["l0"] > 0
    loss.backward()

    assert m.mask_emb.grad is not None and m.mask_emb.grad.abs().sum().item() > 0
    assert m.core.w_out.weight.grad is not None and m.core.w_out.weight.grad.abs().sum().item() > 0
    assert m.core.gate_proj.weight.grad is not None and m.core.gate_proj.weight.grad.abs().sum().item() > 0
    lora_grads = [p.grad.abs().sum().item() for n, p in m.backbone.named_parameters() if p.requires_grad and p.grad is not None]
    assert len(lora_grads) > 0 and sum(lora_grads) > 0

    # K=16 contractive stability
    m.eval()
    with torch.no_grad():
        c_in = torch.full((B, M), m.mask_token_id, dtype=torch.long)
        H_p, E_c = m.encode_backbone(p_ids, p_val, c_in)
        s16, h16, _ = m.core.run_steps(
            E_c, H_p, p_val, torch.ones((B, M), dtype=torch.bool), k_iters=16,
            embed_fn=m.embed_tokens, decode_fn=m.decode_logits,
        )
        assert torch.isfinite(s16).all() and torch.isfinite(h16).all()
        rms = s16.pow(2).mean(dim=-1).sqrt()
        assert (rms < 3.0).all() and (rms > 0.1).all()


def test_toy_overfit_and_clamp_inpaint_preservation():
    torch.manual_seed(3)
    m = _tiny_text_canvas(use_lora=True)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-3)
    p_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    p_val = torch.ones_like(p_ids, dtype=torch.bool)
    tgt = torch.tensor([
        [10, 11, 12, 13, 14, m.eos_token_id, m.eos_token_id, m.eos_token_id],
        [20, 21, 22, 23, 24, m.eos_token_id, m.eos_token_id, m.eos_token_id],
    ])
    t_lens = torch.tensor([5, 5])

    losses = []
    for _ in range(10):
        opt.zero_grad()
        loss, _ = text_cpet_step(m, p_ids, p_val, tgt, t_lens, fp_weight=0.0)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0]

    # Clamp & Inpaint must preserve clamped positions 100% across global_sc, block_sc, block_resc
    m.eval()
    init_c = torch.tensor([[10, m.mask_token_id, m.mask_token_id, m.mask_token_id, 14, m.eos_token_id, m.eos_token_id, m.eos_token_id]])
    cl_m = init_c != m.mask_token_id
    for dmode in ("global_sc", "block_sc", "block_resc"):
        out_c, frames = m.generate_from_canvas(
            p_ids[:1], p_val[:1], canvas_len=8, T=4, K=3, init_canvas=init_c, clamp_mask=cl_m,
            return_frames=True, decode_mode=dmode, block_size=4, steps_per_block=2,
        )
        assert len(frames) >= 2
        assert (out_c != m.mask_token_id).all(), f"{dmode} left MASK tokens"
        assert torch.equal(out_c[cl_m], init_c[cl_m]), f"{dmode} overwrote clamped anchors"

    # Template parser test with dummy char tokenizer
    class _DummyTok:
        def encode(self, s, add_special_tokens=False):
            return [ord(c) % 100 for c in s]

    ic, cm = parse_inpaint_template("ab<MASK:3>cd", _DummyTok(), canvas_len=10, mask_id=255, eos_id=254)
    assert ic.shape == (1, 10) and cm.shape == (1, 10)
    assert (ic[0, 2:5] == 255).all() and (~cm[0, 2:5]).all()
    assert cm[0, 0] and cm[0, 1] and cm[0, 5] and cm[0, 6]
