"""Unit tests for MidLayerQwenTextCanvas (mid_text_canvas.py) and AR Baseline (ar_baseline_qwen.py).

Verifies on tiny CPU Qwen3 configs:
  1. Exact K=0 pass identity (pure lower->upper pass without canvas loop)
  2. Zero target leakage & masked vocab limit
  3. Left-pad invariance & NaN-free end-to-end gradients
  4. 2-Phase Anti-Shortcut Curriculum (Phase 1 freezes upper LoRA; Phase 2 unfreezes all)
  5. Scale-matched Layer-14 injection & K=16 contractive hypersphere stability
  6. Clean-Canvas Latent JEPA + toy overfit + Clamp & Inpaint preservation + NFE counter
  7. AR causal LoRA baseline: label masking (-100 on prompt/pad), toy overfit, KV-cached greedy batch decoding
"""
from __future__ import annotations

import re

import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from ar_baseline_qwen import (
    ar_sft_loss_step,
    build_ar_lora_model,
    collate_ar_sft_batch,
    greedy_generate_batch,
)
from mid_text_canvas import (
    MidLayerQwenTextCanvas,
    _NFECounter,
    build_elastic_span_batch,
    build_unique_json_inpaint_prompts,
    decode_canvas_tokens_elastic,
    evaluate_canvas_config,
    mid_cpet_jepa_step,
)


def _tiny_qwen3() -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return Qwen3ForCausalLM(cfg)


def _tiny_mid_canvas(use_lora: bool = True, split_layer: int = 2, **kwargs) -> MidLayerQwenTextCanvas:
    return MidLayerQwenTextCanvas(
        model_or_name=_tiny_qwen3(),
        split_layer=split_layer,
        d_canvas=32,
        heads=4,
        n_core=2,
        use_lora=use_lora,
        lora_r=4,
        dtype=torch.float32,
        **kwargs,
    )


def test_k0_exact_identity_and_zero_target_leakage():
    torch.manual_seed(0)
    m = _tiny_mid_canvas(use_lora=False, split_layer=2).eval()
    B, P, M = 2, 6, 8
    p_ids = torch.randint(0, 200, (B, P))
    p_val = torch.ones((B, P), dtype=torch.bool)
    tgt1 = torch.randint(0, 200, (B, M))
    tgt2 = tgt1.clone()
    is_masked = torch.zeros((B, M), dtype=torch.bool)
    is_masked[:, [1, 2, 4, 6]] = True
    tgt2[is_masked] = (tgt2[is_masked] + 41) % 200

    c1 = torch.where(is_masked, m.mask_token_id, tgt1)
    c2 = torch.where(is_masked, m.mask_token_id, tgt2)
    assert torch.equal(c1, c2)

    # K=0 must equal running encode_lower -> encode_upper with raw H_low_c
    logits_k0_1, s0 = m.forward_canvas(p_ids, p_val, c1, is_masked, K=0)
    logits_k0_2, _ = m.forward_canvas(p_ids, p_val, c2, is_masked, K=0)
    assert s0 is None
    assert (logits_k0_1 - logits_k0_2).abs().max().item() == 0.0
    assert (logits_k0_1[..., m.mask_token_id] <= -1e3).all()

    h_mid, _, H_low_c, mask4d, pos_ids, pos_emb = m.encode_lower(p_ids, p_val, c1)
    U_direct = m.encode_upper(h_mid, H_low_c, P, M, mask4d, pos_ids, pos_emb)
    logits_direct = m.decode_logits(U_direct)
    assert (logits_k0_1 - logits_direct).abs().max().item() < 1e-6

    # K=3 must differ from K=0 (core is active & non-degenerate) and remain leak-free
    logits_k3_1, s3 = m.forward_canvas(p_ids, p_val, c1, is_masked, K=3)
    logits_k3_2, _ = m.forward_canvas(p_ids, p_val, c2, is_masked, K=3)
    assert s3 is not None
    assert (logits_k3_1 - logits_k3_2).abs().max().item() == 0.0
    assert (logits_k3_1 - logits_k0_1).abs().max().item() > 1e-4


def test_left_pad_invariance_and_nan_free_backward():
    torch.manual_seed(1)
    m = _tiny_mid_canvas(use_lora=True, split_layer=2).eval()

    p_raw = torch.tensor([[10, 20, 30, 40]])
    c_raw = torch.tensor([[m.mask_token_id, 55, m.mask_token_id, 66, m.eos_token_id, m.eos_token_id]])
    is_m = c_raw == m.mask_token_id

    p_unpad_val = torch.ones_like(p_raw, dtype=torch.bool)
    l_unpad, _ = m.forward_canvas(p_raw, p_unpad_val, c_raw, is_m, K=3)

    p_pad = torch.tensor([[m.pad_token_id, m.pad_token_id, m.pad_token_id, 10, 20, 30, 40]])
    p_pad_val = torch.tensor([[False, False, False, True, True, True, True]])
    l_pad, _ = m.forward_canvas(p_pad, p_pad_val, c_raw, is_m, K=3)

    assert torch.isfinite(l_pad).all()
    assert (l_unpad - l_pad).abs().max().item() < 1e-4

    # Backward with left padding must produce finite gradients everywhere
    m.train()
    m.set_upper_lora_trainable(True)
    tgt = torch.tensor([[12, 55, 14, 66, m.eos_token_id, m.eos_token_id]])
    t_len = torch.tensor([4])
    loss, _ = mid_cpet_jepa_step(m, p_pad, p_pad_val, tgt, t_len, phase=2, jepa_weight=0.15, draft_weight=0.10)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in m.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"


def test_two_phase_anti_shortcut_curriculum_and_grads():
    torch.manual_seed(2)
    m = _tiny_mid_canvas(use_lora=True, split_layer=2).train()
    B, P, M = 2, 5, 10
    p_ids = torch.randint(0, 200, (B, P))
    p_val = torch.ones((B, P), dtype=torch.bool)
    tgt = torch.randint(0, 200, (B, M))
    t_lens = torch.tensor([7, 8])
    pat = re.compile(r"\.layers\.(\d+)\.")

    # Phase 1: upper LoRA frozen, lower LoRA + core + JEPA + draft head receive grads
    n_low, n_up = m.set_upper_lora_trainable(False)
    assert n_low > 0 and n_up == 0
    m.zero_grad()
    loss1, met1 = mid_cpet_jepa_step(m, p_ids, p_val, tgt, t_lens, phase=1, jepa_weight=0.15, draft_weight=0.10)
    assert torch.isfinite(loss1) and met1["k_used"] > 0
    loss1.backward()

    low_grads, up_grads = [], []
    for name, p in m.backbone.named_parameters():
        if "lora_" not in name:
            continue
        match = pat.search(name)
        idx = int(match.group(1))
        if idx >= m.split_layer:
            assert not p.requires_grad and p.grad is None
            up_grads.append(p)
        else:
            assert p.requires_grad
            if p.grad is not None:
                low_grads.append(p.grad.abs().sum().item())
    assert len(up_grads) > 0 and sum(low_grads) > 0
    assert m.mask_emb.grad is not None and m.mask_emb.grad.abs().sum().item() > 0
    assert m.core.w_out.weight.grad is not None and m.core.w_out.weight.grad.abs().sum().item() > 0
    assert m.core.gate_proj.weight.grad is not None and m.core.gate_proj.weight.grad.abs().sum().item() > 0
    assert m.core.draft_to_emb.weight.grad is not None and m.core.draft_to_emb.weight.grad.abs().sum().item() > 0
    assert m.core.jepa_proj[1].weight.grad is not None and m.core.jepa_proj[1].weight.grad.abs().sum().item() > 0

    # Phase 2: unfreeze upper LoRA -> both lower & upper LoRA receive gradients
    n_low2, n_up2 = m.set_upper_lora_trainable(True)
    assert n_low2 > 0 and n_up2 > 0
    m.zero_grad()
    loss2, _ = mid_cpet_jepa_step(m, p_ids, p_val, tgt, t_lens, phase=2, jepa_weight=0.15, draft_weight=0.10)
    loss2.backward()
    up_grad_sum = sum(
        p.grad.abs().sum().item()
        for name, p in m.backbone.named_parameters()
        if "lora_" in name and int(pat.search(name).group(1)) >= m.split_layer and p.grad is not None
    )
    assert up_grad_sum > 0


def test_k16_stability_and_scale_matched_injection():
    torch.manual_seed(3)
    m = _tiny_mid_canvas(use_lora=False, split_layer=2).eval()
    B, P, M = 2, 5, 10
    p_ids = torch.randint(0, 200, (B, P))
    p_val = torch.ones((B, P), dtype=torch.bool)
    c_in = torch.full((B, M), m.mask_token_id, dtype=torch.long)
    is_m = torch.ones((B, M), dtype=torch.bool)

    with torch.no_grad():
        _, H_low_p, H_low_c, _, _, _ = m.encode_lower(p_ids, p_val, c_in)
        s16, h16, traj = m.core.run_steps(
            H_low_c, H_low_p, p_val, is_m, k_iters=16,
            embed_fn=m.embed_tokens, decode_fn=m.decode_logits, return_all_s=True,
        )
        assert len(traj) == 16
        assert torch.isfinite(s16).all() and torch.isfinite(h16).all()
        rms = s16.pow(2).mean(dim=-1).sqrt()
        assert (rms < 3.0).all() and (rms > 0.1).all()

        # Verify scale-matched write_back: scaling H_low_c by 5x scales injection proportionally (no attenuation!)
        H_unit = H_low_c / H_low_c.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-3)
        H_big = H_unit * 5.0
        d1 = (m.core.write_back(H_unit, s16) - H_unit).pow(2).mean().sqrt().item()
        d5 = (m.core.write_back(H_big, s16) - H_big).pow(2).mean().sqrt().item()
        ratio = d5 / max(d1, 1e-6)
        assert 4.5 < ratio < 5.5, f"Expected ~5.0x scale-matched delta, got {ratio:.2f}"


def test_mid_toy_overfit_clamp_inpaint_and_nfe():
    torch.manual_seed(4)
    m = _tiny_mid_canvas(use_lora=True, split_layer=2)
    m.set_upper_lora_trainable(True)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-3)
    p_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    p_val = torch.ones_like(p_ids, dtype=torch.bool)
    tgt = torch.tensor([
        [10, 11, 12, 13, 14, m.eos_token_id, m.eos_token_id, m.eos_token_id],
        [20, 21, 22, 23, 24, m.eos_token_id, m.eos_token_id, m.eos_token_id],
    ])
    t_lens = torch.tensor([5, 5])

    losses = []
    for step in range(12):
        phase = 1 if step < 4 else 2
        m.set_upper_lora_trainable(phase == 2)
        opt.zero_grad()
        loss, _ = mid_cpet_jepa_step(m, p_ids, p_val, tgt, t_lens, phase=phase, jepa_weight=0.15, draft_weight=0.10)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0]

    # Clamp & Inpaint preservation across all decode modes + NFE tracking
    m.eval()
    init_c = torch.tensor([[10, m.mask_token_id, m.mask_token_id, m.mask_token_id, 14, m.eos_token_id, m.eos_token_id, m.eos_token_id]])
    cl_m = init_c != m.mask_token_id
    for dmode in ("global_sc", "block_sc", "block_resc"):
        with _NFECounter(m) as nfe_c:
            out_c, frames = m.generate_from_canvas(
                p_ids[:1], p_val[:1], canvas_len=8, T=4, K=3, init_canvas=init_c, clamp_mask=cl_m,
                return_frames=True, decode_mode=dmode, block_size=4, steps_per_block=2,
            )
        assert nfe_c.count > 0
        assert len(frames) >= 2
        assert (out_c != m.mask_token_id).all(), f"{dmode} left MASK tokens"
        assert torch.equal(out_c[cl_m], init_c[cl_m]), f"{dmode} overwrote clamped anchors"


def test_ar_baseline_masking_overfit_and_greedy_decode():
    torch.manual_seed(5)
    model, pad_id, eos_id, _ = build_ar_lora_model(_tiny_qwen3(), lora_r=4, dtype=torch.float32)

    class _DummyTok:
        def encode(self, s, add_special_tokens=False):
            return [1 + (ord(c) % 100) for c in s]

    tok = _DummyTok()
    rows = [
        {"prompt": "abcd", "target": "xy"},
        {"prompt": "ef", "target": "z123"},
    ]
    inp, am, lab = collate_ar_sft_batch(rows, tok, pad_id, eos_id, max_prompt_len=32, max_target_len=16)
    # Prompt tokens & pad positions MUST be -100; target + EOS must equal input_ids
    assert (lab[0, :4] == -100).all()
    assert lab[0, 6].item() == eos_id
    assert (lab[1, :2] == -100).all()
    assert lab[1, 6].item() == eos_id
    assert (am == 1).all()  # both lengths are 7

    # Toy overfit
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    losses = []
    for _ in range(10):
        opt.zero_grad()
        loss = ar_sft_loss_step(model, inp, am, lab)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0]

    # KV-cached greedy batch decoding vs single-sample parity
    model.eval()
    p1 = [10, 20, 30, 40]
    p2 = [15, 25]
    gen_batch, nfe_b, dt_b = greedy_generate_batch(
        model, [p1, p2], pad_id, eos_id, max_new_tokens=6, dev=torch.device("cpu"), stop_on_eos=False
    )
    gen_single2, nfe_s, _ = greedy_generate_batch(
        model, [p2], pad_id, eos_id, max_new_tokens=6, dev=torch.device("cpu"), stop_on_eos=False
    )
    assert nfe_b == 6 and nfe_s == 6 and dt_b >= 0.0
    assert len(gen_batch[0]) == 6 and len(gen_batch[1]) == 6
    assert gen_batch[1] == gen_single2[0], "Left-padded batch KV decode diverged from single-sample decode"


def test_elastic_blank_decode_corruption_and_training():
    torch.manual_seed(6)

    class _CharTok:
        def encode(self, s, add_special_tokens=False):
            return [ord(c) for c in s]

        def decode(self, ids, skip_special_tokens=True):
            return "".join(chr(i) for i in ids if 32 <= i < 127)

    tok = _CharTok()
    mask_id, eos_id, pad_id = 255, 254, 253

    # 1. Zero-width <BLANK> stripping and EOS stop
    raw = [ord("{"), ord('"'), ord("a"), pad_id, pad_id, ord('"'), ord("}"), eos_id, ord("X")]
    assert decode_canvas_tokens_elastic(raw, tok, mask_id, eos_id, pad_id, keep_masks=False) == '{"a"}'
    vis = decode_canvas_tokens_elastic(raw, tok, mask_id, eos_id, pad_id, keep_masks=True)
    assert "[BLANK×2]" in vis and "∎" in vis

    # 2. Elastic span batch stretching & weight=1.0 on intra-span pad_id
    B, M = 8, 64
    json_str = '{"plan": "fix bug", "tool": "edit", "target": "a.py"}'
    j_ids = tok.encode(json_str)
    tgt = torch.full((B, M), eos_id, dtype=torch.long)
    tgt[:, : len(j_ids)] = torch.tensor(j_ids, dtype=torch.long)
    t_lens = torch.full((B,), len(j_ids), dtype=torch.long)
    batch_rows = [{"target": json_str, "domain": "json_plan"} for _ in range(B)]

    saw_blank = False
    for _ in range(6):
        nt, nl, im, sw = build_elastic_span_batch(
            tgt, t_lens, M, mask_id, eos_id, pad_id, max_delta=4, batch_rows=batch_rows, tok=tok
        )
        assert nt.shape == (B, M) and im.shape == (B, M) and sw.shape == (B, M)
        blank_pos = (nt == pad_id) & im
        if blank_pos.any():
            saw_blank = True
            assert (sw[blank_pos] == 1.0).all(), "Intra-span <BLANK> pad_id must have slot_w=1.0"
            # Stripping pad_id from stretched target recovers exact original string!
            for b in range(B):
                if blank_pos[b].any():
                    rec = decode_canvas_tokens_elastic(nt[b].tolist(), tok, mask_id, eos_id, pad_id)
                    assert rec == json_str
    assert saw_blank, "Elastic corruption never inserted intra-span <BLANK> pad_id"

    # 3. End-to-end elastic training step produces finite loss & grads
    m = _tiny_mid_canvas(use_lora=True, split_layer=2).train()
    m.set_upper_lora_trainable(True)
    p_ids = torch.randint(1, 100, (2, 5))
    p_val = torch.ones_like(p_ids, dtype=torch.bool)
    t_small = torch.full((2, 24), m.eos_token_id, dtype=torch.long)
    t_small[:, :12] = torch.randint(10, 100, (2, 12))
    loss, _ = mid_cpet_jepa_step(
        m, p_ids, p_val, t_small, torch.tensor([12, 12]),
        phase=2, jepa_weight=0.15, draft_weight=0.10, elastic_span=True, max_elastic_delta=4,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert m.core.w_out.weight.grad is not None and torch.isfinite(m.core.w_out.weight.grad).all()


def test_paired_hit_lists_and_exact_json_templates():
    torch.manual_seed(7)

    class _CharTok:
        def encode(self, s, add_special_tokens=False):
            return [1 + (ord(c) % 100) for c in s]

        def decode(self, ids, skip_special_tokens=True):
            return "#### 42"

    tok = _CharTok()
    json_cases = build_unique_json_inpaint_prompts(30, tok=tok)
    assert len(json_cases) == 30
    assert len({r["prompt"] for r in json_cases}) == 30
    assert all("exact_template" in r and r["exact_slots"] > 0 for r in json_cases)

    m = _tiny_mid_canvas(use_lora=False, split_layer=2).eval()
    gsm = [{"prompt": "q1", "answer_num": "42"}, {"prompt": "q2", "answer_num": "99"}]
    mbpp = [{"prompt": "p1", "code": "def f():\n    x=1\n    return x", "test_imports": [], "test_list": ["assert True"]}]
    res = evaluate_canvas_config(
        m, tok, gsm, mbpp, [], json_cases[:2],
        T=2, K=1, canvas_len=32, bs=2, dev=torch.device("cpu"),
        use_amp=False, amp_dtype=torch.float32, decode_mode="block_resc",
        block_size=8, steps_per_block=2, profile_bs1_n=1, eval_exact_json=True,
    )
    assert res["gsm8k_hits"] == [1, 0] and res["gsm8k_ok"] == 1
    assert len(res["mbpp_syn_hits"]) == 1 and len(res["mbpp_pass_hits"]) == 1
    assert len(res["json_valid_hits"]) == 2 and len(res["json_exact_valid_hits"]) == 2
    assert "json_exact_mean_slots" in res


def test_right_boundary_clamp_non_duplication():
    """Verify free slots immediately preceding a clamped delimiter never duplicate that delimiter."""
    torch.manual_seed(8)
    m = _tiny_mid_canvas(use_lora=False, split_layer=2).eval()
    delim_id = 77
    alt_id = 42

    # Monkey-patch forward_canvas so raw logits strongly favor duplicating delim_id (77),
    # with alt_id (42) as second choice; right-boundary guard must suppress 77 right before clamped 77!
    def _biased_forward(prompt_ids, prompt_valid, canvas_ids, is_masked, K=4, use_ckpt=False):
        B, M = canvas_ids.shape
        logits = torch.full((B, M, m.vocab_size), -5.0)
        logits[..., delim_id] = 10.0
        logits[..., alt_id] = 5.0
        logits[..., m.valid_vocab_limit :] = -1e4
        return logits, None

    m.forward_canvas = _biased_forward
    p_ids = torch.tensor([[1, 2, 3, 4]])
    p_val = torch.ones_like(p_ids, dtype=torch.bool)
    # Clamped prefix (10), 2 free MASK slots (pos 1, 2), clamped right delimiter (77 at pos 3), clamped EOS tail
    init_c = torch.tensor([[10, m.mask_token_id, m.mask_token_id, delim_id, m.eos_token_id, m.eos_token_id]])
    cl_m = init_c != m.mask_token_id

    for dmode in ("global_sc", "block_sc", "block_resc"):
        out_c, _ = m.generate_from_canvas(
            p_ids, p_val, canvas_len=6, T=4, K=1, init_canvas=init_c, clamp_mask=cl_m,
            decode_mode=dmode, block_size=4, steps_per_block=2,
        )
        assert out_c[0, 3].item() == delim_id, f"{dmode} overwrote clamped right delimiter"
        assert out_c[0, 2].item() != delim_id, f"{dmode} duplicated clamped right delimiter at pos 2"
        assert out_c[0, 2].item() == alt_id, f"{dmode} did not fall back cleanly to alt_id"


