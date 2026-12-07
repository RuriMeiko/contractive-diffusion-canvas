"""Unit tests for Mid-Layer Recurrent Qwen3 Canvas (`recurrent_qwen_canvas.py`)."""
import torch
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

from recurrent_qwen_canvas import RecurrentQwenCanvas, recurrent_chain_loss


def test_k1_exact_identity_with_hf_qwen3():
    model_id = "Qwen/Qwen3-0.6B"
    ids = torch.tensor([[10, 20, 30, 40, 50, 60, 0, 0], [15, 25, 35, 45, 55, 65, 75, 85]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)

    ref = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()
    with torch.no_grad():
        ref_logits = ref(input_ids=ids, attention_mask=mask).logits.clone()
    del ref

    rec = RecurrentQwenCanvas(
        model_id, core_start=10, core_end=18, use_lora=False, dtype=torch.float32
    ).eval()
    with torch.no_grad():
        rec_logits, _, _, _ = rec.forward_recurrent(ids, mask, k_iters=1, use_ckpt=False)

    valid = mask.bool()
    diff = (ref_logits[valid] - rec_logits[valid]).abs().max().item()
    assert diff < 1e-4, f"K=1 identity diff={diff}"


def _tiny_6layer_qwen3():
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
    )
    torch.manual_seed(0)
    return Qwen3ForCausalLM(cfg).float()


def test_strict_causality_across_loops():
    base = _tiny_6layer_qwen3()
    rec = RecurrentQwenCanvas(base, core_start=2, core_end=4, use_lora=False, dtype=torch.float32).eval()
    with torch.no_grad():
        rec.in_proj.weight.normal_(std=0.2)

    ids_a = torch.randint(0, 128, (2, 12))
    ids_b = ids_a.clone()
    ids_b[:, 8:] = (ids_b[:, 8:] + 19) % 128
    mask = torch.ones_like(ids_a)

    with torch.no_grad():
        la, sa, _, _ = rec.forward_recurrent(ids_a, mask, k_iters=4, use_ckpt=False)
        lb, sb, _, _ = rec.forward_recurrent(ids_b, mask, k_iters=4, use_ckpt=False)

    assert (sa[:, :8] - sb[:, :8]).abs().max().item() < 1e-6
    assert (la[:, :8] - lb[:, :8]).abs().max().item() < 1e-6


def test_contractive_boundedness_high_k():
    base = _tiny_6layer_qwen3()
    rec = RecurrentQwenCanvas(base, core_start=2, core_end=4, use_lora=False, dtype=torch.float32).eval()
    with torch.no_grad():
        rec.in_proj.weight.normal_(std=0.002)
    ids = torch.randint(0, 128, (2, 10))
    mask = torch.ones_like(ids)
    with torch.no_grad():
        logits, s16, traj, _ = rec.forward_recurrent(ids, mask, k_iters=16, return_trajectory=True, use_ckpt=False)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(s16).all()
    rms_per_step = traj.pow(2).mean(dim=-1).sqrt().mean(dim=(0, 2))
    assert float(rms_per_step.max()) < float(rms_per_step[0]) * 3.0


def test_recurrent_chain_grad_flow():
    base = _tiny_6layer_qwen3()
    rec = RecurrentQwenCanvas(base, core_start=2, core_end=4, use_lora=True, lora_r=4, dtype=torch.float32)

    ids = torch.randint(0, 128, (2, 12))
    attn = torch.ones_like(ids)
    pm = torch.zeros_like(ids, dtype=torch.bool)
    pm[:, :8] = True
    labels = ids.clone()
    labels[:, :8] = -100
    milestones = torch.randint(0, 100, (2, 4))

    trainable = [p for p in rec.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-2)
    for step in range(2):
        opt.zero_grad()
        loss, _ = recurrent_chain_loss(rec, ids, attn, pm, labels, milestones, depth=4)
        assert torch.isfinite(loss)
        loss.backward()
        if step == 1:
            assert rec.in_proj.weight.grad is not None and rec.in_proj.weight.grad.abs().sum() > 0
            assert rec.gate_proj.weight.grad is not None and rec.gate_proj.weight.grad.abs().sum() > 0
            assert rec.step_head.weight.grad is not None and rec.step_head.weight.grad.abs().sum() > 0
            base_m = rec._qwen_for_causal_lm().model
            # Prelude layer 0 has zero LoRA / frozen weights
            assert all(p.grad is None for p in base_m.layers[0].parameters())
            # Core layer 2 LoRA has non-zero grad
            core_grads = [p.grad.abs().sum().item() for p in base_m.layers[2].parameters() if p.requires_grad and p.grad is not None]
            assert len(core_grads) > 0 and sum(core_grads) > 0
        opt.step()
