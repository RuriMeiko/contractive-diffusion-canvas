"""End-to-end tests for Unified 1-Body `RecurrentQwenCanvasForCausalLM` (Qwen3 & Qwen3.8-27B hybrid)."""
import os

import torch
from fastapi.testclient import TestClient
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3_5Config,
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
)

from agent.universal_server import create_app
from modeling_recurrent_qwen import RecurrentQwenCanvasForCausalLM, unwrap_and_export_1body
from train_27b_pro6000 import _attach_unified_lora


def test_qwen3_real_1body_export_and_reload(tmp_path):
    model_id = "Qwen/Qwen3-0.6B"
    ids = torch.tensor([[10, 20, 30, 40, 50, 60, 0, 0], [11, 21, 31, 41, 51, 61, 71, 81]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)

    ref = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()
    with torch.no_grad():
        ref_logits = ref(input_ids=ids, attention_mask=mask).logits.clone()
    del ref

    unified = RecurrentQwenCanvasForCausalLM.from_base_model(
        model_id, core_start=10, core_end=18, default_k_iters=4, dtype=torch.float32
    ).eval()
    with torch.no_grad():
        k1_logits = unified(input_ids=ids, attention_mask=mask, k_iters=1).logits
    valid = mask.bool()
    assert (ref_logits[valid] - k1_logits[valid]).abs().max().item() < 1e-4

    # Train 1 step with PEFT LoRA + canvas controller, then merge & export 1-body HF dir
    peft_m = _attach_unified_lora(unified, lora_r=4)
    peft_m.train()
    lbl = ids.clone()
    lbl[:, :4] = -100
    lbl[mask == 0] = -100
    opt = torch.optim.AdamW([p for p in peft_m.parameters() if p.requires_grad], lr=1e-3)
    for _ in range(2):
        opt.zero_grad()
        out = peft_m(input_ids=ids, attention_mask=mask, labels=lbl, k_iters=3, return_trajectory=True, freeze_prelude=True)
        base_u = peft_m.get_base_model()
        s_tail = base_u.tail_step(out.last_core_state, out.loop_ctx)
        loss = out.loss + 0.05 * (s_tail - out.last_core_state.detach()).pow(2).mean()
        loss.backward()
        opt.step()

    tok = AutoTokenizer.from_pretrained(model_id)
    out_dir = str(tmp_path / "qwen3_1body")
    unwrap_and_export_1body(peft_m, out_dir, tokenizer=tok)

    assert not os.path.exists(os.path.join(out_dir, "adapter_config.json"))
    assert not os.path.exists(os.path.join(out_dir, "adapter_model.safetensors"))
    assert os.path.exists(os.path.join(out_dir, "modeling_recurrent_qwen.py"))

    reloaded = AutoModelForCausalLM.from_pretrained(out_dir, trust_remote_code=True, dtype=torch.float32).eval()
    assert isinstance(reloaded, type(reloaded))
    with torch.no_grad():
        r_k1 = reloaded(input_ids=ids, attention_mask=mask, k_iters=1).logits
        r_k4 = reloaded(input_ids=ids, attention_mask=mask, k_iters=4).logits
    assert torch.isfinite(r_k1).all() and torch.isfinite(r_k4).all()
    assert (r_k1 - r_k4).abs().max().item() > 1e-4


def _tiny_qwen3_5_text_cfg():
    return Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        rms_norm_eps=1e-6,
    )


def test_qwen3_5_hybrid_27b_arch_and_1body_export(tmp_path):
    torch.manual_seed(0)
    tcfg = _tiny_qwen3_5_text_cfg()
    causal_base = Qwen3_5ForCausalLM(tcfg).float().eval()

    ids = torch.randint(0, 128, (2, 12))
    mask = torch.ones_like(ids)
    with torch.no_grad():
        ref_logits = causal_base(input_ids=ids, attention_mask=mask).logits.clone()

    unified = RecurrentQwenCanvasForCausalLM.from_base_model(
        causal_base, core_start=4, core_end=8, default_k_iters=3, dtype=torch.float32
    ).eval()
    with torch.no_grad():
        u_k1 = unified(input_ids=ids, attention_mask=mask, k_iters=1).logits
    assert (ref_logits - u_k1).abs().max().item() < 1e-4

    # Strict causality across hybrid DeltaNet + Full Attention loops
    with torch.no_grad():
        unified.canvas_in_proj.weight.normal_(std=0.05)
        ids_b = ids.clone()
        ids_b[:, 8:] = (ids_b[:, 8:] + 17) % 128
        la = unified(input_ids=ids, attention_mask=mask, k_iters=3).logits
        lb = unified(input_ids=ids_b, attention_mask=mask, k_iters=3).logits
    assert (la[:, :8] - lb[:, :8]).abs().max().item() < 1e-5

    # Also verify Qwen3_5ForConditionalGeneration extraction (matches Qwen/Qwen3.8-27B!)
    vcfg = Qwen3_5VisionConfig(
        hidden_size=32, intermediate_size=64, num_heads=4, depth=2, out_hidden_size=32
    )
    cond_cfg = Qwen3_5Config(text_config=tcfg, vision_config=vcfg)
    cond_base = Qwen3_5ForConditionalGeneration(cond_cfg).float().eval()
    u_cond = RecurrentQwenCanvasForCausalLM.from_base_model(cond_base, dtype=torch.float32)
    assert u_cond.config.base_model_type == "qwen3_5_text"

    # LoRA + gradient step + merge & export + reload
    peft_m = _attach_unified_lora(unified, lora_r=4)
    peft_m.train()
    lbl = ids.clone()
    lbl[:, :6] = -100
    opt = torch.optim.AdamW([p for p in peft_m.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(2):
        opt.zero_grad()
        out = peft_m(input_ids=ids, attention_mask=mask, labels=lbl, k_iters=3, return_trajectory=True, freeze_prelude=True)
        out.loss.backward()
        opt.step()

    out_dir = str(tmp_path / "qwen35_1body")
    unwrap_and_export_1body(peft_m, out_dir)
    reloaded = AutoModelForCausalLM.from_pretrained(out_dir, trust_remote_code=True, dtype=torch.float32).eval()
    with torch.no_grad():
        out_r = reloaded(input_ids=ids, attention_mask=mask, k_iters=3).logits
    assert torch.isfinite(out_r).all()


def test_universal_server_serves_unified_1body(tmp_path):
    cfg = Qwen3Config(
        vocab_size=151936,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    torch.manual_seed(1)
    tiny = Qwen3ForCausalLM(cfg).float()
    unified = RecurrentQwenCanvasForCausalLM.from_base_model(
        tiny, core_start=1, core_end=3, default_k_iters=3, dtype=torch.float32
    )
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    out_dir = str(tmp_path / "srv_1body")
    unwrap_and_export_1body(unified, out_dir, tokenizer=tok)

    app = create_app(unified_model=out_dir)
    client = TestClient(app)
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 4,
        "k_iters": 3,
    })
    assert r.status_code == 200
    data = r.json()
    assert data["choices"][0]["message"]["role"] == "assistant"
