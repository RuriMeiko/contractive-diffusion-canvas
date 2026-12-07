"""Unit tests for Stage A SWE-smith training pipeline (`train_inline_agent.py`)."""
import json

import torch

from inline_canvas import QwenWithInlineCanvas, cpet_inline_loss
from test_inline_canvas import TinyCausalLM
from train_inline_agent import (
    _parse_tool_name,
    extract_deepseek_coding_row,
    extract_turns_from_trajectory,
    is_val_instance,
)


class _DummyTok:
    eos_token_id = 0
    pad_token_id = 0

    def encode(self, s: str, add_special_tokens=False):
        return [1 + (ord(c) % 60) for c in s[:4096]]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


def test_normalize_and_extract_turns():
    tok = _DummyTok()
    msgs = [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": [{"type": "text", "text": "Fix bug in foo.py"}]},
        {
            "role": "assistant",
            "content": "Let me inspect foo.py first.",
            "tool_calls": [
                {"type": "function", "function": {"name": "bash", "arguments": '{"command": "cat foo.py"}'}}
            ],
        },
        {"role": "tool", "content": [{"type": "text", "text": "def foo(): return 1"}]},
        {"role": "assistant", "content": "All fixed and tests pass."},
    ]
    row = {"instance_id": "repo__proj.123", "resolved": True, "messages": json.dumps(msgs)}
    turns = extract_turns_from_trajectory(row, tok, max_turns_per_traj=6, max_prompt_tokens=512, max_target_tokens=256)
    assert len(turns) == 2
    assert turns[0]["tool_name"] == "bash"
    assert "<tool_call>" in turns[0]["target"]
    assert _parse_tool_name(turns[0]["target"]) == "bash"
    assert turns[1]["tool_name"] == "NONE"

    # Unresolved trajectories are filtered out
    row_bad = {"instance_id": "repo__proj.123", "resolved": False, "messages": msgs}
    assert extract_turns_from_trajectory(row_bad, tok) == []


def test_extract_deepseek_coding_row():
    tok = _DummyTok()
    row = {
        "id": "abc123",
        "input": "Solve array gcd problem in Python.",
        "output": "<think>\nFirst compute gcd...\n</think>\n\n```python\nimport math\nprint(math.gcd(4, 6))\n```",
    }
    item = extract_deepseek_coding_row(row, tok, max_prompt_tokens=256, max_target_tokens=256)
    assert item is not None
    assert item["source"] == "deepseek_code"
    assert item["tool_name"] == "NONE"
    assert "<think>" not in item["target"]
    assert "math.gcd" in item["target"]

    # Oversized target is filtered out
    big_row = {"id": "big", "input": "x", "output": "```python\n" + ("a=1\n" * 200) + "```"}
    assert extract_deepseek_coding_row(big_row, tok, max_target_tokens=50) is None


def test_disjoint_instance_split():
    ids = [f"org__repo.{i}" for i in range(200)]
    tr = {i for i in ids if not is_val_instance(i)}
    va = {i for i in ids if is_val_instance(i)}
    assert len(tr) > 0 and len(va) > 0
    assert tr.isdisjoint(va)
    # Deterministic across repeated calls
    assert all(is_val_instance(i) for i in va)


def test_hook_fires_with_upper_layer_trainable():
    torch.manual_seed(0)
    base = TinyCausalLM(vocab=64, d=32, n_layers=3)
    wrap = QwenWithInlineCanvas(base, hook_layer=1, d_canvas=32, heads=4, n_local=12, n_reg=2)
    # Simulate upper-layer LoRA: only layer 2 has trainable params, layers 0..1 stay frozen
    for p in wrap.backbone.layers[2].parameters():
        p.requires_grad_(True)

    ids = torch.randint(0, 64, (2, 10))
    attn = torch.ones_like(ids)
    pm = torch.zeros_like(ids, dtype=torch.bool)
    pm[:, :5] = True
    labels = ids.clone()
    labels[:, :5] = -100

    # Two steps so w_out becomes non-zero on step 1 and canvas receives grad on step 2
    trainable = [p for p in wrap.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-2)
    for step in range(2):
        opt.zero_grad()
        loss, _ = cpet_inline_loss(wrap, ids, attn, pm, labels, k1=3, grad_iters=2, k2_extra=2)
        loss.backward()
        if step == 1:
            assert wrap.canvas.core.gate_proj.weight.grad.abs().sum() > 0
            assert wrap.backbone.layers[2].out.weight.grad.abs().sum() > 0
            assert wrap.backbone.layers[0].out.weight.grad is None
        opt.step()
