"""Unit tests for Stage A (InlineLatentCanvas + QwenWithInlineCanvas)."""
import random

import torch
import torch.nn as nn

from inline_canvas import (
    QwenWithInlineCanvas,
    cpet_inline_loss,
    gen_py_trace_sample,
)


class TinyCausalBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x: torch.Tensor, kv_cache=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        if kv_cache is not None:
            pk, pv = kv_cache
            k = torch.cat([pk, k], dim=1)
            v = torch.cat([pv, v], dim=1)
        new_cache = (k, v)
        S = k.shape[1]
        scores = torch.matmul(q, k.transpose(-1, -2)) / (D ** 0.5)
        if T > 1:
            past_len = S - T
            i_idx = torch.arange(T, device=x.device)[:, None] + past_len
            j_idx = torch.arange(S, device=x.device)[None, :]
            scores = scores.masked_fill(j_idx > i_idx, -1e9)
        attn = torch.softmax(scores, dim=-1)
        x = x + self.out(torch.matmul(attn, v))
        x = x + self.ff(x)
        return x, new_cache


class TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 64, n_layers: int = 2):
        super().__init__()
        self.d_model = d
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([TinyCausalBlock(d) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, past_key_values=None, use_cache=False):
        x = self.emb(input_ids)
        next_kvs = []
        for idx, blk in enumerate(self.layers):
            kv = past_key_values[idx] if past_key_values is not None else None
            x, nkv = blk(x, kv_cache=kv)
            next_kvs.append(nkv)
        logits = self.lm_head(x)

        class Out:
            pass

        o = Out()
        o.logits = logits
        o.past_key_values = next_kvs if use_cache else None
        return o


def test_zero_init_exact_identity():
    torch.manual_seed(0)
    base = TinyCausalLM(vocab=64, d=32, n_layers=2)
    ids = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        base_logits = base(ids).logits.clone()

    wrap = QwenWithInlineCanvas(base, hook_layer=0, d_canvas=32, heads=4, n_local=12, n_reg=2)
    pm = torch.zeros_like(ids, dtype=torch.bool)
    pm[:, :7] = True
    with torch.no_grad(), wrap.use_canvas(prompt_mask=pm, k_iters=6):
        wrap_logits = wrap(ids).logits
    assert (base_logits - wrap_logits).abs().max().item() == 0.0


def test_strict_causality_zero_future_leakage():
    torch.manual_seed(1)
    base = TinyCausalLM(vocab=64, d=32, n_layers=2)
    wrap = QwenWithInlineCanvas(base, hook_layer=0, d_canvas=32, heads=4, n_local=12, n_reg=2)
    # Perturb w_out away from zero so canvas actively writes back
    with torch.no_grad():
        wrap.canvas.w_out.weight.normal_(std=0.2)

    prompt_len = 6
    ids_a = torch.randint(0, 64, (2, 12))
    ids_b = ids_a.clone()
    ids_b[:, prompt_len:] = (ids_b[:, prompt_len:] + 17) % 64  # mutate all future answer tokens

    pm = torch.zeros_like(ids_a, dtype=torch.bool)
    pm[:, :prompt_len] = True

    with torch.no_grad():
        with wrap.use_canvas(prompt_mask=pm, k_iters=6):
            log_a = wrap(ids_a).logits
            s_a = wrap._last_s.clone()
        with wrap.use_canvas(prompt_mask=pm, k_iters=6):
            log_b = wrap(ids_b).logits
            s_b = wrap._last_s.clone()

    assert (s_a - s_b).abs().max().item() == 0.0
    assert (log_a[:, :prompt_len] - log_b[:, :prompt_len]).abs().max().item() == 0.0


def test_kv_cache_generate_parity():
    torch.manual_seed(2)
    base = TinyCausalLM(vocab=64, d=32, n_layers=2)
    wrap = QwenWithInlineCanvas(base, hook_layer=0, d_canvas=32, heads=4, n_local=12, n_reg=2)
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


def test_cpet_grad_flow_and_loss_drop():
    torch.manual_seed(3)
    base = TinyCausalLM(vocab=64, d=32, n_layers=2)
    wrap = QwenWithInlineCanvas(base, hook_layer=0, d_canvas=32, heads=4, n_local=12, n_reg=2)
    for p in wrap.backbone.parameters():
        assert not p.requires_grad

    ids = torch.randint(0, 64, (4, 10))
    attn = torch.ones_like(ids)
    pm = torch.zeros_like(ids, dtype=torch.bool)
    pm[:, :6] = True
    labels = ids.clone()
    labels[:, :6] = -100

    opt = torch.optim.AdamW([p for p in wrap.parameters() if p.requires_grad], lr=1e-2)
    losses = []
    for step in range(6):
        opt.zero_grad()
        loss, _ = cpet_inline_loss(wrap, ids, attn, pm, labels, k1=4, grad_iters=3, k2_extra=2)
        assert torch.isfinite(loss)
        loss.backward()
        for p in wrap.backbone.parameters():
            assert p.grad is None
        if step == 0:
            assert wrap.canvas.w_out.weight.grad.abs().sum() > 0
        if step == 1:
            for pname in ("core.gate_proj.weight", "read_q.weight", "write_q.weight", "gate_k.weight"):
                p = dict(wrap.canvas.named_parameters())[pname]
                assert p.grad is not None and p.grad.abs().sum() > 0, f"zero grad on {pname}"
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0]


def test_py_trace_generator():
    rng = random.Random(42)
    for depth in (3, 6, 12):
        prompt, ans = gen_py_trace_sample(rng, n_steps=depth)
        val = int(ans.strip())
        assert 0 <= val < 100
        assert "Answer:" in prompt
