"""Fix rambling/looping thinking in Qwen3-0.6B by a weight edit (activation-steering direction baked
into the weights, abliteration-style), following what was reported for Astra/Qwen3.5-0.8B.

1. collect: batched greedy thinking on train prompts; label each trace "ramble" (no </think> within
   the budget, or high n-gram repetition) or "concise"; direction_l = mean(ramble) - mean(concise)
   of the residual stream over thinking tokens, per layer.
2. sweep: on held-out prompts, project the direction out of the residual stream (all layers) or
   subtract it at one layer; measure closure rate, thinking length, repetition, tool-call intent.
3. bake: W <- (I - d d^T) W for embed_tokens, every o_proj and down_proj (no new parameters), save,
   and re-measure without hooks.

  python -m agent.steer --out ckpt/qwen3-0.6b-steered
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent import tools as T
from agent.llm import SYSTEM


def prompts(seed):
    rng = random.Random(seed)
    out = []
    for _ in range(40):
        a, b, m = rng.randint(10**6, 10**9), rng.randint(10**6, 10**9), rng.choice([7, 11, 13, 17, 97])
        out.append(("math", rng.choice([f"Tính chính xác {a} * {b} rồi lấy phần dư khi chia cho {m}.",
                                        f"What is ({a} * {b}) mod {m}? Give the exact number.",
                                        f"Tổng của {a} và {b} nhân với {m} bằng bao nhiêu?"])))
    facts = ["Thủ đô của Úc là gì?", "Who won the 2022 FIFA World Cup?", "Năm 2026 Việt Nam có bao nhiêu tỉnh thành?",
             "What is the latest version of Python?", "Ai là tác giả Truyện Kiều?", "How tall is Mount Fuji in meters?",
             "Giá vàng SJC hôm nay bao nhiêu?", "When was the transistor invented?", "DeepSeek-V4.1 có Engram không?",
             "Dân số Hà Nội hiện nay là bao nhiêu?", "Which company makes the RTX 3060?", "Sông dài nhất thế giới là sông nào?",
             "What is the boiling point of ethanol?", "Ngày Quốc khánh Việt Nam là ngày nào?", "Who is the CEO of Nvidia?",
             "Tốc độ ánh sáng là bao nhiêu km/s?", "What does GRPO stand for in reinforcement learning?",
             "Hồ Hoàn Kiếm nằm ở quận nào?", "What is the population of Tokyo?", "Ai phát minh ra điện thoại?"]
    chat = ["Chào bạn!", "Bạn khỏe không?", "Kể một câu chuyện cười ngắn.", "Explain recursion in one sentence.",
            "Cảm ơn bạn nhé.", "What can you help me with?", "Viết một câu thơ về mùa thu.", "Tell me something interesting."]
    out += [("fact", f) for f in facts] + [("chat", c) for c in chat]
    rng.shuffle(out)
    return out


def repetition(text, n=8):
    w = text.split()
    grams = [" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))]
    return 0.0 if not grams else 1 - len(set(grams)) / len(grams)


class Lab:
    def __init__(self, model_name, device="cuda"):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device).eval()
        self.device = device
        self.think_end = self.tok.convert_tokens_to_ids("</think>")
        self.tc_open = self.tok.convert_tokens_to_ids("<tool_call>")
        self.hooks = []

    def chat_prompt(self, q):
        return self.tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                                            tools=T.openai_tools(), add_generation_prompt=True, tokenize=False,
                                            enable_thinking=True)

    @torch.no_grad()
    def generate(self, qs, budget, extra=96, bs=16):
        """Greedy thinking for each prompt; returns per-prompt dict with stats and token ids."""
        res = []
        for i in range(0, len(qs), bs):
            ps = [self.chat_prompt(q) for q in qs[i:i + bs]]
            enc = self.tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            out = self.model.generate(**enc, max_new_tokens=budget + extra, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
            for j in range(len(ps)):
                gen = out[j, enc["input_ids"].shape[1]:].tolist()
                close = gen.index(self.think_end) if self.think_end in gen else None
                closed = close is not None and close <= budget
                think_ids = gen[:close] if close is not None else gen[:budget]
                text = self.tok.decode(think_ids, skip_special_tokens=True)
                after = gen[close + 1:] if close is not None else []
                res.append({"closed": closed, "think_len": len(think_ids), "rep": repetition(text),
                            "tool": self.tc_open in after[:extra], "prompt": ps[j], "think_ids": think_ids})
        return res

    @torch.no_grad()
    def mean_states(self, items):
        """per example: mean residual stream (all layers) over its thinking tokens -> [n, layers+1, d]."""
        vecs = []
        for it in items:
            p = self.tok(it["prompt"], add_special_tokens=False)["input_ids"]
            ids = torch.tensor([p + it["think_ids"]], device=self.device)
            hs = self.model(ids, output_hidden_states=True).hidden_states
            vecs.append(torch.stack([h[0, len(p):].float().mean(0) for h in hs]).cpu())
        return torch.stack(vecs)

    def clear(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def project_out(self, d, layers=None):
        d = d.to(self.device, torch.bfloat16)
        layers = range(len(self.model.model.layers)) if layers is None else layers

        def hook(m, i, o):
            h = o[0] if isinstance(o, tuple) else o
            h = h - (h @ d)[..., None] * d
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        for l in layers:
            self.hooks.append(self.model.model.layers[l].register_forward_hook(hook))

    def subtract(self, d, layer, alpha):
        d = d.to(self.device, torch.bfloat16)

        def hook(m, i, o):
            h = o[0] if isinstance(o, tuple) else o
            h = h - alpha * d
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        self.hooks.append(self.model.model.layers[layer].register_forward_hook(hook))

    @torch.no_grad()
    def bake(self, d):
        """Orthogonalise every matrix that writes into the residual stream against d."""
        d = d.to(self.device, torch.float32)
        m = self.model.model
        E = m.embed_tokens.weight.data.float()
        m.embed_tokens.weight.data = (E - (E @ d)[:, None] * d).to(torch.bfloat16)
        for layer in m.layers:
            for lin in (layer.self_attn.o_proj, layer.mlp.down_proj):
                W = lin.weight.data.float()                      # [hidden, in]
                lin.weight.data = (W - torch.outer(d, d @ W)).to(torch.bfloat16)


def bake_bias(lab, vec, layer_idx):
    """Subtract vec from the residual stream inside layer `layer_idx` via its attention o_proj bias.
    Qwen3 supports o_proj biases when config.attention_bias=True; all other biases are zero, so this
    is a standard Qwen3 checkpoint (no custom code) whose only change is one constant bias vector."""
    model = lab.model
    cfg = model.config
    cfg.attention_bias = True
    new = type(model)(cfg).to(lab.device, torch.bfloat16)
    missing, unexpected = new.load_state_dict(model.state_dict(), strict=False)
    assert all(k.endswith(".bias") for k in missing) and not unexpected, (missing[:3], unexpected[:3])
    with torch.no_grad():
        for k, p in new.named_parameters():
            if k.endswith(".bias"):
                p.zero_()
        new.model.layers[layer_idx].self_attn.o_proj.bias.copy_(-vec.to(lab.device, torch.bfloat16))
    lab.model = new.eval()


def summary(rs, kinds):
    def agg(sel):
        sel = [r for r, k in zip(rs, kinds) if k in sel]
        return {"n": len(sel), "closed": round(sum(r["closed"] for r in sel) / len(sel), 3),
                "think_len": round(sum(r["think_len"] for r in sel) / len(sel)),
                "rep": round(sum(r["rep"] for r in sel) / len(sel), 3),
                "tool": round(sum(r["tool"] for r in sel) / len(sel), 3)}
    return {"all": agg({"math", "fact", "chat"}), "math+fact": agg({"math", "fact"}), "chat": agg({"chat"})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--budget", type=int, default=512)
    ap.add_argument("--out", default="ckpt/qwen3-0.6b-steered")
    args = ap.parse_args()
    t0 = time.time()
    lab = Lab(args.model)
    train, test = prompts(1), prompts(2)
    tr = lab.generate([q for _, q in train], args.budget)
    bad = [r for r in tr if not r["closed"] or r["rep"] > 0.3]
    good = [r for r in tr if r["closed"] and r["rep"] <= 0.3]
    print(f"train: {len(bad)} ramble / {len(good)} concise ({time.time() - t0:.0f}s)", flush=True)
    Sb, Sg = lab.mean_states(bad), lab.mean_states(good)
    dirs = Sb.mean(0) - Sg.mean(0)                                  # [layers+1, d]
    import os
    os.makedirs(args.out, exist_ok=True)
    torch.save({"dirs": dirs, "n_ramble": len(bad), "n_concise": len(good)}, args.out + "/dirs.pt")
    norms = dirs.norm(dim=1)
    print("direction norm per layer:", [round(float(x), 1) for x in norms], flush=True)
    kinds = [k for k, _ in test]
    qs = [q for _, q in test]
    results = {"base": summary(lab.generate(qs, args.budget), kinds)}
    print("base", json.dumps(results["base"]), flush=True)
    L = len(lab.model.model.layers)
    for layer in (L // 3, L // 2, 2 * L // 3):
        d = dirs[layer + 1] / dirs[layer + 1].norm()
        lab.project_out(d)
        results[f"ablate_L{layer}"] = summary(lab.generate(qs, args.budget), kinds)
        lab.clear()
        print(f"ablate dir from L{layer}", json.dumps(results[f"ablate_L{layer}"]), flush=True)
        for alpha in (0.5, 1.0):
            lab.subtract(dirs[layer + 1] * alpha, layer, 1.0)
            results[f"sub_L{layer}_a{alpha}"] = summary(lab.generate(qs, args.budget), kinds)
            lab.clear()
            print(f"subtract L{layer} a={alpha}", json.dumps(results[f"sub_L{layer}_a{alpha}"]), flush=True)
    best = max((k for k in results if k.startswith("sub_")),
               key=lambda k: (results[k]["math+fact"]["closed"] + results[k]["math+fact"]["tool"]))
    layer, alpha = int(best.split("_L")[1].split("_")[0]), float(best.split("_a")[1])
    bake_bias(lab, dirs[layer + 1] * alpha, layer + 1)
    results["baked_" + best] = summary(lab.generate(qs, args.budget), kinds)
    print("baked", best, "as o_proj bias of layer", layer + 1, json.dumps(results["baked_" + best]), flush=True)
    lab.model.save_pretrained(args.out)
    lab.tok.save_pretrained(args.out)
    torch.save({"vector": dirs[layer + 1] * alpha, "layer": layer, "alpha": alpha}, args.out + "/steer_vector.pt")
    json.dump(results, open(args.out + "/steer_results.json", "w"), indent=1)
    print(f"saved {args.out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
