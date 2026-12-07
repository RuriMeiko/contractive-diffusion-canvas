"""MVP-A train/eval on frozen Qwen3-0.6B: --variant engram | random | lora | none.

engram : h <- h + gate(h, e) * W_out(e_n) after decoder layer --layer, e = precomputed DeepSeek-V4.1
         Engram layer-1 vector of the token (mvpa_stream.py), e_n = RMSNorm(e).
         gate = sigmoid(signed_sqrt(<RMSNorm(W_k e_n), RMSNorm(h)> / sqrt(d)))  (DeepSeek's gating form)
         Only W_out is zero-initialised.
random : identical adapter; e = sum over the token's 24 rows of a deterministic hash-normal vector
         seeded by row_id (same n-gram -> same vector), nothing stored on disk.
lora   : LoRA r=16 on q_proj, v_proj of all layers (~same trainable parameter count).
none   : frozen Qwen3-0.6B, evaluation only.

  torchrun --nproc_per_node 2 mvpa_train.py --variant engram --data /tmp/mvpa --out /kaggle/working/mvpa_engram
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

QWEN = "Qwen/Qwen3-0.6B"
SOURCES = ["wiki_en", "wiki_vi", "math"]
MASK32 = 0xFFFFFFFF


# ----------------------------------------------------------------------------- engram / random vectors
class Vectors:
    def __init__(self, data, variant, d=1024):
        self.variant, self.d = variant, d
        self.sets = {}
        if variant == "engram":
            idx = json.load(open(f"{data}/engram_index.json"))
            self.q = np.load(f"{data}/engram_e8.npy", mmap_mode="r")
            self.s = np.load(f"{data}/engram_scale.npy", mmap_mode="r")
            self.off = dict(zip(idx["sets"], idx["offsets"]))
        self.data = data

    def get(self, set_name, starts, length, device):
        """[B, length, d] float32 vectors for tokens starts[i] .. starts[i]+length of set_name."""
        if self.variant == "engram":
            o = self.off[set_name]
            q = np.stack([self.q[o + s:o + s + length] for s in starts])
            sc = np.stack([self.s[o + s:o + s + length] for s in starts])
            x = torch.from_numpy(q).to(device).view(torch.float8_e4m3fn).float()
            return x * torch.from_numpy(sc.astype(np.float32)).to(device)[..., None]
        rows = self.rows(set_name)
        r = torch.from_numpy(np.stack([rows[s:s + length] for s in starts]).astype(np.int64)).to(device)
        return hash_normal_sum(r, self.d)

    def rows(self, set_name):
        if set_name not in self.sets:
            self.sets[set_name] = np.load(f"{self.data}/{set_name}_rows.npy", mmap_mode="r")
        return self.sets[set_name]


def _mix32(x):
    x = (((x >> 16) ^ x) * 0x45D9F3B) & MASK32
    x = (((x >> 16) ^ x) * 0x45D9F3B) & MASK32
    return (x >> 16) ^ x


def hash_normal_sum(rows, d):
    """rows [B, L, 24] int64 -> sum_h N(0,1)^d vector keyed by (row_id, dim), / sqrt(24)."""
    k = torch.arange(d, device=rows.device, dtype=torch.int64)
    out = torch.zeros(*rows.shape[:2], d, device=rows.device)
    for h in range(rows.shape[-1]):
        x = rows[..., h:h + 1] * d + k                       # < 2^39, unique per (row, dim)
        a = _mix32((x & MASK32) ^ _mix32((x >> 32) + 0x9E3779B9 & MASK32))
        b = _mix32(a ^ 0x5BD1E995)
        u1 = (a.float() + 0.5) / 4294967296.0
        u2 = (b.float() + 0.5) / 4294967296.0
        out += torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2 * math.pi * u2)
    return out / math.sqrt(rows.shape[-1])


# ----------------------------------------------------------------------------- adapter
class EngramAdapter(nn.Module):
    def __init__(self, d_e, d_model):
        super().__init__()
        self.norm_e = nn.RMSNorm(d_e)
        self.w_k = nn.Linear(d_e, d_model, bias=False)
        self.norm_k = nn.RMSNorm(d_model)
        self.norm_q = nn.RMSNorm(d_model)
        self.w_out = nn.Linear(d_e, d_model, bias=False)
        nn.init.zeros_(self.w_out.weight)                      # the single zero-init point
        self.e = None

    def forward(self, h):
        e = self.norm_e(self.e.to(h.dtype))
        key = self.norm_k(self.w_k(e))
        dot = (self.norm_q(h) * key).sum(-1, keepdim=True) / math.sqrt(h.shape[-1])
        gate = torch.sigmoid(torch.sign(dot) * dot.abs().clamp_min(1e-6).sqrt())
        return h + gate * self.w_out(e)


def attach(model, adapter, layer):
    def hook(mod, inp, out):
        if isinstance(out, tuple):
            return (adapter(out[0]),) + tuple(out[1:])
        return adapter(out)
    return model.model.layers[layer].register_forward_hook(hook)


# ----------------------------------------------------------------------------- data
class TrainStream:
    def __init__(self, data, seq, seed):
        self.ids = {s: np.load(f"{data}/train_{s}_ids.npy", mmap_mode="r") for s in SOURCES}
        self.n = {s: len(v) for s, v in self.ids.items()}
        tot = sum(self.n.values())
        self.p = np.array([self.n[s] / tot for s in SOURCES])
        self.seq = seq
        self.rng = np.random.default_rng(seed)

    def batch(self, bs):
        s = SOURCES[int(self.rng.choice(len(SOURCES), p=self.p))]
        starts = self.rng.integers(0, self.n[s] - self.seq - 1, size=bs)
        ids = np.stack([self.ids[s][a:a + self.seq] for a in starts]).astype(np.int64)
        return f"train_{s}", starts, ids


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, adapter, vec, data, device, seq, bs, tok, max_ppl_tokens):
    model.eval()
    res = {}
    for s in SOURCES:
        name = f"heldout_{s}"
        ids = np.load(f"{data}/{name}_ids.npy", mmap_mode="r")
        n = min(len(ids), max_ppl_tokens) // seq * seq
        starts = list(range(0, n, seq))
        nll, cnt = 0.0, 0
        for i in range(0, len(starts), bs):
            st = starts[i:i + bs]
            x = torch.from_numpy(np.stack([ids[a:a + seq] for a in st]).astype(np.int64)).to(device)
            if adapter is not None:
                adapter.e = vec.get(name, st, seq, device)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=x).logits.float()
            l = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="sum")
            nll += float(l)
            cnt += x[:, 1:].numel()
        res[f"ppl_{s}"] = math.exp(nll / cnt)
    items = json.load(open(f"{data}/mc_items.json"))
    ids = np.load(f"{data}/mc_ids.npy", mmap_mode="r")
    docs = np.load(f"{data}/mc_docs.npy")
    cand = [tok.encode(f" {c}", add_special_tokens=False)[0] for c in "ABCD"]
    correct = {}
    order = np.argsort(np.diff(docs))
    for i in range(0, len(order), bs):
        grp = order[i:i + bs]
        L = int(max(docs[g + 1] - docs[g] for g in grp))
        x = torch.full((len(grp), L), tok.pad_token_id or 0, dtype=torch.long)
        att = torch.zeros((len(grp), L), dtype=torch.long)
        lens = []
        for j, g in enumerate(grp):
            a, b = int(docs[g]), int(docs[g + 1])
            x[j, :b - a] = torch.from_numpy(np.asarray(ids[a:b]).astype(np.int64))
            att[j, :b - a] = 1
            lens.append(b - a)
        x, att = x.to(device), att.to(device)
        if adapter is not None:
            e = torch.zeros(len(grp), L, vec.d, device=device)
            for j, g in enumerate(grp):
                e[j, :lens[j]] = vec.get("mc", [int(docs[g])], lens[j], device)[0]
            adapter.e = e
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=x, attention_mask=att).logits
        for j, g in enumerate(grp):
            pred = int(logits[j, lens[j] - 1, cand].argmax())
            b_ = items[g]["bench"]
            correct.setdefault(b_, []).append(pred == items[g]["label"])
    for b_, v in correct.items():
        res[f"acc_{b_}"] = float(np.mean(v))
        res[f"n_{b_}"] = len(v)
    model.train()
    return res


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["engram", "random", "lora", "none"], required=True)
    ap.add_argument("--data", default="/tmp/mvpa")
    ap.add_argument("--tokens", type=float, default=30e6)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--bs", type=int, default=8, help="sequences per GPU per step")
    ap.add_argument("--lr", type=float, default=0)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--max-ppl-tokens", type=int, default=200_000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ddp = "LOCAL_RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if ddp else 0
    world = dist.get_world_size() if ddp else 1
    device = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN)
    model = AutoModelForCausalLM.from_pretrained(QWEN, torch_dtype=torch.float16).to(device)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    adapter, vec = None, None
    if args.variant in ("engram", "random"):
        vec = Vectors(args.data, args.variant)
        adapter = EngramAdapter(1024, model.config.hidden_size).to(device)
        attach(model, adapter, args.layer)
        params = list(adapter.parameters())
        lr = args.lr or 1e-3
    elif args.variant == "lora":
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                                                 target_modules=["q_proj", "v_proj"]))
        params = [p for p in model.parameters() if p.requires_grad]
        for p in params:
            p.data = p.data.float()
        lr = args.lr or 5e-4
    else:
        params = []
    n_train = sum(p.numel() for p in params)
    if rank == 0:
        print(f"variant {args.variant}: trainable {n_train / 1e6:.2f}M, world {world}", flush=True)
    log = {"variant": args.variant, "trainable": n_train}
    if params:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads() if args.variant == "lora" else None
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
        scaler = torch.amp.GradScaler()
        steps = int(args.tokens // (args.seq * args.bs * world))
        warm = min(200, steps // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
        data = TrainStream(args.data, args.seq, seed=rank)
        t0, ema = time.time(), None
        model.train()
        for step in range(steps):
            name, starts, ids = data.batch(args.bs)
            x = torch.from_numpy(ids).to(device)
            if adapter is not None:
                adapter.e = vec.get(name, starts, args.seq, device)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=x, labels=x).loss
            scaler.scale(loss).backward()
            if ddp:
                for p in params:
                    if p.grad is not None:
                        dist.all_reduce(p.grad)
                        p.grad /= world
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            if step % 50 == 0:
                ema = float(loss) if ema is None else 0.9 * ema + 0.1 * float(loss)
            if rank == 0 and step % 200 == 0:
                el = time.time() - t0
                print(f"step {step}/{steps} loss {ema:.4f} | {(step + 1) * args.seq * args.bs * world / el:,.0f} tok/s "
                      f"eta {(steps - step) * el / (step + 1) / 60:.0f}m", flush=True)
        log["train_loss_final"] = ema
        log["train_seconds"] = time.time() - t0
    if rank == 0:
        res = evaluate(model, adapter, vec, args.data, device, args.seq, args.bs, tok, args.max_ppl_tokens)
        log.update(res)
        print(json.dumps(log, indent=1), flush=True)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(log, open(args.out + ".json", "w"), indent=1)
        if adapter is not None:
            torch.save(adapter.state_dict(), args.out + "_adapter.pt")
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
