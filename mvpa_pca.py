"""MVP-A step 2a: how much of DeepSeek-V4.1's Engram layer-1 *value* survives projection to d dims?

Streams shard 47 of DeepSeek-V4.1-Flash-1017 once over HTTP (no local copy of the 101 GB table):
  1. hash a ~200k-token sample of the TRAIN corpus (official hashing, verified in mvpa_hash.py)
  2. pull exactly the table rows those tokens use (sequential range reads of the fp8 table + e8m0 scales)
  3. value_t = W_v . concat(24 dequantised rows)  with W_v = value rows of the fp8 `wkv` (5120 x 6144)
  4. fit P (top-d eigenvectors of the second moment) on 80% of tokens, report the fraction of
     ||value||^2 retained on the held-out 20% for d = 128 / 256 / 512 / 1024; save P for pass 2.

  python mvpa_pca.py --sample-tokens 200000 --out /kaggle/working/mvpa_pca
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import time
import urllib.request

import numpy as np
import torch

from mvpa_hash import REPO, SOURCES, Layer1Hasher, stream

URL = f"https://huggingface.co/{REPO}/resolve/main/model-00047-of-00048.safetensors"
HC, DIM, HEAD_DIM, NCOL = 4, 5120, 256, 24


def http_range(a, b, retries=5):
    for k in range(retries):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b - 1}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            assert len(data) == b - a, (len(data), b - a)
            return data
        except Exception as e:  # transient network errors
            print(f"  retry {k + 1}: {e}", flush=True)
            time.sleep(3 * (k + 1))
    raise RuntimeError("range read failed")


def header():
    n = struct.unpack("<Q", http_range(0, 8))[0]
    h = json.loads(http_range(8, 8 + n))
    return h, 8 + n


def fp8(buf, shape):
    return torch.frombuffer(bytearray(buf), dtype=torch.uint8).view(torch.float8_e4m3fn).reshape(shape).float()


def e8m0(buf, shape):
    u = torch.frombuffer(bytearray(buf), dtype=torch.uint8).reshape(shape).float()
    return torch.pow(2.0, u - 127.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-tokens", type=int, default=200_000)
    ap.add_argument("--chunk-rows", type=int, default=4_000_000)  # ~1 GB of fp8 rows per range read
    ap.add_argument("--out", default="mvpa_pca")
    args = ap.parse_args()
    t0 = time.time()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(REPO)
    H = Layer1Hasher(tok)

    # 1. sample tokens evenly from the three train sources
    per = args.sample_tokens // len(SOURCES)
    rows_tok = []
    for name, spec in SOURCES.items():
        n = 0
        for text in stream(spec):
            ids = np.array(tok(text, add_special_tokens=False)["input_ids"], np.int64)[: per - n]
            if len(ids):
                rows_tok.append(H.rows(ids))
                n += len(ids)
            if n >= per:
                break
    R = np.concatenate(rows_tok)                      # [T, 24] global table rows
    T = len(R)
    need = np.unique(R)
    print(f"{T} tokens, {len(need)} distinct rows ({time.time() - t0:.0f}s)", flush=True)

    # 2. safetensors layout of shard 47 (layer-1 engram)
    h, base = header()
    W, S = h["layers.1.engram.embed.weight"], h["layers.1.engram.embed.scale"]
    KW, KS = h["layers.1.engram.wkv.weight"], h["layers.1.engram.wkv.scale"]
    n_rows = W["shape"][0]
    print("dtypes:", W["dtype"], S["dtype"], KW["dtype"], KS["dtype"], "rows", n_rows, flush=True)

    # wkv value rows: kv.split([hc*dim, dim]) -> value = last 5120 output rows; fp8 with 32x32 block scales
    kw = fp8(http_range(base + KW["data_offsets"][0], base + KW["data_offsets"][1]), KW["shape"])
    ks = e8m0(http_range(base + KS["data_offsets"][0], base + KS["data_offsets"][1]), KS["shape"])
    Wkv = kw * ks.repeat_interleave(32, 0).repeat_interleave(32, 1)
    Wv = Wkv[HC * DIM:].contiguous()                  # [5120, 6144]
    del kw, Wkv

    # scales for all rows: [rows, 8] e8m0 (~3 GB) -- fetch only the needed rows, chunked
    table = torch.empty(len(need), HEAD_DIM, dtype=torch.bfloat16)   # needed rows only, in `need` order
    w0, s0 = base + W["data_offsets"][0], base + S["data_offsets"][0]
    for a in range(0, n_rows, args.chunk_rows):
        b = min(n_rows, a + args.chunk_rows)
        sel = need[(need >= a) & (need < b)]
        if len(sel) == 0:
            continue
        wbuf = http_range(w0 + a * HEAD_DIM, w0 + b * HEAD_DIM)
        sbuf = http_range(s0 + a * 8, s0 + b * 8)
        wv = np.frombuffer(wbuf, np.uint8).reshape(b - a, HEAD_DIM)[sel - a]
        sv = np.frombuffer(sbuf, np.uint8).reshape(b - a, 8)[sel - a]
        vals = fp8(wv.tobytes(), (len(sel), HEAD_DIM)).view(len(sel), 8, 32) * e8m0(sv.tobytes(), (len(sel), 8))[..., None]
        pos = np.searchsorted(need, sel)
        table[torch.from_numpy(pos)] = vals.view(len(sel), HEAD_DIM).to(torch.bfloat16)
        print(f"  rows {a / 1e6:.0f}M-{b / 1e6:.0f}M: {len(sel)} needed ({time.time() - t0:.0f}s)", flush=True)

    # 3. value per token
    idx = torch.from_numpy(np.searchsorted(need, R))       # [T, 24] -> position in `table`
    V = torch.empty(T, DIM)
    for i in range(0, T, 8192):
        X = table[idx[i:i + 8192]].reshape(-1, NCOL * HEAD_DIM).float()   # concat order = official flatten(-2)
        V[i:i + len(X)] = X @ Wv.T
    print(f"values: mean norm {V.norm(dim=1).mean():.3f} ({time.time() - t0:.0f}s)", flush=True)

    # 4. P on 80% train sample, retained energy on held-out 20%
    perm = torch.randperm(T, generator=torch.Generator().manual_seed(0))
    tr, te = V[perm[: int(0.8 * T)]], V[perm[int(0.8 * T):]]
    C2 = tr.T @ tr / len(tr)
    evals, evecs = torch.linalg.eigh(C2.double())
    order = torch.argsort(evals, descending=True)
    evecs = evecs[:, order].float()
    res = {"tokens": T, "distinct_rows": int(len(need)), "train_tokens": len(tr), "heldout_tokens": len(te)}
    tot = (te ** 2).sum()
    for d in (64, 128, 256, 512, 1024, 2048):
        Pd = evecs[:, :d]
        res[f"retained_d{d}"] = float(((te @ Pd) ** 2).sum() / tot)
        res[f"train_retained_d{d}"] = float(((tr @ Pd) ** 2).sum() / (tr ** 2).sum())
    print(json.dumps(res, indent=1), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out + ".json", "w"), indent=1)
    np.save(args.out + "_P1024.npy", evecs[:, :1024].numpy().astype(np.float32))  # P for pass 2 (train-only fit)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
