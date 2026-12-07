"""MVP-A pass 2: per-Qwen-token Engram vectors [N, 1024] in FP8 (+ per-token fp16 scale) on /tmp.

vector_t = sum_h M_h . row_{t,h}   with  M_h = P^T . W_v[:, 256h:256(h+1)]   (P: train-only, 5120 x 1024)

The fp8 table rows of shard 47 are streamed once per pass (sequential HTTP range reads, next chunk
prefetched while the GPUs work). Token chunks of ~6M live as fp16 accumulators on the GPUs
(one chunk per GPU per pass), so the 61 GB fp16 total never exists anywhere.

  python mvpa_stream.py --data /tmp/mvpa --P /kaggle/input/loopdiff-mvpa-pca/mvpa_pca_P1024.npy
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from mvpa_pca import HEAD_DIM, HC, DIM, NCOL, e8m0, fp8, header, http_range

FP8_MAX = 448.0
SUB = 400_000  # (token, head) entries processed per GPU step


def load_wv():
    h, base = header()
    KW, KS = h["layers.1.engram.wkv.weight"], h["layers.1.engram.wkv.scale"]
    kw = fp8(http_range(base + KW["data_offsets"][0], base + KW["data_offsets"][1]), KW["shape"])
    ks = e8m0(http_range(base + KS["data_offsets"][0], base + KS["data_offsets"][1]), KS["shape"])
    Wv = (kw * ks.repeat_interleave(32, 0).repeat_interleave(32, 1))[HC * DIM:].contiguous()  # [5120, 6144]
    return h, base, Wv


def head_mats(Wv, P):
    """M[h] = P^T Wv[:, h-th 256 cols]  -> [24, d, 256]"""
    return torch.stack([P.T @ Wv[:, i * HEAD_DIM:(i + 1) * HEAD_DIM] for i in range(NCOL)])


def stream_vectors(rows_all: np.ndarray, M: torch.Tensor, h, base, chunk_rows=4_000_000,
                   tokens_per_gpu=6_000_000, devices=None, skip_empty=True, log=print, out_q=None, out_s=None):
    """rows_all [N, 24] int -> (fp8 bytes [N, d] uint8, scale [N] fp16); pass memmaps for big N."""
    devices = devices or ([f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"])
    N, d = len(rows_all), M.shape[1]
    W, S = h["layers.1.engram.embed.weight"], h["layers.1.engram.embed.scale"]
    n_rows = W["shape"][0]
    w0, s0 = base + W["data_offsets"][0], base + S["data_offsets"][0]
    out_q = np.empty((N, d), np.uint8) if out_q is None else out_q
    out_s = np.empty(N, np.float16) if out_s is None else out_s
    Ms = {dev: M.to(dev, torch.float16) for dev in devices}
    tok_chunks = [(a, min(N, a + tokens_per_gpu)) for a in range(0, N, tokens_per_gpu)]
    t0 = time.time()
    for p0 in range(0, len(tok_chunks), len(devices)):
        group = list(zip(devices, tok_chunks[p0:p0 + len(devices)]))
        prep = {}
        for dev, (a, b) in group:   # sort this chunk's (token, head) entries by table row
            flat = rows_all[a:b].reshape(-1).astype(np.int64)
            order = np.argsort(flat, kind="stable")
            prep[dev] = (a, b, flat[order], order, torch.zeros(b - a, d, dtype=torch.float16, device=dev))
        needed = np.unique(np.concatenate([np.unique(v[2]) for v in prep.values()])) if skip_empty else None
        starts = [r for r in range(0, n_rows, chunk_rows)
                  if not skip_empty or (np.searchsorted(needed, r) < np.searchsorted(needed, min(n_rows, r + chunk_rows)))]

        def fetch(r):
            e = min(n_rows, r + chunk_rows)
            return r, e, http_range(w0 + r * HEAD_DIM, w0 + e * HEAD_DIM), http_range(s0 + r * 8, s0 + e * 8)

        with ThreadPoolExecutor(2) as ex:
            futs = [ex.submit(fetch, starts[0])] if starts else []
            for k in range(len(starts)):
                r, e, wbuf, sbuf = futs[k].result()
                if k + 1 < len(starts):
                    futs.append(ex.submit(fetch, starts[k + 1]))
                wtab = np.frombuffer(wbuf, np.uint8).reshape(e - r, HEAD_DIM)
                stab = np.frombuffer(sbuf, np.uint8).reshape(e - r, 8)
                for dev, (a, b, srt, order, acc) in prep.items():
                    lo, hi = np.searchsorted(srt, [r, e])
                    if hi == lo:
                        continue
                    for s0_ in range(lo, hi, SUB):          # bounded temporaries (T4: 14.5 GiB usable)
                        s1_ = min(hi, s0_ + SUB)
                        rel = srt[s0_:s1_] - r
                        ent = order[s0_:s1_]
                        tok = torch.from_numpy(ent // NCOL).to(dev)
                        head = torch.from_numpy(ent % NCOL).to(dev)
                        vals = torch.from_numpy(wtab[rel]).to(dev).view(torch.float8_e4m3fn).float()
                        sc = torch.pow(2.0, torch.from_numpy(stab[rel]).to(dev).float() - 127.0)
                        vals = (vals.view(-1, 8, 32) * sc[..., None]).view(-1, HEAD_DIM).half()
                        for hh in torch.unique(head).tolist():
                            m = head == hh
                            acc.index_add_(0, tok[m], vals[m] @ Ms[dev][hh].T)
                        del vals, sc, tok, head
                if k % 10 == 0:
                    log(f"  pass {p0 // len(devices) + 1}: table rows {e / 1e6:.0f}M/{n_rows / 1e6:.0f}M ({time.time() - t0:.0f}s)")
        for dev, (a, b, _, _, acc) in prep.items():
            x = acc.float()
            scale = (x.abs().amax(1, keepdim=True) / FP8_MAX).clamp_min(1e-12)
            q = (x / scale).to(torch.float8_e4m3fn)
            out_q[a:b] = q.view(torch.uint8).cpu().numpy()
            out_s[a:b] = scale.squeeze(1).half().cpu().numpy()
            del acc, x, q
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return out_q, out_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/mvpa")
    ap.add_argument("--P", default="/kaggle/input/loopdiff-mvpa-pca/mvpa_pca_P1024.npy")
    ap.add_argument("--chunk-rows", type=int, default=4_000_000)
    ap.add_argument("--tokens-per-gpu", type=int, default=4_500_000)
    args = ap.parse_args()
    t0 = time.time()
    sets = sorted(f[:-9] for f in glob.glob(f"{args.data}/*_rows.npy"))
    sizes = [np.load(s + "_rows.npy", mmap_mode="r").shape[0] for s in sets]
    rows_all = np.concatenate([np.load(s + "_rows.npy") for s in sets])
    offsets = np.cumsum([0] + sizes).tolist()
    print(f"{len(rows_all):,} tokens over {len(sets)} sets", flush=True)
    h, base, Wv = load_wv()
    P = torch.from_numpy(np.load(args.P)).float()           # [5120, 1024], fit on train only
    M = head_mats(Wv, P)
    oq = np.lib.format.open_memmap(f"{args.data}/engram_e8.npy", mode="w+", dtype=np.uint8, shape=(len(rows_all), M.shape[1]))
    os_ = np.lib.format.open_memmap(f"{args.data}/engram_scale.npy", mode="w+", dtype=np.float16, shape=(len(rows_all),))
    q, s = stream_vectors(rows_all, M, h, base, args.chunk_rows, args.tokens_per_gpu,
                          log=lambda m: print(m, flush=True), out_q=oq, out_s=os_)
    oq.flush(); os_.flush()
    json.dump({"sets": [os.path.basename(x) for x in sets], "offsets": offsets, "d": int(M.shape[1])},
              open(f"{args.data}/engram_index.json", "w"))
    print(f"wrote {q.nbytes / 1e9:.1f} GB in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
