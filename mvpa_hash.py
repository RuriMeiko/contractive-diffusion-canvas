"""MVP-A step 1: how many DeepSeek-V4.1 Engram layer-1 rows does a corpus actually touch?

Re-implements the official hashing (inference/engram.py of DeepSeek-V4.1-Flash-1017) in numpy,
cross-checked against the model config (compressed vocab size, total table rows), streams a
~30M-token multilingual/STEM corpus plus benchmarks, and records unique rows touched (a 384M-bit
map) as a growth curve, separately for train and benchmark text.

  python mvpa_hash.py --tokens-per-source 10000000 --out results_mvpa_hash.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from sympy import isprime

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
CFG = dict(layer_ids=(1, 14), max_ngram=4, vocab_size=16_000_000, n_heads=8, pad_id=2,
           compressed_vocab=99092, layer1_rows=384_006_168)
ROW_BYTES = 256 + 8  # fp8 row + 8 e8m0 block scales


def find_next_prime(start, seen):
    c = start + 1
    while not isprime(c) or c in seen:
        c += 1
    return c


def layer_primes():
    """primes[layer][ngram-2][head], drawn in order across layers exactly like EngramLayout."""
    out, seen = [], set()
    for _ in CFG["layer_ids"]:
        per = []
        for _ in range(CFG["max_ngram"] - 1):
            sizes, cur = [], CFG["vocab_size"] - 1
            for _ in range(CFG["n_heads"]):
                cur = find_next_prime(cur, seen)
                seen.add(cur)
                sizes.append(cur)
            per.append(sizes)
        out.append(per)
    return out


def compressed_map(tok):
    from tokenizers import Regex, normalizers
    sentinel = ""
    norm = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(), normalizers.Replace(sentinel, " ")])
    backend = tok.backend_tokenizer
    key_to_new, lookup = {}, np.zeros(len(tok), np.int64)
    for i in range(len(tok)):
        text = backend.decode([i], skip_special_tokens=False)
        if "�" in text:
            key = backend.id_to_token(i)
        else:
            n = norm.normalize_str(text)
            key = n if n else text
        lookup[i] = key_to_new.setdefault(key, len(key_to_new))
    return lookup, len(key_to_new)


class Layer1Hasher:
    def __init__(self, tok):
        self.map, V = compressed_map(tok)
        assert V == CFG["compressed_vocab"], (V, CFG["compressed_vocab"])
        primes = layer_primes()[0]  # layer 1 = first engram layer
        flat = [p for per in primes for p in per]
        assert sum(flat) == CFG["layer1_rows"], (sum(flat), CFG["layer1_rows"])
        self.primes = np.array(primes, np.int64)            # [3, 8]
        self.offsets = np.cumsum([0, *flat[:-1]]).astype(np.int64).reshape(3, 8)
        bound = max(1, (np.iinfo(np.int64).max // V) // 2)
        g = np.random.default_rng(10007 * CFG["layer_ids"][0])
        self.mult = g.integers(0, bound, size=(CFG["max_ngram"],), dtype=np.int64) * 2 + 1
        self.pad = self.map[CFG["pad_id"]]

    def rows(self, ids: np.ndarray) -> np.ndarray:
        """ids [L] -> table rows [L, 24] (2-gram heads, 3-gram heads, 4-gram heads)."""
        c = self.map[ids]
        L = len(c)
        out = []
        rolling = c * self.mult[0]
        for i in range(1, CFG["max_ngram"]):
            prev = np.full(L, self.pad, np.int64)
            prev[i:] = c[:-i] if i < L else prev[i:]
            rolling = np.bitwise_xor(rolling, prev * self.mult[i])
            out.append(rolling[:, None] % self.primes[i - 1][None, :] + self.offsets[i - 1][None, :])
        return np.concatenate(out, 1)


SOURCES = {  # name: (dataset, config, split, text_fn)
    "wiki_en": ("wikimedia/wikipedia", "20231101.en", "train", lambda r: r["text"]),
    "wiki_vi": ("wikimedia/wikipedia", "20231101.vi", "train", lambda r: r["text"]),
    "math": ("open-web-math/open-web-math", None, "train", lambda r: r["text"]),
}
STEM = {"abstract_algebra", "anatomy", "astronomy", "college_biology", "college_chemistry",
        "college_computer_science", "college_mathematics", "college_physics", "computer_security",
        "conceptual_physics", "electrical_engineering", "elementary_mathematics", "high_school_biology",
        "high_school_chemistry", "high_school_computer_science", "high_school_mathematics",
        "high_school_physics", "high_school_statistics", "machine_learning"}
BENCH = {
    "mmlu_stem": ("cais/mmlu", "all", "test",
                  lambda r: (r["question"] + "\n" + "\n".join(r["choices"])) if r["subject"] in STEM else None),
    "belebele_vi": ("facebook/belebele", "vie_Latn", "test",
                    lambda r: "\n".join([r["flores_passage"], r["question"], r["mc_answer1"], r["mc_answer2"],
                                         r["mc_answer3"], r["mc_answer4"]])),
    "gsm8k": ("openai/gsm8k", "main", "test", lambda r: r["question"] + "\n" + r["answer"]),
}


def stream(spec, budget=None):
    from datasets import load_dataset
    name, cfg, split, fn = spec
    ds = load_dataset(name, cfg, split=split, streaming=True)
    for r in ds:
        t = fn(r)
        if t:
            yield t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens-per-source", type=int, default=10_000_000)
    ap.add_argument("--out", default="results_mvpa_hash.json")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(REPO)
    H = Layer1Hasher(tok)
    print(f"hasher ready ({time.time() - t0:.0f}s): compressed vocab and 384,006,168 rows verified", flush=True)
    N = CFG["layer1_rows"]
    train_map = np.zeros(N, bool)
    curve, res = [], {"sources": {}, "bench": {}}
    total = 0
    milestones = [1e6, 3e6, 10e6, 20e6, 30e6, 50e6, 100e6]
    for name, spec in SOURCES.items():
        n_tok, n_doc, src_map = 0, 0, np.zeros(N, bool)
        for text in stream(spec):
            ids = np.array(tok(text, add_special_tokens=False)["input_ids"], np.int64)
            if len(ids) == 0:
                continue
            ids = ids[: args.tokens_per_source - n_tok]
            r = H.rows(ids).ravel()
            train_map[r] = True
            src_map[r] = True
            n_tok += len(ids)
            n_doc += 1
            total += len(ids)
            while milestones and total >= milestones[0]:
                u = int(train_map.sum())
                curve.append({"tokens": int(milestones.pop(0)), "unique_rows": u, "gb": u * ROW_BYTES / 1e9})
                print(f"  {curve[-1]}", flush=True)
            if n_tok >= args.tokens_per_source:
                break
        u = int(src_map.sum())
        res["sources"][name] = {"tokens": n_tok, "docs": n_doc, "unique_rows": u, "gb": u * ROW_BYTES / 1e9}
        print(f"{name}: {res['sources'][name]}  ({time.time() - t0:.0f}s)", flush=True)
    u_train = int(train_map.sum())
    res["train_total"] = {"tokens": total, "unique_rows": u_train, "gb": u_train * ROW_BYTES / 1e9,
                          "frac_of_table": u_train / N}
    res["curve"] = curve
    all_map = train_map.copy()
    for name, spec in BENCH.items():
        n_tok, bmap = 0, np.zeros(N, bool)
        for text in stream(spec):
            ids = np.array(tok(text, add_special_tokens=False)["input_ids"], np.int64)
            if len(ids):
                r = H.rows(ids).ravel()
                bmap[r] = True
                n_tok += len(ids)
        all_map |= bmap
        ub, new = int(bmap.sum()), int((bmap & ~train_map).sum())
        res["bench"][name] = {"tokens": n_tok, "unique_rows": ub, "rows_not_in_train": new,
                              "frac_new": new / max(ub, 1)}
        print(f"{name}: {res['bench'][name]}", flush=True)
    ua = int(all_map.sum())
    res["slice_total"] = {"unique_rows": ua, "gb_fp8_raw": ua * ROW_BYTES / 1e9,
                          "gb_projected_d256_fp8": ua * ROW_BYTES / 1e9}
    json.dump(res, open(args.out, "w"), indent=1)
    np.save("pools/mvpa_rows_needed.npy", np.flatnonzero(all_map).astype(np.int64))
    print(json.dumps(res["train_total"]), json.dumps(res["slice_total"]), f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
