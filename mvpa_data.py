"""MVP-A data: Qwen3-0.6B token stream + strictly causal DeepSeek-V4.1 Engram rows per Qwen token.

For a Qwen token ending at character c, the DeepSeek tokenizer is re-run on text[max(0, c-W):c]
only (expanding the window if it holds < 5 tokens and does not start at 0), and the 24 layer-1
rows are hashed from the n-grams ending at the last token of that prefix. The rows are therefore a
function of text[:c] alone: neither future characters nor future tokenization boundaries can leak
(this is what test_mvpa_causal.py checks by appending random suffixes).

Outputs (numpy, under --out-dir): ids.npy int32 [N], rows.npy int32 [N, 24], docs.npy int64 offsets,
for the train corpus, held-out perplexity sets and multiple-choice benchmark prompts.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from mvpa_hash import REPO, SOURCES, Layer1Hasher, stream

QWEN = "Qwen/Qwen3-0.6B"
W = 48
_TOK = {}


def tokenizers():
    if not _TOK:
        from transformers import AutoTokenizer
        _TOK["qwen"] = AutoTokenizer.from_pretrained(QWEN)
        _TOK["ds"] = AutoTokenizer.from_pretrained(REPO)
        _TOK["hasher"] = Layer1Hasher(_TOK["ds"])
    return _TOK


BOUNDARY = set(" \t\n\r.,;:!?()[]{}\"'。，、；：！？")
MAX_BACK = 512


def window_start(text: str, c: int, back: int) -> int:
    """Start of a window ending at c, moved back to a whitespace/punctuation boundary so the first
    pre-token of the window is not cut (a cut inside one pre-token changes BPE merges)."""
    s = max(0, c - back)
    lo = max(0, c - MAX_BACK)
    while s > lo and text[s] not in BOUNDARY:
        s -= 1
    return s if s > lo or text[s] in BOUNDARY else lo  # very long boundary-free runs: accept the cut


def causal_rows(text: str, ends: list[int]) -> np.ndarray:
    """[len(ends), 24] Engram rows, each computed from text[:c] only."""
    t = tokenizers()
    H, ds = t["hasher"], t["ds"]
    windows, starts = [], []
    for c in ends:
        s = window_start(text, c, W)
        windows.append(text[s:c])
        starts.append(s)
    enc = ds(windows, add_special_tokens=False)["input_ids"]
    out = np.zeros((len(ends), 24), np.int64)
    for i, ids in enumerate(enc):
        s, c = starts[i], ends[i]
        back = W
        while len(ids) < 5 and s > 0:            # window too short to hold a full 4-gram: widen it
            back *= 4
            s = window_start(text, c, back) if back <= 8 * MAX_BACK else 0
            ids = ds(text[s:c], add_special_tokens=False)["input_ids"]
        if not ids:                               # empty prefix (cannot happen for real tokens)
            ids = [0]
        if len(ids) < 4 and s > 0:
            raise AssertionError("window expansion failed")
        # the last position's n-grams use at most the 3 previous tokens; with fewer tokens the
        # window starts at 0, so H.rows pads exactly like the official code at a sequence start
        out[i] = H.rows(np.asarray(ids[-4:], np.int64))[-1]
    return out


def encode_doc(text: str):
    t = tokenizers()
    enc = t["qwen"](text, add_special_tokens=False, return_offsets_mapping=True)
    ids = np.asarray(enc["input_ids"], np.int32)
    ends = [e for (_, e) in enc["offset_mapping"]]
    if len(ids) == 0:
        return ids, np.zeros((0, 24), np.int32)
    return ids, causal_rows(text, ends).astype(np.int32)


def _encode_many(texts):
    return [encode_doc(x) for x in texts]


def build(texts, procs, out_prefix, max_tokens=None):
    ids_all, rows_all, docs = [], [], [0]
    n = 0
    batch = [texts[i:i + 8] for i in range(0, len(texts), 8)]
    with Pool(procs) as p:
        for res in p.imap(_encode_many, batch, chunksize=4):
            for ids, rows in res:
                if max_tokens and n >= max_tokens:
                    break
                ids_all.append(ids)
                rows_all.append(rows)
                n += len(ids)
                docs.append(n)
    ids = np.concatenate(ids_all)
    rows = np.concatenate(rows_all)
    np.save(out_prefix + "_ids.npy", ids)
    np.save(out_prefix + "_rows.npy", rows)
    np.save(out_prefix + "_docs.npy", np.asarray(docs, np.int64))
    return len(ids)


def mc_prompts():
    """Zero-shot multiple choice prompts; the answer is scored from the next-token logits of A/B/C/D."""
    from mvpa_hash import STEM
    from datasets import load_dataset
    items = []
    for r in load_dataset("cais/mmlu", "all", split="test"):
        if r["subject"] in STEM:
            body = r["question"].strip() + "\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"]))
            items.append({"bench": "mmlu_stem", "text": body + "\nAnswer:", "label": int(r["answer"])})
    for r in load_dataset("facebook/belebele", "vie_Latn", split="test"):
        body = (r["flores_passage"].strip() + "\n\nCâu hỏi: " + r["question"].strip() + "\n" +
                "\n".join(f"{l}. {r[f'mc_answer{i}']}" for i, l in zip(range(1, 5), "ABCD")))
        items.append({"bench": "belebele_vi", "text": body + "\nĐáp án:", "label": int(r["correct_answer_num"]) - 1})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/tmp/mvpa")
    ap.add_argument("--train-tokens-per-source", type=int, default=10_000_000)
    ap.add_argument("--heldout-tokens-per-source", type=int, default=200_000)
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    tokenizers()
    meta = {}
    # train / held-out split by document order: held-out docs come strictly after the train docs
    for name, spec in SOURCES.items():
        tr, ho, n_tr, n_ho = [], [], 0, 0
        q = tokenizers()["qwen"]
        for text in stream(spec):
            k = len(q(text, add_special_tokens=False)["input_ids"])
            if n_tr < args.train_tokens_per_source:
                tr.append(text); n_tr += k
            elif n_ho < args.heldout_tokens_per_source:
                ho.append(text); n_ho += k
            else:
                break
        meta[name] = {"train": build(tr, args.procs, f"{args.out_dir}/train_{name}"),
                      "heldout": build(ho, args.procs, f"{args.out_dir}/heldout_{name}")}
        print(f"{name}: {meta[name]} ({time.time() - t0:.0f}s)", flush=True)
    items = mc_prompts()
    n = build([it["text"] for it in items], args.procs, f"{args.out_dir}/mc")
    json.dump([{k: v for k, v in it.items() if k != "text"} for it in items], open(f"{args.out_dir}/mc_items.json", "w"))
    meta["mc"] = {"prompts": len(items), "tokens": n}
    json.dump(meta, open(f"{args.out_dir}/meta.json", "w"), indent=1)
    print(json.dumps(meta), f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
