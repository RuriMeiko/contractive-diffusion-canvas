"""Automated benchmark suite for QwenTextCanvas across (T, K) configurations.

Evaluates:
  1. GSM8K Math Exact Match (held-out `gsm8k_test.jsonl`)
  2. MBPP Python Full Generation Pass@1 (sandboxed subprocess unit-test execution)
  3. MBPP Code Clamp & Inpaint Pass@1 (clamped `def ...:` header + clamped final `return ...` line)
  4. JSON Schema Clamp & Inpaint Validity % (clamped JSON keys/braces)
  5. Qualitative live `[MASK] -> text` sharpening showcase (VI chat, EN Q&A, math, Python FIM, JSON)

  python eval_text_canvas.py --ckpt ckpt/text_canvas_main --data-dir data_cache/text_canvas_mix \
      --ts 1,2,4,8 --ks 0,1,4,8 --out ckpt/text_canvas_main_eval.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

import torch

from data_text_canvas import extract_gsm8k_num, format_chatml
from text_canvas import (
    decode_canvas_tokens,
    load_text_canvas,
    parse_inpaint_template,
)


def _norm_num(s: str | None) -> str | None:
    if s is None:
        return None
    s = s.replace(",", "").strip().rstrip(".")
    try:
        v = float(s)
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.4f}".rstrip("0").rstrip(".")
    except ValueError:
        return s


def _run_python_tests(code: str, test_imports: list[str], test_list: list[str], timeout: float = 3.0) -> tuple[bool, bool]:
    """Return (syntax_ok, passed_all_tests) in an isolated Python subprocess."""
    code = re.sub(r"^```(?:python|py)?\s*\n?", "", code.strip(), flags=re.I)
    code = re.sub(r"\n?```\s*$", "", code.strip())
    try:
        compile(code, "<canvas>", "exec")
        syntax_ok = True
    except SyntaxError:
        return False, False

    script_parts = list(test_imports) + [code] + list(test_list)
    script = "\n".join(script_parts)
    try:
        r = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return syntax_ok, (r.returncode == 0)
    except Exception:
        return syntax_ok, False


def _batch_prompts(prompts: list[str], tok, pad_id: int, eos_id: int, max_prompt_len: int, dev: torch.device):
    p_list = []
    for pr in prompts:
        ids = tok.encode(pr, add_special_tokens=False)
        if len(ids) > max_prompt_len:
            ids = ids[-max_prompt_len:]
        p_list.append(ids if ids else [eos_id])
    B = len(p_list)
    P = max(len(x) for x in p_list)
    p_ids = torch.full((B, P), pad_id, dtype=torch.long)
    p_val = torch.zeros((B, P), dtype=torch.bool)
    for i, ids in enumerate(p_list):
        lp = len(ids)
        p_ids[i, P - lp :] = torch.tensor(ids, dtype=torch.long)
        p_val[i, P - lp :] = True
    return p_ids.to(dev), p_val.to(dev)


def _prepare_mbpp_inpaint_cases(mbpp_rows: list[dict], tok, canvas_len: int, mask_id: int, eos_id: int) -> list[dict]:
    cases = []
    for row in mbpp_rows:
        code = row["code"]
        lines = code.splitlines()
        def_idx = next((i for i, ln in enumerate(lines) if ln.strip().startswith("def ") and ln.strip().endswith(":")), None)
        ret_idx = None
        for i in range(len(lines) - 1, -1, -1):
            if lines[i].lstrip().startswith("return "):
                ret_idx = i
                break
        if def_idx is None or ret_idx is None or ret_idx <= def_idx + 1:
            continue
        prefix = "\n".join(lines[: def_idx + 1]) + "\n"
        body = "\n".join(lines[def_idx + 1 : ret_idx]) + "\n"
        suffix = "\n".join(lines[ret_idx:])

        pre_ids = tok.encode(prefix, add_special_tokens=False)
        body_ids = tok.encode(body, add_special_tokens=False)
        suf_ids = tok.encode(suffix, add_special_tokens=False)
        if len(body_ids) < 4 or len(pre_ids) + len(body_ids) + len(suf_ids) + 1 > canvas_len:
            continue

        ids = pre_ids + [mask_id] * len(body_ids) + suf_ids
        clamped = [True] * len(pre_ids) + [False] * len(body_ids) + [True] * len(suf_ids)
        while len(ids) < canvas_len:
            ids.append(eos_id)
            clamped.append(True)
        cases.append({
            **row,
            "init_canvas": ids,
            "clamp_mask": clamped,
            "n_masked_body": len(body_ids),
        })
    return cases


def _build_json_inpaint_prompts(n: int = 50) -> list[dict]:
    items = [
        ("memory leak in worker pool", "src/worker/pool.py"),
        ("broken UTF-8 decoding in CSV importer", "src/io/csv_reader.py"),
        ("stale JWT token accepted after logout", "src/auth/jwt_guard.py"),
        ("slow SQL query missing index on user_id", "src/db/queries.py"),
        ("unhandled division by zero in metric aggregator", "src/metrics/agg.py"),
        ("crash when config file is missing optional key", "src/config/loader.py"),
        ("duplicate webhook delivery on retry", "src/hooks/dispatcher.py"),
        ("incorrect timezone conversion in report export", "src/reports/export.py"),
        ("deadlock in cache eviction lock", "src/cache/lru.py"),
        ("truncated response body on large upload", "src/http/uploader.py"),
    ]
    rows = []
    for i in range(n):
        bug, path = items[i % len(items)]
        if i % 2 == 0:
            user = f"Create a compact JSON action plan with keys plan, tool, and target to address: {bug} in {path}."
        else:
            user = f"Trả về JSON gọn với các khóa plan, tool, target để sửa lỗi {bug} tại {path}."
        rows.append({
            "prompt": format_chatml(user),
            "template": '{"plan": "<MASK:12>", "tool": "<MASK:3>", "target": "<MASK:7>"}',
        })
    return rows


@torch.no_grad()
def evaluate_config(
    model, tok, gsm8k_rows, mbpp_rows, mbpp_inpaint_cases, json_cases,
    T: int, K: int, canvas_len: int, bs: int, dev: torch.device, use_amp: bool, amp_dtype: torch.dtype,
    decode_mode: str = "global_sc", block_size: int = 16, steps_per_block: int = 8,
) -> dict:
    t0 = time.time()
    gen_kw = dict(decode_mode=decode_mode, block_size=block_size, steps_per_block=steps_per_block)

    # 1. GSM8K
    gsm_ok = 0
    for i0 in range(0, len(gsm8k_rows), bs):
        batch = gsm8k_rows[i0 : i0 + bs]
        p_ids, p_val = _batch_prompts([r["prompt"] for r in batch], tok, model.pad_token_id, model.eos_token_id, 256, dev)
        canv, _ = model.generate_from_canvas(
            p_ids, p_val, canvas_len=canvas_len, T=T, K=K, use_amp=use_amp, amp_dtype=amp_dtype, **gen_kw
        )
        for b, r in enumerate(batch):
            txt = decode_canvas_tokens(canv[b].tolist(), tok, model.mask_token_id, model.eos_token_id)
            pred_num = _norm_num(extract_gsm8k_num(txt))
            gold_num = _norm_num(r["answer_num"])
            if pred_num is not None and pred_num == gold_num:
                gsm_ok += 1

    # 2. MBPP full generation
    mbpp_syn, mbpp_pass = 0, 0
    for i0 in range(0, len(mbpp_rows), bs):
        batch = mbpp_rows[i0 : i0 + bs]
        p_ids, p_val = _batch_prompts([r["prompt"] for r in batch], tok, model.pad_token_id, model.eos_token_id, 256, dev)
        canv, _ = model.generate_from_canvas(
            p_ids, p_val, canvas_len=canvas_len, T=T, K=K, use_amp=use_amp, amp_dtype=amp_dtype, **gen_kw
        )
        for b, r in enumerate(batch):
            txt = decode_canvas_tokens(canv[b].tolist(), tok, model.mask_token_id, model.eos_token_id)
            syn, ok = _run_python_tests(txt, r["test_imports"], r["test_list"])
            mbpp_syn += int(syn)
            mbpp_pass += int(ok)

    # 3. MBPP Clamp & Inpaint (FIM)
    inp_syn, inp_pass = 0, 0
    for i0 in range(0, len(mbpp_inpaint_cases), bs):
        batch = mbpp_inpaint_cases[i0 : i0 + bs]
        p_ids, p_val = _batch_prompts([r["prompt"] for r in batch], tok, model.pad_token_id, model.eos_token_id, 256, dev)
        init_c = torch.tensor([r["init_canvas"] for r in batch], dtype=torch.long, device=dev)
        cl_m = torch.tensor([r["clamp_mask"] for r in batch], dtype=torch.bool, device=dev)
        canv, _ = model.generate_from_canvas(
            p_ids, p_val, canvas_len=canvas_len, T=T, K=K, init_canvas=init_c, clamp_mask=cl_m,
            use_amp=use_amp, amp_dtype=amp_dtype, **gen_kw,
        )
        for b, r in enumerate(batch):
            txt = decode_canvas_tokens(canv[b].tolist(), tok, model.mask_token_id, model.eos_token_id)
            syn, ok = _run_python_tests(txt, r["test_imports"], r["test_list"])
            inp_syn += int(syn)
            inp_pass += int(ok)

    # 4. JSON Schema Clamp & Inpaint
    json_valid, json_complete = 0, 0
    for i0 in range(0, len(json_cases), bs):
        batch = json_cases[i0 : i0 + bs]
        p_ids, p_val = _batch_prompts([r["prompt"] for r in batch], tok, model.pad_token_id, model.eos_token_id, 256, dev)
        inits, cls = [], []
        for r in batch:
            ic, cm = parse_inpaint_template(r["template"], tok, canvas_len, model.mask_token_id, model.eos_token_id)
            inits.append(ic)
            cls.append(cm)
        canv, _ = model.generate_from_canvas(
            p_ids, p_val, canvas_len=canvas_len, T=T, K=K,
            init_canvas=torch.cat(inits, dim=0).to(dev),
            clamp_mask=torch.cat(cls, dim=0).to(dev),
            use_amp=use_amp, amp_dtype=amp_dtype, **gen_kw,
        )
        for b in range(len(batch)):
            txt = decode_canvas_tokens(canv[b].tolist(), tok, model.mask_token_id, model.eos_token_id)
            try:
                obj = json.loads(txt)
                if isinstance(obj, dict):
                    json_valid += 1
                    if all(isinstance(obj.get(k), str) and len(obj[k].strip()) > 0 for k in ("plan", "tool", "target")):
                        json_complete += 1
            except Exception:
                pass

    return {
        "decode_mode": decode_mode,
        "T": T,
        "K": K,
        "block_size": block_size,
        "steps_per_block": steps_per_block,
        "gsm8k_em": gsm_ok / max(len(gsm8k_rows), 1),
        "gsm8k_n": len(gsm8k_rows),
        "mbpp_pass1": mbpp_pass / max(len(mbpp_rows), 1),
        "mbpp_syntax": mbpp_syn / max(len(mbpp_rows), 1),
        "mbpp_n": len(mbpp_rows),
        "mbpp_inpaint_pass1": inp_pass / max(len(mbpp_inpaint_cases), 1),
        "mbpp_inpaint_syntax": inp_syn / max(len(mbpp_inpaint_cases), 1),
        "mbpp_inpaint_n": len(mbpp_inpaint_cases),
        "json_inpaint_valid": json_valid / max(len(json_cases), 1),
        "json_inpaint_complete": json_complete / max(len(json_cases), 1),
        "elapsed_s": round(time.time() - t0, 1),
    }


@torch.no_grad()
def collect_showcases(
    model, tok, gsm8k_rows, mbpp_inpaint_cases, canvas_len: int, dev, use_amp, amp_dtype,
    decode_mode: str = "block_resc", block_size: int = 16, steps_per_block: int = 8,
) -> list[dict]:
    demos = [
        ("vi_chat", "Giải thích ngắn gọn trí tuệ nhân tạo (AI) là gì bằng tiếng Việt.", None),
        ("en_chat", "Explain in two clear sentences why diffusion language models can edit text in parallel.", None),
        ("gsm8k", gsm8k_rows[0]["prompt"], None) if gsm8k_rows else None,
        (
            "json_inpaint",
            "Create a compact JSON action plan with keys plan, tool, and target to address: stale cache entry in src/cache/lru.py.",
            '{"plan": "<MASK:12>", "tool": "<MASK:3>", "target": "<MASK:7>"}',
        ),
    ]
    gen_kw = dict(decode_mode=decode_mode, block_size=block_size, steps_per_block=steps_per_block)
    out = []
    for item in demos:
        if item is None:
            continue
        name, raw_p, tmpl = item
        pr = raw_p if "<|im_start|>" in raw_p else format_chatml(raw_p)
        p_ids, p_val = _batch_prompts([pr], tok, model.pad_token_id, model.eos_token_id, 256, dev)
        ic, cm = (None, None)
        if tmpl:
            ic, cm = parse_inpaint_template(tmpl, tok, canvas_len, model.mask_token_id, model.eos_token_id)
        canv, frames = model.generate_from_canvas(
            p_ids, p_val, canvas_len=canvas_len, T=32, K=4, init_canvas=ic, clamp_mask=cm,
            return_frames=True, use_amp=use_amp, amp_dtype=amp_dtype, **gen_kw,
        )
        out.append({
            "name": name,
            "decode_mode": decode_mode,
            "prompt": raw_p,
            "template": tmpl,
            "frames": [
                decode_canvas_tokens(fr[0].tolist(), tok, model.mask_token_id, model.eos_token_id, keep_masks=True)
                for fr in frames
            ],
            "final": decode_canvas_tokens(canv[0].tolist(), tok, model.mask_token_id, model.eos_token_id, keep_masks=False),
        })

    if mbpp_inpaint_cases:
        c = mbpp_inpaint_cases[0]
        p_ids, p_val = _batch_prompts([c["prompt"]], tok, model.pad_token_id, model.eos_token_id, 256, dev)
        ic = torch.tensor([c["init_canvas"]], dtype=torch.long, device=dev)
        cm = torch.tensor([c["clamp_mask"]], dtype=torch.bool, device=dev)
        canv, frames = model.generate_from_canvas(
            p_ids, p_val, canvas_len=canvas_len, T=32, K=4, init_canvas=ic, clamp_mask=cm,
            return_frames=True, use_amp=use_amp, amp_dtype=amp_dtype, **gen_kw,
        )
        final_code = decode_canvas_tokens(canv[0].tolist(), tok, model.mask_token_id, model.eos_token_id, keep_masks=False)
        syn, passed = _run_python_tests(final_code, c["test_imports"], c["test_list"])
        out.append({
            "name": "mbpp_inpaint",
            "decode_mode": decode_mode,
            "task_id": c["task_id"],
            "prompt": c["prompt"],
            "frames": [
                decode_canvas_tokens(fr[0].tolist(), tok, model.mask_token_id, model.eos_token_id, keep_masks=True)
                for fr in frames
            ],
            "final": final_code,
            "syntax_ok": syn,
            "passed": passed,
        })
    return out


def main():
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="data_cache/text_canvas_mix")
    ap.add_argument("--ts", default="1,2,4,8")
    ap.add_argument("--ks", default="0,1,4,8")
    ap.add_argument("--decode-modes", default="global_sc", help="Comma-separated: global_sc,block_sc,block_resc")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--steps-per-block", type=int, default=8)
    ap.add_argument("--max-gsm8k", type=int, default=100)
    ap.add_argument("--max-mbpp", type=int, default=100)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    model, meta, amp_dtype, use_amp = load_text_canvas(a.ckpt, dev)
    tok = AutoTokenizer.from_pretrained(meta.get("model_name", "Qwen/Qwen3-0.6B"))
    canvas_len = meta.get("canvas_len", 128)

    gsm8k_rows = [json.loads(l) for l in open(os.path.join(a.data_dir, "gsm8k_test.jsonl"), encoding="utf-8")][: a.max_gsm8k]
    mbpp_rows = [json.loads(l) for l in open(os.path.join(a.data_dir, "mbpp_test.jsonl"), encoding="utf-8")][: a.max_mbpp]
    mbpp_inpaint = _prepare_mbpp_inpaint_cases(mbpp_rows, tok, canvas_len, model.mask_token_id, model.eos_token_id)
    json_cases = _build_json_inpaint_prompts(50)
    print(f"Benchmarks: gsm8k={len(gsm8k_rows)}, mbpp={len(mbpp_rows)}, mbpp_inpaint={len(mbpp_inpaint)}, json={len(json_cases)}", flush=True)

    modes = [m.strip() for m in a.decode_modes.split(",") if m.strip()]
    ts = [int(x) for x in a.ts.split(",")]
    ks = [int(x) for x in a.ks.split(",")]
    grid = {}
    for mode in modes:
        mode_ts = ts if mode == "global_sc" else [a.steps_per_block]
        for T in mode_ts:
            for K in ks:
                key = f"{mode}_T{T}_K{K}" if len(modes) > 1 or mode != "global_sc" else f"T{T}_K{K}"
                r = evaluate_config(
                    model, tok, gsm8k_rows, mbpp_rows, mbpp_inpaint, json_cases,
                    T=T, K=K, canvas_len=canvas_len, bs=a.bs, dev=dev, use_amp=use_amp, amp_dtype=amp_dtype,
                    decode_mode=mode, block_size=a.block_size, steps_per_block=a.steps_per_block,
                )
                grid[key] = r
                print(
                    f"{key:22s} | gsm8k={r['gsm8k_em']*100:5.1f}% | mbpp={r['mbpp_pass1']*100:5.1f}% (syn {r['mbpp_syntax']*100:4.1f}%) "
                    f"| inpaint={r['mbpp_inpaint_pass1']*100:5.1f}% (syn {r['mbpp_inpaint_syntax']*100:4.1f}%) "
                    f"| json={r['json_inpaint_valid']*100:5.1f}%/{r['json_inpaint_complete']*100:5.1f}% ({r['elapsed_s']}s)",
                    flush=True,
                )

    sc_mode = "block_resc" if "block_resc" in modes else modes[-1]
    showcases = collect_showcases(
        model, tok, gsm8k_rows, mbpp_inpaint, canvas_len, dev, use_amp, amp_dtype,
        decode_mode=sc_mode, block_size=a.block_size, steps_per_block=a.steps_per_block,
    )
    out_path = a.out or (a.ckpt + "_eval.json")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump({"meta": meta, "grid": grid, "showcases": showcases}, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
