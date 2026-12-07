"""Execution-based Pass@1 code evaluation for InlineCanvasV2 checkpoints (HumanEval / MBPP)."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

import torch

from inline_canvas import _backbone_dtype
from inline_canvas_v2 import QwenWithInlineCanvasV2
from train_inline_agent import format_chatml_prompt


def extract_python_code(gen_text: str, prompt: str, entry_point: str) -> str:
    """Extract runnable Python solution from raw model output (handling <think> and fenced blocks)."""
    txt = re.sub(r"<think>.*?</think>", "", gen_text, flags=re.S).strip()
    m = re.search(r"```(?:python)?\s*(.*?)(?:```|$)", txt, flags=re.S)
    code = m.group(1).strip("\n") if m else txt.strip("\n")

    if entry_point and re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code, flags=re.M):
        imports = [ln for ln in prompt.splitlines() if ln.startswith(("import ", "from ")) and ln not in code]
        return ("\n".join(imports) + "\n\n" + code) if imports else code

    lines = [ln for ln in code.splitlines() if ln.strip() != "```"]
    if not lines:
        return prompt + "\n    pass\n"
    first_nonempty = next((ln for ln in lines if ln.strip()), "")
    if first_nonempty and not first_nonempty.startswith((" ", "\t")):
        lines = [("    " + ln) if ln.strip() else "" for ln in lines]
    return prompt.rstrip("\n") + "\n" + "\n".join(lines) + "\n"


def run_python_tests(prog: str, timeout: float = 3.0) -> tuple[bool, bool]:
    """Compile & execute test program in an isolated subprocess, returning (passed, syntax_ok)."""
    try:
        compile(prog, "<eval>", "exec")
        syntax_ok = True
    except SyntaxError:
        return False, False
    try:
        r = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True, timeout=timeout)
        return (r.returncode == 0), syntax_ok
    except subprocess.TimeoutExpired:
        return False, syntax_ok


def _load_problems(dataset_name: str, limit: int | None):
    from datasets import load_dataset

    if dataset_name == "humaneval":
        ds = list(load_dataset("openai/openai_humaneval", split="test"))
        items = []
        for row in ds[:limit]:
            user_msg = f"Complete the following Python function cleanly without explanation:\n```python\n{row['prompt']}\n```"
            items.append({
                "task_id": row["task_id"],
                "chat_prompt": format_chatml_prompt([("user", user_msg)]),
                "code_prompt": row["prompt"],
                "entry_point": row["entry_point"],
                "test_tail": row["test"] + f"\ncheck({row['entry_point']})\n",
            })
        return items

    ds = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))
    items = []
    for row in ds[:limit]:
        tests = "\n".join(list(row.get("test_imports") or []) + list(row["test_list"]))
        user_msg = f"Write a Python solution for this task cleanly:\n{row['prompt']}\n"
        items.append({
            "task_id": str(row["task_id"]),
            "chat_prompt": format_chatml_prompt([("user", user_msg)]),
            "code_prompt": "",
            "entry_point": "",
            "test_tail": tests,
        })
    return items


@torch.no_grad()
def evaluate_pass1(args):
    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = _backbone_dtype(dev)
    meta = json.load(open(args.ckpt + ".json", encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(meta["model"])

    lora_dir = args.ckpt + "_lora"
    use_lora = bool(meta.get("use_lora", False) and os.path.exists(lora_dir))
    wrapper = QwenWithInlineCanvasV2(
        meta["model"],
        hook_layer=int(meta["hook_layer"]),
        d_canvas=int(meta["d_canvas"]),
        heads=int(meta["heads"]),
        n_local=int(meta.get("n_local", 28)),
        n_reg=int(meta.get("n_reg", 4)),
        n_core=int(meta.get("n_core", 2)),
        use_lora=use_lora,
        lora_r=int(meta.get("lora_r", 16)),
        lora_path=lora_dir if use_lora else None,
        dtype=dtype,
    ).to(dev).eval()
    wrapper.canvas.load_state_dict(torch.load(args.ckpt + ".pt", map_location=dev, weights_only=True))

    problems = _load_problems(args.dataset, args.limit)
    if args.no_think:
        for p in problems:
            p["chat_prompt"] += "<think>\n\n</think>\n"
    ks = [int(x) for x in args.ks.split(",")]
    results = {}

    for k in ks:
        t0 = time.time()
        passed_n, syntax_n, unclosed_n, tot_tok = 0, 0, 0, 0
        for p in problems:
            ids = tok.encode(p["chat_prompt"], return_tensors="pt", add_special_tokens=False).to(dev)
            out = wrapper.generate_with_canvas(
                ids, k_iters=k, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id
            )
            gen_ids = out[0, ids.shape[1] :]
            tot_tok += int(gen_ids.shape[0])
            gen_txt = tok.decode(gen_ids, skip_special_tokens=True)
            if "<think>" in gen_txt and "</think>" not in gen_txt:
                unclosed_n += 1
            code = extract_python_code(gen_txt, p["code_prompt"], p["entry_point"])
            ok, syn = run_python_tests(code + "\n" + p["test_tail"], timeout=args.timeout)
            passed_n += int(ok)
            syntax_n += int(syn)

        N = max(1, len(problems))
        row = {
            "pass_at_1": passed_n / N,
            "syntax_ok": syntax_n / N,
            "unclosed_think": unclosed_n,
            "avg_tokens": tot_tok / N,
            "passed": passed_n,
            "total": len(problems),
            "secs": time.time() - t0,
        }
        results[f"k{k}"] = row
        print(
            f"Pass@1 {args.dataset} K={k:2d} | pass={row['pass_at_1']:.3f} ({passed_n}/{len(problems)}) "
            f"syntax={row['syntax_ok']:.3f} unclosed={unclosed_n} avg_tok={row['avg_tokens']:.1f} ({row['secs']:.1f}s)",
            flush=True,
        )

    out_path = args.out + ".json" if not args.out.endswith(".json") else args.out
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump(results, open(out_path, "w", encoding="utf-8"), indent=1)
    print(f"wrote {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", choices=["humaneval", "mbpp"], default="humaneval")
    ap.add_argument("--ks", default="0,1,2,4,8")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--no-think", action="store_true", default=False)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=3.0)
    ap.add_argument("--out", default="ckpt/pass1_eval")
    ap.add_argument("--cpu", action="store_true")
    evaluate_pass1(ap.parse_args())


if __name__ == "__main__":
    main()
