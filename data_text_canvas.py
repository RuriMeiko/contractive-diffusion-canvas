"""Mixed verifiable + bilingual chat dataset builder for QwenTextCanvas.

Builds deterministic cached JSONL splits under `data_cache/text_canvas_mix/`:
  - `train.jsonl` (~10k-12k samples):
      * ~40% GSM8K math reasoning (step-by-step + `#### <num>`)
      * ~35% Executable Python code (MBPP train/val/prompt + short DeepSeek-V4.1 coding + diverse Python utilities)
      * ~25% Bilingual Chat (Vietnamese `vi-alpaca` + concise English `ultrachat_200k` + structured JSON plans)
  - `val.jsonl` (~300 balanced held-out samples across all 3 domains)
  - `gsm8k_test.jsonl` (200 held-out GSM8K test problems)
  - `mbpp_test.jsonl` (up to 150 held-out MBPP sanitized test problems, strictly disjoint from train)

All targets are filtered to 8 <= len(tokens) <= 122 so target + `<|im_end|>` fits
completely inside `canvas_len = 128` without truncation.
"""
from __future__ import annotations

import json
import os
import random
import re

from datasets import load_dataset


def format_chatml(user_text: str, system_text: str | None = None) -> str:
    parts = []
    if system_text:
        parts.append(f"<|im_start|>system\n{system_text}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_text.strip()}<|im_end|>\n<|im_start|>assistant\n")
    return "".join(parts)


def extract_gsm8k_num(text: str) -> str | None:
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def clean_gsm8k_answer(ans: str) -> str:
    # Strip <<expr=val>> calculator annotations for cleaner, shorter reasoning chains
    ans = re.sub(r"<<[^>]*>>", "", ans)
    ans = re.sub(r"[ \t]+", " ", ans)
    return ans.strip()


def extract_first_def_sig(code: str) -> str | None:
    for line in code.splitlines():
        s = line.strip()
        if s.startswith("def ") and s.endswith(":"):
            return s
    return None


def extract_python_block(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    return m.group(1).strip() if m else text.strip()


def _len_ok(tok, prompt: str, target: str, max_p: int = 240, min_t: int = 8, max_t: int = 122) -> bool:
    if not prompt or not target:
        return False
    t_ids = tok.encode(target, add_special_tokens=False)
    if not (min_t <= len(t_ids) <= max_t):
        return False
    p_ids = tok.encode(prompt, add_special_tokens=False)
    return 4 <= len(p_ids) <= max_p


def _build_json_plan_samples(n: int, seed: int = 123) -> list[dict]:
    rng = random.Random(seed)
    tools = ["read_file", "edit_file", "run_tests", "search_code", "git_diff", "inspect_logs"]
    modules = ["auth", "parser", "router", "cache", "billing", "scheduler", "tokenizer", "graph", "storage", "metrics"]
    issues = [
        ("null pointer in token validation", "add None guard before accessing token fields"),
        ("off-by-one loop bound on empty input", "clamp upper bound and return early on empty list"),
        ("stale cache entry after update", "invalidate key immediately after write succeeds"),
        ("timeout under concurrent requests", "add bounded retry with backoff and timeout"),
        ("incorrect float rounding in totals", "use integer cents before formatting output"),
        ("missing error code on malformed json", "catch JSONDecodeError and return HTTP 400"),
        ("duplicate rows in batch export", "deduplicate records by primary id preserving order"),
        ("race condition during checkpoint save", "write to temp path then atomically rename"),
    ]
    rows = []
    for i in range(n):
        tool = tools[i % len(tools)]
        mod = rng.choice(modules)
        bug, fix = rng.choice(issues)
        path = f"src/{mod}/handler.py"
        if i % 2 == 0:
            user = (
                f"Create a compact JSON action plan with keys plan, tool, and target "
                f"to address: {bug} in {path}."
            )
            obj = {"plan": fix, "tool": tool, "target": path}
        else:
            user = (
                f"Trả về một đối tượng JSON gọn gồm các khóa plan, tool, target "
                f"để xử lý lỗi {bug} tại {path}."
            )
            obj = {"plan": fix, "tool": tool, "target": path}
        rows.append({
            "prompt": format_chatml(user),
            "target": json.dumps(obj, ensure_ascii=False),
            "domain": "json_plan",
        })
    return rows


def _build_synthetic_python_samples(n: int, seed: int = 77) -> list[dict]:
    """Diverse short executable Python tasks supplementing MBPP when needed."""
    rng = random.Random(seed)
    templates = [
        (
            "Write a Python function `def {fn}(nums):` that returns the sum of all numbers greater than {k}. Output only Python code.",
            "def {fn}(nums):\n    total = 0\n    for x in nums:\n        if x > {k}:\n            total += x\n    return total",
        ),
        (
            "Write a Python function `def {fn}(nums):` that returns a list of elements divisible by {k}. Output only Python code.",
            "def {fn}(nums):\n    res = []\n    for x in nums:\n        if x % {k} == 0:\n            res.append(x)\n    return res",
        ),
        (
            "Write a Python function `def {fn}(words):` that counts how many strings have length at least {k}. Output only Python code.",
            "def {fn}(words):\n    count = 0\n    for w in words:\n        if len(w) >= {k}:\n            count += 1\n    return count",
        ),
        (
            "Write a Python function `def {fn}(a, b):` that returns the absolute difference multiplied by {k}. Output only Python code.",
            "def {fn}(a, b):\n    diff = abs(a - b)\n    return diff * {k}",
        ),
        (
            "Write a Python function `def {fn}(items):` that returns unique items preserving their first-seen order. Output only Python code.",
            "def {fn}(items):\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out",
        ),
        (
            "Write a Python function `def {fn}(pairs):` that builds a dictionary summing values per key. Output only Python code.",
            "def {fn}(pairs):\n    acc = {{}}\n    for key, val in pairs:\n        acc[key] = acc.get(key, 0) + val\n    return acc",
        ),
        (
            "Write a Python function `def {fn}(nums):` that clips each number into the range [0, {k}]. Output only Python code.",
            "def {fn}(nums):\n    out = []\n    for x in nums:\n        v = max(0, min({k}, x))\n        out.append(v)\n    return out",
        ),
        (
            "Write a Python function `def {fn}(s):` that reverses every word in string `s` separated by spaces. Output only Python code.",
            "def {fn}(s):\n    parts = s.split(' ')\n    rev = [p[::-1] for p in parts]\n    return ' '.join(rev)",
        ),
    ]
    prefixes = ["calc", "filter", "process", "compute", "transform", "collect", "solve", "run"]
    rows = []
    for i in range(n):
        p_tmpl, c_tmpl = templates[i % len(templates)]
        fn = f"{rng.choice(prefixes)}_{i}"
        k = rng.randint(2, 25)
        rows.append({
            "prompt": format_chatml(p_tmpl.format(fn=fn, k=k)),
            "target": c_tmpl.format(fn=fn, k=k),
            "domain": "code",
        })
    return rows


def prepare_text_canvas_dataset(
    data_dir: str,
    tok,
    max_math_train: int = 4800,
    max_code_train: int = 4200,
    max_vi_train: int = 1600,
    max_en_train: int = 1100,
    max_json_train: int = 300,
    max_gsm8k_test: int = 200,
    max_mbpp_test: int = 150,
    seed: int = 42,
) -> dict:
    os.makedirs(data_dir, exist_ok=True)
    paths = {
        "train": os.path.join(data_dir, "train.jsonl"),
        "val": os.path.join(data_dir, "val.jsonl"),
        "gsm8k_test": os.path.join(data_dir, "gsm8k_test.jsonl"),
        "mbpp_test": os.path.join(data_dir, "mbpp_test.jsonl"),
        "meta": os.path.join(data_dir, "meta.json"),
    }
    if all(os.path.exists(p) for p in paths.values()):
        meta = json.load(open(paths["meta"], encoding="utf-8"))
        print(f"Loaded cached dataset from {data_dir}: {meta}", flush=True)
        return meta

    rng = random.Random(seed)

    # 1. GSM8K math (train + val + test)
    print("Preparing GSM8K...", flush=True)
    math_all = []
    for row in load_dataset("openai/gsm8k", "main", split="train"):
        q = str(row["question"]).strip()
        ans = clean_gsm8k_answer(str(row["answer"]))
        prompt = format_chatml(f"Solve this math problem step by step and end with #### <answer>.\n\n{q}")
        if _len_ok(tok, prompt, ans, max_p=240, min_t=10, max_t=122):
            math_all.append({"prompt": prompt, "target": ans, "domain": "math"})
    rng.shuffle(math_all)
    math_val = math_all[:100]
    math_tr = math_all[100 : 100 + max_math_train]

    gsm8k_test = []
    for row in load_dataset("openai/gsm8k", "main", split="test"):
        q = str(row["question"]).strip()
        ans = clean_gsm8k_answer(str(row["answer"]))
        num = extract_gsm8k_num(ans)
        prompt = format_chatml(f"Solve this math problem step by step and end with #### <answer>.\n\n{q}")
        if num is not None and _len_ok(tok, prompt, ans, max_p=240, min_t=8, max_t=122):
            gsm8k_test.append({
                "question": q,
                "prompt": prompt,
                "target": ans,
                "answer_num": num,
                "domain": "math",
            })
        if len(gsm8k_test) >= max_gsm8k_test:
            break

    # 2. MBPP test (sanitized test split strictly held out!) + MBPP train/val/prompt + DeepSeek coding
    print("Preparing MBPP & Python code...", flush=True)
    mbpp_test = []
    test_task_ids = set()
    for row in load_dataset("google-research-datasets/mbpp", "sanitized", split="test"):
        code = str(row["code"]).strip()
        sig = extract_first_def_sig(code)
        if not sig:
            continue
        desc = str(row["prompt"]).strip()
        prompt = format_chatml(
            f"Write a Python function `{sig}` to solve the following task. Output only Python code.\n\n{desc}"
        )
        if _len_ok(tok, prompt, code, max_p=240, min_t=8, max_t=118):
            tid = int(row["task_id"])
            test_task_ids.add(tid)
            mbpp_test.append({
                "task_id": tid,
                "prompt": prompt,
                "code": code,
                "signature": sig,
                "test_imports": list(row.get("test_imports") or []),
                "test_list": list(row.get("test_list") or []),
                "domain": "code",
            })
        if len(mbpp_test) >= max_mbpp_test:
            break

    code_rows = []
    seen_tids = set(test_task_ids)
    for split_name in ("train", "validation", "prompt"):
        for row in load_dataset("google-research-datasets/mbpp", "full", split=split_name):
            tid = int(row["task_id"])
            if tid in seen_tids:
                continue
            code = str(row["code"]).strip()
            sig = extract_first_def_sig(code)
            if not sig:
                continue
            desc = str(row.get("text") or row.get("prompt") or "").strip()
            prompt = format_chatml(
                f"Write a Python function `{sig}` to solve the following task. Output only Python code.\n\n{desc}"
            )
            if _len_ok(tok, prompt, code, max_p=240, min_t=8, max_t=122):
                seen_tids.add(tid)
                code_rows.append({"prompt": prompt, "target": code, "domain": "code"})

    # Stream short Python solutions from DeepSeek-V4.1-Flash coding distill
    need_ds = max(0, max_code_train + 100 - len(code_rows))
    if need_ds > 0:
        try:
            ds_code = load_dataset(
                "Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill",
                split="train",
                streaming=True,
            )
            scanned = 0
            for row in ds_code:
                scanned += 1
                if scanned > 12000 or len(code_rows) >= max_code_train + 100:
                    break
                inp = str(row.get("input") or "").strip()
                out = extract_python_block(str(row.get("output") or ""))
                if not inp or not out or ("def " not in out and "print(" not in out):
                    continue
                if len(inp) > 850:
                    continue
                prompt = format_chatml(inp)
                if _len_ok(tok, prompt, out, max_p=240, min_t=10, max_t=122):
                    code_rows.append({"prompt": prompt, "target": out, "domain": "code"})
        except Exception as e:
            print(f"Warning: DeepSeek coding stream ended early ({e})", flush=True)

    if len(code_rows) < max_code_train + 100:
        code_rows.extend(_build_synthetic_python_samples(max_code_train + 100 - len(code_rows), seed=seed + 1))

    rng.shuffle(code_rows)
    code_val = code_rows[:100]
    code_tr = code_rows[100 : 100 + max_code_train]

    # 3. Vietnamese chat (bkai-foundation-models/vi-alpaca)
    print("Preparing Vietnamese chat (vi-alpaca)...", flush=True)
    vi_rows = []
    for row in load_dataset("bkai-foundation-models/vi-alpaca", split="train", streaming=True):
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        out = str(row.get("output") or "").strip()
        user = f"{inst}\n\n{inp}".strip() if inp else inst
        prompt = format_chatml(user)
        if _len_ok(tok, prompt, out, max_p=220, min_t=8, max_t=122):
            vi_rows.append({"prompt": prompt, "target": out, "domain": "vi_chat"})
        if len(vi_rows) >= max_vi_train + 50:
            break
    rng.shuffle(vi_rows)
    vi_val = vi_rows[:50]
    vi_tr = vi_rows[50 : 50 + max_vi_train]

    # 4. English chat (HuggingFaceH4/ultrachat_200k)
    print("Preparing English chat (ultrachat_200k)...", flush=True)
    en_rows = []
    scanned = 0
    for row in load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True):
        scanned += 1
        if scanned > 25000 or len(en_rows) >= max_en_train + 30:
            break
        msgs = row.get("messages") or []
        if len(msgs) < 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            continue
        user = str(msgs[0].get("content") or "").strip()
        out = str(msgs[1].get("content") or "").strip()
        if len(user) > 700 or len(out) > 650:
            continue
        prompt = format_chatml(user)
        if _len_ok(tok, prompt, out, max_p=220, min_t=8, max_t=122):
            en_rows.append({"prompt": prompt, "target": out, "domain": "en_chat"})
    rng.shuffle(en_rows)
    en_val = en_rows[:30]
    en_tr = en_rows[30 : 30 + max_en_train]

    # 5. Structured JSON plans
    json_rows = _build_json_plan_samples(max_json_train + 20, seed=seed + 2)
    json_val = json_rows[:20]
    json_tr = json_rows[20:]

    train_all = math_tr + code_tr + vi_tr + en_tr + json_tr
    val_all = math_val + code_val + vi_val + en_val + json_val
    rng.shuffle(train_all)
    rng.shuffle(val_all)

    for key, rows in (("train", train_all), ("val", val_all), ("gsm8k_test", gsm8k_test), ("mbpp_test", mbpp_test)):
        with open(paths[key], "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "train": len(train_all),
        "val": len(val_all),
        "gsm8k_test": len(gsm8k_test),
        "mbpp_test": len(mbpp_test),
        "train_by_domain": {
            "math": len(math_tr),
            "code": len(code_tr),
            "vi_chat": len(vi_tr),
            "en_chat": len(en_tr),
            "json_plan": len(json_tr),
        },
    }
    json.dump(meta, open(paths["meta"], "w", encoding="utf-8"), indent=1)
    print(f"Wrote dataset to {data_dir}: {meta}", flush=True)
    return meta
