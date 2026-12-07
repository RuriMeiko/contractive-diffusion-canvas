"""Unit tests for execution-based Pass@1 evaluator (`eval_pass1_code.py`)."""
import os
import torch

from eval_pass1_code import extract_python_code, run_python_tests
from inline_canvas_v2 import InlineCanvasV2


def test_extract_python_code_variants():
    prompt = "from typing import List\n\ndef add_one(xs: List[int]) -> List[int]:\n    \"\"\"Add one.\"\"\"\n"
    raw_full = "<think>Compute list comp</think>\n```python\ndef add_one(xs: List[int]) -> List[int]:\n    return [x + 1 for x in xs]\n```"
    c1 = extract_python_code(raw_full, prompt, "add_one")
    assert "from typing import List" in c1
    assert "return [x + 1 for x in xs]" in c1
    assert "<think>" not in c1

    raw_body = "```python\nreturn [x + 1 for x in xs]\n```"
    c2 = extract_python_code(raw_body, prompt, "add_one")
    assert "def add_one" in c2 and "    return [x + 1 for x in xs]" in c2


def test_run_python_tests_verdicts():
    code_ok = "def f(x):\n    return x * 2"
    test = "def check(fn):\n    assert fn(3) == 6\ncheck(f)"
    assert run_python_tests(code_ok + "\n" + test) == (True, True)

    code_bad = "def f(x):\n    return x + 1"
    assert run_python_tests(code_bad + "\n" + test) == (False, True)

    code_syn = "def f(x)\n    return x"
    assert run_python_tests(code_syn + "\n" + test) == (False, False)

    code_inf = "while True:\n    pass"
    assert run_python_tests(code_inf, timeout=0.3) == (False, True)


def test_gpu_v2_ckpt_strict_load_into_v2():
    p = "kaggle_out/v2_gpu/ckpt/gpu_v2_p1.pt"
    if not os.path.exists(p):
        return
    c = InlineCanvasV2(d_llm=1024, d_canvas=256, heads=8)
    sd = torch.load(p, map_location="cpu", weights_only=True)
    c.load_state_dict(sd, strict=True)
