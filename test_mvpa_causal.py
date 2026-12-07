"""No future leakage between the Qwen and DeepSeek tokenizers.

For every Qwen token ending at character c, the Engram rows must depend on text[:c] only:
appending ANY suffix must leave the rows of all unchanged prefix tokens identical, and every
DeepSeek token used must end at or before c.
"""
import random
import numpy as np
import pytest
from mvpa_data import encode_doc, tokenizers, causal_rows

TEXTS = [
    "Phương trình Fe + O2 -> Fe2O3 cân bằng thế nào? Hệ số là 4, 3, 2.",
    "The quick brown fox jumps over the lazy dog; ∫_0^1 x^2 dx = 1/3 and e^{iπ}+1=0.",
    "Định luật bảo toàn năng lượng: năng lượng không tự sinh ra cũng không tự mất đi 😀 ok",
    "def f(x):\n    return [i**2 for i in range(x) if i % 3 == 0]  # sum = 42",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa bbbbbbbbbb",
    "数学 và vật lý: F = m·a, E = mc², ΔG = ΔH − TΔS. https://example.com/a?b=c&d=e",
]
SUFFIXES = ["", "ing", " xyz", "ời", "2O3", "\n\n", "!!!", "😀", "tion of", "abcdefghijklmnop"]


def qwen_tokens(text):
    enc = tokenizers()["qwen"](text, add_special_tokens=False, return_offsets_mapping=True)
    return enc["input_ids"], [e for _, e in enc["offset_mapping"]]


@pytest.mark.parametrize("text", TEXTS)
def test_rows_invariant_to_any_future_suffix(text):
    ids, ends = qwen_tokens(text)
    rows = causal_rows(text, ends)
    rng = random.Random(0)
    for suf in SUFFIXES + ["".join(rng.choice("abc xyzờ12") for _ in range(8)) for _ in range(10)]:
        t2 = text + suf
        ids2, ends2 = qwen_tokens(t2)
        rows2 = causal_rows(t2, ends2)
        k = 0  # compare the common prefix of identical Qwen tokens (same id and same end)
        while k < min(len(ids), len(ids2)) and ids[k] == ids2[k] and ends[k] == ends2[k]:
            assert (rows[k] == rows2[k]).all(), (text, suf, k)
            k += 1
        assert k >= len(ids) - 3, "Qwen re-tokenisation diverged far back?"


@pytest.mark.parametrize("text", TEXTS)
def test_deepseek_tokens_used_end_before_c(text):
    """The rows at c equal the official hashing of the DeepSeek tokenisation of text[:c] alone."""
    from mvpa_hash import Layer1Hasher
    t = tokenizers()
    ids, ends = qwen_tokens(text)
    rows = causal_rows(text, ends)
    for k, c in enumerate(ends):
        prefix_ids = np.asarray(t["ds"](text[:c], add_special_tokens=False)["input_ids"], np.int64)
        ref = t["hasher"].rows(prefix_ids)[-1]   # full-prefix tokenisation, nothing after c exists
        assert (rows[k] == ref).all(), (text[:c], k)


def test_encode_doc_shapes():
    ids, rows = encode_doc(TEXTS[0])
    assert rows.shape == (len(ids), 24) and rows.min() >= 0 and rows.max() < 384_006_168
