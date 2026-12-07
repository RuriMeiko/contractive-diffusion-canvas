"""Copy a file from the Colab runtime to this machine through the CDP-driven notebook:
a cell prints one base64 chunk at a time, we read it from the page and verify md5.

  python tools/pull.py /content/lab/ckpt/loopL.npz ckpt/loopL.npz
"""
import base64
import hashlib
import re
import sys
import time

sys.path.insert(0, __import__("os").path.dirname(__file__))
import cdp  # noqa: E402

CHUNK = 1_500_000  # base64 chars per cell run


def run_and_read(ws, code, marker, timeout=60):
    cdp.run_cell(ws, code)
    t = time.time()
    while time.time() - t < timeout:
        time.sleep(1.5)
        txt = cdp.js(ws, cdp.CELL_OUT) or ""
        m = re.search(marker + r"(.*?)<<END>>", txt, re.S)
        if m:
            return m.group(1).replace("\n", "").strip()
    raise TimeoutError(marker)


def main(src, dst):
    ws = cdp.page_ws()
    info = run_and_read(ws, f"""import base64, hashlib
_d = open({src!r}, "rb").read(); _b = base64.b64encode(_d).decode()
print("<<INFO>>", len(_b), hashlib.md5(_d).hexdigest(), "<<END>>")""", "<<INFO>>")
    n, md5 = info.split()
    n = int(n)
    parts = []
    for i in range(0, n, CHUNK):
        parts.append(run_and_read(ws, f'print("<<B{i}>>" + _b[{i}:{i + CHUNK}] + "<<END>>")', f"<<B{i}>>"))
        print(f"\r{min(i + CHUNK, n)}/{n}", end="", flush=True)
    data = base64.b64decode("".join(parts))
    assert hashlib.md5(data).hexdigest() == md5, "md5 mismatch"
    open(dst, "wb").write(data)
    print(f"\nsaved {dst} ({len(data) / 1e6:.1f} MB, md5 ok)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
