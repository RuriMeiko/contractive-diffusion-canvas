"""Colab Pro+ job driver built atop tools/cdp.py (Chrome CDP on 127.0.0.1:9333).

Commands:
  python tools/colab_job.py sync                          # pack lab code + checkpoints to /content/lab
  python tools/colab_job.py run <name> "<bash_cmd>"       # run bash command in /content/lab with live heartbeat output
  python tools/colab_job.py out [N]                       # print last N chars of current cell output
  python tools/colab_job.py status                        # check whether Colab cell is executing or idle
  python tools/colab_job.py pull <remote_path> <local>    # pull file from /content/... via chunked base64
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import tarfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import tools.cdp as cdp
CODE_FILES = [
    "data.py",
    "models.py",
    "common.py",
    "canvas.py",
    "canvas_v2.py",
    "baselines_cv2.py",
    "code_graph.py",
    "probe_silent_relay.py",
    "data_text_canvas.py",
    "text_canvas.py",
    "eval_text_canvas.py",
    "mid_text_canvas.py",
    "ar_baseline_qwen.py",
    "test_canvas_v2.py",
    "test_code_graph.py",
    "test_text_canvas.py",
    "test_mid_text_canvas.py",
]


def _dismiss_dialogs(ws):
    """Dismiss any open Colab modal dialog (e.g. 'Runtime disconnected') before interacting."""
    cdp.js(ws, """(()=>{
      const btns = [];
      function walk(root) {
        for (const el of root.querySelectorAll('mwc-dialog[open], md-dialog[open], colab-dialog, [role="dialog"]')) {
          for (const b of el.querySelectorAll('md-filled-button, md-text-button, mwc-button, button')) {
            const t = (b.innerText || b.textContent || '').trim().toLowerCase();
            if (t === 'ok' || t === 'close' || t === 'dismiss' || t.includes('reconnect')) btns.push(b);
          }
          if (el.shadowRoot) walk(el.shadowRoot);
        }
        for (const el of root.querySelectorAll('*')) {
          if (el.shadowRoot) walk(el.shadowRoot);
        }
      }
      walk(document);
      for (const b of btns) { try { b.click(); } catch(e) {} }
      return btns.length;
    })()""")
    time.sleep(0.5)


def run_cell_cdp(ws, code: str):
    """Set first cell code via Monaco and trigger execution via real CDP mouse click on run button."""
    _dismiss_dialogs(ws)
    cdp.js(ws, "(()=>{const e=monaco.editor.getEditors()[0]; e.setValue(" + json.dumps(code) + "); e.focus(); return 1})()")
    time.sleep(0.4)
    rect = cdp.js(ws, """(()=>{
      const b = document.querySelector('.cell.code colab-run-button');
      if (!b) return null;
      const r = b.getBoundingClientRect();
      return {x: r.left + r.width/2, y: r.top + r.height/2};
    })()""")
    if rect and rect["x"] > 0 and rect["y"] > 0:
        cdp.click(ws, rect["x"], rect["y"])
    else:
        # Fallback: Ctrl+Enter
        cdp.key(ws, "Enter", 13, mods=2)


def is_running(ws) -> bool:
    return bool(cdp.js(ws, """(()=>{
      const b = document.querySelector('.cell.code colab-run-button');
      if (!b) return false;
      const t = (b.getAttribute('title') || b.getAttribute('aria-label') || '').toLowerCase();
      if (t.includes('interrupt') || t.includes('stop') || t.includes('running')) return true;
      const s = b.shadowRoot && b.shadowRoot.querySelector('[title*="Interrupt"], [aria-label*="Interrupt"], .running, .spinning');
      if (s) return true;
      return /Executing/i.test(document.body.innerText);
    })()"""))


def wait_for_marker(ws, marker: str, timeout: int = 240, poll: float = 3.0) -> str:
    t0 = time.time()
    time.sleep(2.0)
    while time.time() - t0 < timeout:
        out = get_out(ws, 12000)
        if marker in out:
            return out
        time.sleep(poll)
    return get_out(ws, 12000)


def get_out(ws, n: int = 8000) -> str:
    txt = cdp.js(ws, """(()=>{
      const parts = [];
      function walk(root) {
        for (const el of root.querySelectorAll('colab-static-output-renderer, div.output')) {
          const t = (el.innerText || '').trim();
          if (t) parts.push(t);
        }
        for (const el of root.querySelectorAll('*')) {
          if (el.shadowRoot) walk(el.shadowRoot);
        }
      }
      walk(document);
      return parts.length ? parts[parts.length - 1] : '';
    })()""") or ""
    import urllib.request
    import websocket
    for t in json.load(urllib.request.urlopen(f"http://127.0.0.1:{cdp.PORT}/json/list")):
        if t["type"] == "iframe" and "outputframe" in t["url"] and t.get("webSocketDebuggerUrl"):
            try:
                w = websocket.create_connection(t["webSocketDebuggerUrl"], timeout=10, suppress_origin=True)
                v = cdp.call(w, "Runtime.evaluate", {"expression": "document.body ? document.body.innerText : ''", "returnByValue": True})
                v = v.get("result", {}).get("result", {}).get("value", "") or ""
                if len(v.strip()) > len(txt.strip()):
                    txt = v
                w.close()
            except Exception:
                pass
    return txt[-n:]


def cmd_sync():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for f in CODE_FILES:
            p = os.path.join(ROOT, f)
            if os.path.exists(p):
                tf.add(p, arcname=f)
    b64 = base64.b64encode(buf.getvalue()).decode()
    tag = f"SYNC_OK_{int(time.time())}"
    cell = f'''
import base64, io, os, subprocess, tarfile
os.makedirs("/content/lab", exist_ok=True)
os.makedirs("/content/logs", exist_ok=True)
os.makedirs("/content/ckpt", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode({b64!r})), mode="r:gz").extractall("/content/lab")
os.chdir("/content/lab")
subprocess.run("pip uninstall -y -q torchao 2>/dev/null || true", shell=True)
subprocess.run("pip install -q datasets peft accelerate transformers safetensors scikit-learn", shell=True)
import torch, transformers, peft, datasets
print("{tag}", "files:", len(os.listdir("/content/lab")), "gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "vram_gb:", round(torch.cuda.get_device_properties(0).total_memory/1e9, 1) if torch.cuda.is_available() else 0)
'''
    ws = cdp.page_ws()
    run_cell_cdp(ws, cell)
    print(f"Uploaded {len(b64)} bytes tarball to Colab, waiting for {tag}...", flush=True)
    out = wait_for_marker(ws, tag, timeout=240, poll=3.0)
    print(out[-3000:])
    ws.close()


def cmd_run(name: str, bash_cmd: str):
    cell = f'''
import os, subprocess, time
os.chdir("/content/lab")
os.makedirs("/content/logs", exist_ok=True)
log_path = f"/content/logs/{name}.log"
cmd = {bash_cmd!r}
t0 = time.time()
with open(log_path, "w") as lf:
    p = subprocess.Popen(["bash", "-lc", cmd], stdout=lf, stderr=subprocess.STDOUT)
    last_print = 0.0
    while p.poll() is None:
        time.sleep(5)
        now = time.time()
        if now - last_print >= 20:
            last_print = now
            try:
                lines = open(log_path, errors="replace").read().splitlines()
                tail = "\\n".join(lines[-12:])
            except Exception:
                tail = ""
            print(f"=== [{name} {{int(now-t0)}}s] ===\\n{{tail}}\\n", flush=True)
    rc = p.returncode
lines = open(log_path, errors="replace").read().splitlines()
print(f"=== COLAB_JOB_DONE {name} EXIT={{rc}} ({{int(time.time()-t0)}}s) ===")
print("\\n".join(lines[-40:]), flush=True)
'''
    ws = cdp.page_ws()
    run_cell_cdp(ws, cell)
    ws.close()
    print(f"Started Colab job {name}")


def cmd_pull(remote_path: str, local_path: str, chunk_bytes: int = 6000):
    ws = cdp.page_ws()
    cell_info = f'''
import os
p = {remote_path!r}
sz = os.path.getsize(p)
print("FILE_SIZE:" + str(sz) + ":END_SIZE")
'''
    run_cell_cdp(ws, cell_info)
    out = wait_for_marker(ws, ":END_SIZE", timeout=60, poll=1.0)
    m = [ln for ln in out.splitlines() if ln.startswith("FILE_SIZE:")]
    if not m:
        ws.close()
        raise RuntimeError(f"Could not stat {remote_path}: {out[-500:]}")
    total_size = int(m[-1].split(":")[1].strip())
    os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
    raw = bytearray()
    offset = 0
    while offset < total_size:
        tag = f"CHK_{offset}_END"
        cell_chunk = f'''
import base64
with open({remote_path!r}, "rb") as f:
    f.seek({offset})
    b = f.read({chunk_bytes})
print("B64_START:" + base64.b64encode(b).decode() + ":{tag}")
'''
        run_cell_cdp(ws, cell_chunk)
        txt = wait_for_marker(ws, tag, timeout=60, poll=1.0)
        s = txt.find("B64_START:")
        e = txt.find(":" + tag, s)
        if s < 0 or e < 0:
            ws.close()
            raise RuntimeError(f"Chunk read failed at {offset}: {txt[-300:]}")
        part = base64.b64decode(txt[s + len("B64_START:") : e])
        raw.extend(part)
        offset += len(part)
        if len(part) == 0:
            break
    with open(local_path, "wb") as f:
        f.write(raw)
    ws.close()
    print(f"Pulled {remote_path} -> {local_path} ({len(raw)} bytes)")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sync":
        cmd_sync()
    elif cmd == "run":
        cmd_run(sys.argv[2], sys.argv[3])
    elif cmd == "out":
        ws = cdp.page_ws()
        print(get_out(ws, int(sys.argv[2]) if len(sys.argv) > 2 else 4000))
        ws.close()
    elif cmd == "status":
        ws = cdp.page_ws()
        print(cdp.js(ws, cdp.STATUS))
        ws.close()
    elif cmd == "pull":
        cmd_pull(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(f"Unknown cmd: {cmd}")
