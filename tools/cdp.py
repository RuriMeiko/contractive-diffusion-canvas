"""Minimal CDP driver for the user's Colab tab (Chrome remote debugging on 127.0.0.1:9333).

  cdp.py run  <file.py|->       replace the first cell's code with the file's text and run it
  cdp.py out  [N]               print the last N chars of the first cell's output
  cdp.py eval '<js>'            evaluate JS in the page (promises awaited)
  cdp.py shot out.png           screenshot
"""
import base64
import json
import sys
import time
import urllib.request

import websocket

PORT = 9333


def page_ws():
    tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/list"))
    t = next(t for t in tabs if t["type"] == "page" and "colab.research.google.com" in t["url"])
    return websocket.create_connection(t["webSocketDebuggerUrl"], timeout=120, suppress_origin=True)


_id = [0]


def call(ws, method, params):
    _id[0] += 1
    ws.send(json.dumps({"id": _id[0], "method": method, "params": params}))
    while True:
        m = json.loads(ws.recv())
        if m.get("id") == _id[0]:
            return m


def js(ws, expr):
    r = call(ws, "Runtime.evaluate", {"expression": expr, "awaitPromise": True,
                                      "returnByValue": True, "userGesture": True})
    res = r.get("result", {})
    if "exceptionDetails" in res:
        raise RuntimeError(json.dumps(res["exceptionDetails"])[:1500])
    return res.get("result", {}).get("value")


def key(ws, k, code, mods=0):
    for t in ("rawKeyDown", "keyUp"):
        call(ws, "Input.dispatchKeyEvent", {"type": t, "key": k, "code": k,
                                            "windowsVirtualKeyCode": code, "modifiers": mods})


def click(ws, x, y):
    for t in ("mouseMoved", "mousePressed", "mouseReleased"):
        call(ws, "Input.dispatchMouseEvent", {"type": t, "x": x, "y": y, "button": "left", "clickCount": 1})


CELL_OUT = """(()=>{const o=[...document.querySelectorAll('div.output')]; return o.length ? o[o.length-1].innerText : ''})()"""


def run_cell(ws, code):
    """Set the (single) notebook cell's code through Monaco's API, focus it, Ctrl+Enter."""
    js(ws, "(()=>{const e=monaco.editor.getEditors()[0]; e.setValue(" + json.dumps(code) + "); return 1})()")
    time.sleep(0.3)
    js(ws, """(()=>{const b=document.querySelector(".cell.code colab-run-button");
const i=b.shadowRoot && b.shadowRoot.querySelector("[role=button], button, .cell-execution"); (i||b).click(); return 1})()""")


STATUS = """(document.body.innerText.match(/Executing[^\\n]*/) || ["idle"])[0]"""


if __name__ == "__main__":
    cmd = sys.argv[1]
    ws = page_ws()
    if cmd == "run":
        src = sys.stdin.read() if sys.argv[2] == "-" else open(sys.argv[2]).read()
        run_cell(ws, src)
        print(f"submitted {len(src)} chars")
    elif cmd == "out":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
        txt = js(ws, CELL_OUT) or ""
        # rich/error outputs render inside cross-origin output iframes: read those targets too
        for t in json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/list")):
            if t["type"] == "iframe" and "outputframe" in t["url"] and t.get("webSocketDebuggerUrl"):
                w = websocket.create_connection(t["webSocketDebuggerUrl"], timeout=10, suppress_origin=True)
                v = call(w, "Runtime.evaluate", {"expression": "document.body.innerText", "returnByValue": True})
                v = v.get("result", {}).get("result", {}).get("value", "") or ""
                if len(v.strip()) > len(txt.strip()):
                    txt = v
                w.close()
        print(txt[-n:])
    elif cmd == "status":
        print(js(ws, STATUS))
    elif cmd == "eval":
        v = js(ws, sys.argv[2])
        print(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, indent=1))
    elif cmd == "shot":
        r = call(ws, "Page.captureScreenshot", {"format": "png"})
        open(sys.argv[2], "wb").write(base64.b64decode(r["result"]["data"]))
        print("saved", sys.argv[2])
