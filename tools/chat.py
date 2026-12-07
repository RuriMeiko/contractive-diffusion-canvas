"""Chat with the agent running on the SSH box from this laptop (opens an SSH tunnel automatically).

  python tools/chat.py            # interactive; /think toggles reasoning mode, /reset clears history
  python tools/chat.py "câu hỏi"  # one-shot
"""
import json
import os
import subprocess
import sys
import time

import urllib.request

HOST, PORT = os.environ.get("REMOTE_SSH_HOST", "user@remote-gpu"), 8765


def post(msgs, think):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/chat", data=json.dumps({"messages": msgs, "think": think}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def main():
    tunnel = subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-N", "-L", f"{PORT}:127.0.0.1:{PORT}", HOST])
    time.sleep(1.5)
    try:
        msgs, think = [], False
        one_shot = sys.argv[1:] and " ".join(sys.argv[1:])
        while True:
            q = one_shot or input("\nbạn> ").strip()
            if q in ("/exit", "/quit"):
                break
            if q == "/think":
                think = not think
                print(f"(think={think})")
                continue
            if q == "/reset":
                msgs = []
                continue
            msgs.append({"role": "user", "content": q})
            t = time.time()
            r = post(msgs, think)
            for s in r["trace"]:
                print(f"  [tool] {s['tool']}({json.dumps(s['args'], ensure_ascii=False)[:120]})")
            print(f"agent> {r['answer']}\n  ({time.time() - t:.1f}s)")
            msgs.append({"role": "assistant", "content": r["answer"]})
            if one_shot:
                break
    finally:
        tunnel.terminate()


if __name__ == "__main__":
    main()
