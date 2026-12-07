"""HTTP server for the agent (bind 127.0.0.1 on the SSH box; the laptop reaches it via an SSH tunnel).

  python -m agent.server --port 8765
  POST /chat {"messages": [...], "think": false} -> {"answer", "trace"}
"""
from __future__ import annotations

import argparse
import threading

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from agent.llm import Shell

app = FastAPI()
shell: Shell | None = None
lock = threading.Lock()


class ChatReq(BaseModel):
    messages: list[dict]
    think: bool = False


@app.post("/chat")
def chat(req: ChatReq):
    with lock:  # one GPU, one request at a time
        return shell.respond(req.messages, think=req.think)


@app.get("/health")
def health():
    return {"ok": shell is not None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--adapter", default=None)
    a = ap.parse_args()
    shell = Shell(a.model, adapter=a.adapter)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
