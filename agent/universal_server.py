"""Universal Coding-Agent Server: OpenAI `/v1/chat/completions` + HTTP/stdio MCP (`canvas_plan_impact`).

Allows any coding agent (Claude Code, Codex, OpenHands, Cursor, Aider, Cline/Roo) to:
  1. Call the Qwen3-0.6B + InlineLatentCanvas agent via standard OpenAI `/v1/chat/completions`
     with automatic `<tool_call>` -> OpenAI `tool_calls` conversion and `k_iters` control.
  2. Plan multi-file symbol impact (callsites, return-type propagation, adapter barriers,
     and required tests, with interactive Clamp+Inpaint) via `POST /canvas/plan_impact`
     or MCP (`POST /mcp` JSON-RPC 2.0 or `--mcp-stdio`).

  python -m agent.universal_server --port 8766 --canvas-ckpt ckpt/canvas_v2 --lazy
  python -m agent.universal_server --mcp-stdio --canvas-ckpt ckpt/canvas_v2
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import uuid

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from code_graph import CLASS_BY_NAME, extract_repo_graph, plan_impact

MCP_TOOL_SCHEMA = {
    "name": "canvas_plan_impact",
    "description": (
        "Analyze a Python repository's call graph using CanvasV2 / AST and return which "
        "callsites, function bodies, adapter barriers, and tests are impacted by changing "
        "a function's signature or return type. Supports interactive `clamps` for Inpaint."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "repo": {"type": "string", "description": "Absolute or relative path to Python repo"},
            "change": {"type": "string", "description": "Symbol name (e.g. module.func or func)"},
            "kind": {"type": "string", "enum": ["ret", "sig"], "default": "ret"},
            "adapters": {"type": "array", "items": {"type": "string"}, "default": []},
            "clamps": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "description": "Optional symbol -> class overrides (OK, UPDATE_CALLSITE, UPDATE_BODY, UPDATE_ADAPTER, RUN_TEST)",
                "default": {},
            },
        },
        "required": ["repo", "change"],
    },
}


def parse_openai_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Extract `<tool_call>{...}</tool_call>` blocks into OpenAI tool_calls format."""
    tool_calls = []
    pattern = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", flags=re.S)
    for idx, m in enumerate(pattern.finditer(text)):
        raw = m.group(1)
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        name = str(obj.get("name") or "")
        args = obj.get("arguments", {})
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:12]}_{idx}",
            "type": "function",
            "function": {"name": name, "arguments": args},
        })
    cleaned = pattern.sub("", text).strip()
    cleaned = re.sub(r"<think>.*?(</think>|$)", "", cleaned, flags=re.S).strip()
    return cleaned, tool_calls


class CanvasImpactReq(BaseModel):
    repo: str
    change: str
    kind: str = "ret"
    adapters: list[str] = Field(default_factory=list)
    clamps: dict[str, str | int] = Field(default_factory=dict)


class OpenAIChatReq(BaseModel):
    model: str = "canvas-inline-agent"
    messages: list[dict]
    tools: list[dict] | None = None
    max_tokens: int = 256
    temperature: float = 0.0
    k_iters: int = 8


class AgentBackend:
    """Lazy-loading wrapper around Unified 1-body model OR QwenWithInlineCanvas."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        inline_ckpt: str | None = None,
        unified_model: str | None = None,
    ):
        self.model_name = model_name
        self.inline_ckpt = inline_ckpt
        self.unified_model = unified_model
        self._lock = threading.Lock()
        self._tok = None
        self._wrapper = None

    def _ensure_loaded(self):
        if self._wrapper is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = (
            torch.bfloat16
            if (dev.type == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if dev.type == "cuda" else torch.float32)
        )
        if self.unified_model:
            self._tok = AutoTokenizer.from_pretrained(self.unified_model, trust_remote_code=True)
            self._wrapper = AutoModelForCausalLM.from_pretrained(
                self.unified_model, trust_remote_code=True, dtype=dtype
            ).to(dev).eval()
            return

        from train_inline_agent import build_agent_model

        if self.inline_ckpt and os.path.exists(self.inline_ckpt + ".json"):
            meta = json.load(open(self.inline_ckpt + ".json"))
            lora_dir = self.inline_ckpt + "_lora"
            self._tok = AutoTokenizer.from_pretrained(meta["model"])
            self._wrapper = build_agent_model(
                meta["model"],
                hook_layer=meta["hook_layer"],
                d_canvas=meta["d_canvas"],
                heads=meta["heads"],
                use_lora=meta.get("use_lora", False),
                lora_r=meta.get("lora_r", 16),
                dtype=dtype,
                lora_path=lora_dir if os.path.exists(lora_dir) else None,
            ).to(dev).eval()
            self._wrapper.canvas.load_state_dict(
                torch.load(self.inline_ckpt + ".pt", map_location=dev, weights_only=True)
            )
        else:
            from inline_canvas import QwenWithInlineCanvas

            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._wrapper = QwenWithInlineCanvas(self.model_name, dtype=dtype).to(dev).eval()

    def generate(self, messages: list[dict], tools: list[dict] | None, max_tokens: int, k_iters: int) -> str:
        import torch
        from train_inline_agent import format_chatml_prompt, normalize_content

        with self._lock:
            self._ensure_loaded()
            turns = [(m.get("role", "user"), normalize_content(m.get("content", ""))) for m in messages]
            if tools:
                tool_desc = json.dumps(tools, ensure_ascii=False)
                turns.insert(0, ("system", f"Available tools:\n{tool_desc}"))
            prompt = format_chatml_prompt(turns)
            dev = next(self._wrapper.parameters()).device
            ids = self._tok.encode(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
            with torch.no_grad():
                if hasattr(self._wrapper, "generate_with_loops"):
                    out = self._wrapper.generate_with_loops(
                        ids, k_iters=k_iters, max_new_tokens=max_tokens, eos_token_id=self._tok.eos_token_id
                    )
                else:
                    out = self._wrapper.generate_with_canvas(
                        ids, k_iters=k_iters, max_new_tokens=max_tokens, do_sample=False,
                        pad_token_id=self._tok.eos_token_id,
                    )
            return self._tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)


def run_canvas_plan_impact(
    repo: str,
    change: str,
    kind: str = "ret",
    adapters: list[str] | None = None,
    clamps: dict[str, str | int] | None = None,
    canvas_ckpt: str | None = None,
) -> dict:
    parsed_clamps = {}
    for sym, cls in (clamps or {}).items():
        if isinstance(cls, int):
            parsed_clamps[sym] = cls
        else:
            parsed_clamps[sym] = CLASS_BY_NAME[cls] if cls in CLASS_BY_NAME else int(cls)
    g = extract_repo_graph(repo, change, kind=kind, adapters=adapters or [])
    return plan_impact(g, ckpt=canvas_ckpt, clamps=parsed_clamps)


def handle_mcp_request(req: dict, canvas_ckpt: str | None = None) -> dict | None:
    """Handle one JSON-RPC 2.0 MCP message."""
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "loopdiff-canvas-agent", "version": "0.1.0"},
                "capabilities": {"tools": {}},
            },
        }

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": [MCP_TOOL_SCHEMA]}}

    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name != "canvas_plan_impact":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        try:
            res = run_canvas_plan_impact(
                repo=args["repo"],
                change=args["change"],
                kind=args.get("kind", "ret"),
                adapters=args.get("adapters"),
                clamps=args.get("clamps"),
                canvas_ckpt=canvas_ckpt,
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False, indent=2)}]},
            }
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}],
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def create_app(
    canvas_ckpt: str | None = None,
    inline_ckpt: str | None = None,
    unified_model: str | None = None,
    model_name: str = "Qwen/Qwen3-0.6B",
    backend=None,
) -> FastAPI:
    app = FastAPI(title="loopdiff-canvas-agent")
    llm_backend = (
        backend
        if backend is not None
        else AgentBackend(model_name=model_name, inline_ckpt=inline_ckpt, unified_model=unified_model)
    )

    @app.get("/health")
    def health():
        return {"ok": True, "canvas_ckpt": canvas_ckpt, "inline_ckpt": inline_ckpt, "unified_model": unified_model}

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [{"id": "canvas-inline-agent", "object": "model", "created": 0, "owned_by": "loopdiff-lab"}],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: OpenAIChatReq):
        raw_text = llm_backend.generate(req.messages, req.tools, req.max_tokens, req.k_iters)
        content, tool_calls = parse_openai_tool_calls(raw_text)
        msg = {"role": "assistant", "content": content}
        finish_reason = "stop"
        if tool_calls:
            msg["tool_calls"] = tool_calls
            finish_reason = "tool_calls"
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        }

    @app.post("/canvas/plan_impact")
    def canvas_plan_impact_ep(req: CanvasImpactReq):
        return run_canvas_plan_impact(
            repo=req.repo,
            change=req.change,
            kind=req.kind,
            adapters=req.adapters,
            clamps=req.clamps,
            canvas_ckpt=canvas_ckpt,
        )

    @app.post("/mcp")
    async def mcp_http(request: Request):
        body = await request.json()
        resp = handle_mcp_request(body, canvas_ckpt=canvas_ckpt)
        return resp if resp is not None else {"ok": True}

    return app


def run_mcp_stdio(canvas_ckpt: str | None = None):
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        resp = handle_mcp_request(req, canvas_ckpt=canvas_ckpt)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--canvas-ckpt", default=None)
    ap.add_argument("--inline-ckpt", default=None)
    ap.add_argument("--unified-model", default=None)
    ap.add_argument("--lazy", action="store_true", default=True)
    ap.add_argument("--no-lazy", dest="lazy", action="store_false")
    ap.add_argument("--mcp-stdio", action="store_true")
    a = ap.parse_args()

    if a.mcp_stdio:
        run_mcp_stdio(canvas_ckpt=a.canvas_ckpt)
    else:
        backend = AgentBackend(model_name=a.model, inline_ckpt=a.inline_ckpt, unified_model=a.unified_model)
        if not a.lazy:
            backend._ensure_loaded()
        app = create_app(
            canvas_ckpt=a.canvas_ckpt,
            inline_ckpt=a.inline_ckpt,
            unified_model=a.unified_model,
            model_name=a.model,
            backend=backend,
        )
        uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
