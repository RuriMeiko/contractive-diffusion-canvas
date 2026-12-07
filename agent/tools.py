"""Tools for the Phase-2 agent. Each tool: JSON schema for its arguments + a Python function.

web_search -> self-hosted SearXNG on 127.0.0.1:8888 (JSON API)
fetch_page -> download + main-text extraction (trafilatura), truncated
python     -> run a short snippet in a subprocess with a timeout (for exact maths, not a security sandbox)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import httpx

SEARXNG = os.environ.get("SEARXNG_URL", "http://127.0.0.1:8888")

TOOLS = {
    "web_search": {
        "description": "Search the web for facts you do not know, recent events, or anything to verify. Returns titles, URLs and snippets.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "search query"},
            "max_results": {"type": "integer", "description": "1-8, default 5"}},
            "required": ["query"]},
    },
    "fetch_page": {
        "description": "Read the main text of a web page (use a URL from web_search) when snippets are not enough.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string"}}, "required": ["url"]},
    },
    "python": {
        "description": "Run Python 3 code for exact arithmetic, algebra (sympy available) or data processing. Print the result.",
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string"}}, "required": ["code"]},
    },
}


def web_search(query: str, max_results: int = 5) -> dict:
    n = max(1, min(int(max_results or 5), 8))
    r = httpx.get(f"{SEARXNG}/search", params={"q": query, "format": "json"}, timeout=20)
    r.raise_for_status()
    res = r.json().get("results", [])[:n]
    return {"results": [{"title": x.get("title", ""), "url": x.get("url", ""),
                         "snippet": (x.get("content") or "")[:300]} for x in res]}


def fetch_page(url: str, max_chars: int = 4000) -> dict:
    import trafilatura
    if not url.startswith(("http://", "https://")):
        return {"error": "only http(s) URLs"}
    r = httpx.get(url, timeout=20, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0 (research agent)"})
    text = trafilatura.extract(r.text, include_comments=False, include_tables=True) or ""
    return {"url": str(r.url), "text": text[:max_chars], "truncated": len(text) > max_chars}


def _autoprint(code: str) -> str:
    """REPL-like: if the last statement is a bare expression, print its value (models often forget print)."""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        tree.body[-1] = ast.Expr(ast.Call(ast.Name("print", ast.Load()), [tree.body[-1].value], []))
    elif tree.body and isinstance(tree.body[-1], ast.Assign) and len(tree.body[-1].targets) == 1 \
            and isinstance(tree.body[-1].targets[0], ast.Name):
        tree.body.append(ast.Expr(ast.Call(ast.Name("print", ast.Load()), [ast.Name(tree.body[-1].targets[0].id, ast.Load())], [])))
    return ast.unparse(ast.fix_missing_locations(tree))


def python(code: str, timeout: int = 10) -> dict:
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "snippet.py")
        open(p, "w").write(_autoprint(code))
        try:
            r = subprocess.run([sys.executable, "-I", p], capture_output=True, text=True, timeout=timeout, cwd=d)
            return {"stdout": r.stdout[-3000:], "stderr": r.stderr[-1500:], "returncode": r.returncode}
        except subprocess.TimeoutExpired:
            return {"error": f"timeout after {timeout}s"}


FUNCS = {"web_search": web_search, "fetch_page": fetch_page, "python": python}


def call(name: str, args: dict) -> str:
    try:
        return json.dumps(FUNCS[name](**args), ensure_ascii=False)
    except Exception as e:  # tool errors go back to the model as data
        return json.dumps({"error": f"{type(e).__name__}: {e}"}, ensure_ascii=False)


def openai_tools():
    """Tool list in the format Qwen3's chat template expects."""
    return [{"type": "function", "function": {"name": k, **v}} for k, v in TOOLS.items()]
