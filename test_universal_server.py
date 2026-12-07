"""Tests for Universal Coding-Agent Server (`agent/universal_server.py`)."""
import os

from fastapi.testclient import TestClient

from agent.universal_server import create_app


class _FakeBackend:
    def generate(self, messages, tools, max_tokens, k_iters):
        last = messages[-1]["content"]
        if "use tool" in last:
            return 'Checking repo.\n<tool_call>\n{"name": "bash", "arguments": {"command": "pytest -q"}}\n</tool_call>'
        return "<think>done</think>All checks pass."


def test_openai_models_and_tool_call_parsing():
    app = create_app(backend=_FakeBackend())
    client = TestClient(app)

    r_mod = client.get("/v1/models")
    assert r_mod.status_code == 200
    assert r_mod.json()["data"][0]["id"] == "canvas-inline-agent"

    r_tc = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "please use tool"}],
        "k_iters": 8,
    })
    assert r_tc.status_code == 200
    choice = r_tc.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "bash"
    assert '"pytest -q"' in choice["message"]["tool_calls"][0]["function"]["arguments"]

    r_txt = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "status?"}],
    })
    assert r_txt.status_code == 200
    c2 = r_txt.json()["choices"][0]
    assert c2["finish_reason"] == "stop"
    assert c2["message"]["content"] == "All checks pass."


def test_canvas_plan_impact_endpoint():
    here = os.path.dirname(os.path.abspath(__file__))
    app = create_app(backend=_FakeBackend())
    client = TestClient(app)

    r = client.post("/canvas/plan_impact", json={
        "repo": here,
        "change": "canvas_v2.compute_code_impact_targets",
        "kind": "ret",
        "clamps": {"canvas_v2.gen_maze_task": "RUN_TEST"},
    })
    assert r.status_code == 200
    data = r.json()
    assert data["root"] == "canvas_v2.compute_code_impact_targets"
    assert "canvas_v2.gen_code_impact_task" in data["update_body"]
    assert "test_canvas_v2.test_code_impact_semantics" in data["run_tests"]
    assert "canvas_v2.gen_maze_task" in data["run_tests"]


def test_mcp_jsonrpc_lifecycle():
    here = os.path.dirname(os.path.abspath(__file__))
    app = create_app(backend=_FakeBackend())
    client = TestClient(app)

    r_init = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert r_init.status_code == 200
    assert r_init.json()["result"]["serverInfo"]["name"] == "loopdiff-canvas-agent"

    r_list = client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert r_list.status_code == 200
    tools = r_list.json()["result"]["tools"]
    assert tools[0]["name"] == "canvas_plan_impact"

    r_call = client.post("/mcp", json={
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "canvas_plan_impact",
            "arguments": {"repo": here, "change": "canvas_v2.compute_code_impact_targets", "kind": "ret"},
        },
    })
    assert r_call.status_code == 200
    text = r_call.json()["result"]["content"][0]["text"]
    assert "canvas_v2.gen_code_impact_task" in text
