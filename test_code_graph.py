"""Unit tests for universal Python repo call-graph extractor (`code_graph.py`)."""
import os

from code_graph import extract_repo_graph, plan_impact


def test_extract_and_plan_temp_repo(tmp_path):
    (tmp_path / "core.py").write_text(
        "def leaf_val(x):\n"
        "    return x + 1\n\n"
        "def caller_ret(x):\n"
        "    y = leaf_val(x)\n"
        "    return y * 2\n\n"
        "def caller_stmt(x):\n"
        "    leaf_val(x)\n\n"
        "def my_adapter(x):\n"
        "    return caller_ret(x)\n\n"
        "def behind_adapter(x):\n"
        "    return my_adapter(x) + 5\n\n"
        "def unrelated():\n"
        "    return 42\n"
    )
    (tmp_path / "test_core.py").write_text(
        "from core import behind_adapter, unrelated\n\n"
        "def test_behind():\n"
        "    assert behind_adapter(1) > 0\n\n"
        "def test_unrelated():\n"
        "    assert unrelated() == 42\n"
    )

    g = extract_repo_graph(str(tmp_path), "core.leaf_val", kind="ret")
    plan = plan_impact(g)
    assert plan["root"] == "core.leaf_val"
    assert "core.caller_ret" in plan["update_body"]
    assert "core.caller_stmt" not in plan["update_body"]
    assert "core.caller_stmt" not in plan["update_callsite"]
    assert "core.my_adapter" in plan["update_adapter"]
    assert "core.behind_adapter" not in plan["update_body"]
    assert "test_core.test_behind" in plan["run_tests"]
    assert "test_core.test_unrelated" not in plan["run_tests"]

    # Clamp override test
    plan_clamped = plan_impact(g, clamps={"core.caller_stmt": "UPDATE_CALLSITE"})
    assert "core.caller_stmt" in plan_clamped["update_callsite"]


def test_extract_self_repo():
    here = os.path.dirname(os.path.abspath(__file__))
    g = extract_repo_graph(here, "canvas_v2.compute_code_impact_targets", kind="ret")
    plan = plan_impact(g)
    assert plan["root"] == "canvas_v2.compute_code_impact_targets"
    assert plan["total_symbols"] > 20
    assert "canvas_v2.gen_code_impact_task" in plan["update_body"]
    assert "test_canvas_v2.test_code_impact_semantics" in plan["run_tests"]
