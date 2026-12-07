"""Universal Python repository call-graph extractor + Canvas v2 impact planner.

Parses any Python repo with `ast`, classifies functions/methods/adapters/tests,
distinguishes `E_CALLS` (statement call) vs `E_USES_RET` (call whose return value is
consumed/returned/compared), packs into CanvasV2 format, and outputs a JSON impact plan.

  python code_graph.py --repo . --change canvas_v2.compute_code_impact_targets --kind ret
  python code_graph.py --repo /path/to/repo --change pkg.mod.fn --kind sig --ckpt ckpt/canvas_v2
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from collections import defaultdict

import numpy as np
import torch

from canvas_v2 import (
    CI_OK,
    CI_ROOT_CHANGE,
    CI_RUN_TEST,
    CI_UPDATE_ADAPTER,
    CI_UPDATE_BODY,
    CI_UPDATE_CALLSITE,
    C_MASK,
    C_NA,
    E_CALLED_BY,
    E_CALLS,
    E_RET_TO,
    E_TESTED_BY,
    E_TEST_OF,
    E_USES_RET,
    K,
    N_CODE_ADAPTER,
    N_CODE_CHG_RET,
    N_CODE_CHG_SIG,
    N_CODE_FUNC,
    N_CODE_TEST,
    CanvasV2,
    _pack,
    compute_code_impact_targets,
)

SKIP_DIRS = {".venv", "venv", "__pycache__", ".git", "node_modules", ".pytest_cache", "build", "dist", "kaggle"}
CLASS_BY_NAME = {
    "OK": CI_OK,
    "UPDATE_CALLSITE": CI_UPDATE_CALLSITE,
    "UPDATE_BODY": CI_UPDATE_BODY,
    "UPDATE_ADAPTER": CI_UPDATE_ADAPTER,
    "RUN_TEST": CI_RUN_TEST,
    "ROOT_CHANGE": CI_ROOT_CHANGE,
}


def _module_name(repo_root: str, file_path: str) -> str:
    rel = os.path.relpath(file_path, repo_root)
    no_ext = rel[:-3] if rel.endswith(".py") else rel
    parts = [p for p in no_ext.split(os.sep) if p and p != "__init__"]
    return ".".join(parts) if parts else "root"


def _is_test_symbol(file_path: str, func_name: str) -> bool:
    base = os.path.basename(file_path)
    return base.startswith("test_") or base.endswith("_test.py") or func_name.startswith("test_")


def _is_adapter_symbol(func_name: str, qname: str, extra_adapters: set[str]) -> bool:
    low = func_name.lower()
    return qname in extra_adapters or any(tok in low for tok in ("adapter", "wrapper", "shim"))


def _call_name(node: ast.Call) -> str | None:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return None


class _DefCollector(ast.NodeVisitor):
    """Collect qualified symbol names in one file."""

    def __init__(self, mod: str, file_path: str, extra_adapters: set[str]):
        self.mod = mod
        self.file_path = file_path
        self.extra_adapters = extra_adapters
        self.cls_stack: list[str] = []
        self.defs: list[tuple[str, int, ast.AST]] = []

    def visit_ClassDef(self, node: ast.ClassDef):
        self.cls_stack.append(node.name)
        self.generic_visit(node)
        self.cls_stack.pop()

    def _add_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef):
        parts = [self.mod] + self.cls_stack + [node.name]
        qname = ".".join(p for p in parts if p)
        if _is_test_symbol(self.file_path, node.name):
            role = N_CODE_TEST
        elif _is_adapter_symbol(node.name, qname, self.extra_adapters):
            role = N_CODE_ADAPTER
        else:
            role = N_CODE_FUNC
        self.defs.append((qname, role, node))

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self._add_fn(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        self._add_fn(node)


class _CallExtractor(ast.NodeVisitor):
    """Extract (target_name, uses_ret) calls inside a single function body."""

    def __init__(self):
        self.calls: list[tuple[str, bool]] = []
        self._stmt_expr_calls: set[int] = set()

    def visit_Expr(self, node: ast.Expr):
        if isinstance(node.value, ast.Call):
            self._stmt_expr_calls.add(id(node.value))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        name = _call_name(node)
        if name:
            uses_ret = id(node) not in self._stmt_expr_calls
            self.calls.append((name, uses_ret))
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        # Do not descend into nested functions as belonging to outer symbol
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        return


def extract_repo_graph(
    repo_dir: str,
    change_symbol: str,
    kind: str = "ret",
    adapters: list[str] | None = None,
) -> dict:
    """Parse Python repo into symbol list, edges, and packed CanvasV2 arrays."""
    repo_dir = os.path.abspath(repo_dir)
    extra_adapters = set(adapters or [])

    py_files = []
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        for fn in sorted(files):
            if fn.endswith(".py"):
                py_files.append(os.path.join(root, fn))

    symbols: list[str] = []
    roles: list[int] = []
    fn_asts: list[tuple[str, ast.AST]] = []
    short_to_idx: dict[str, list[int]] = defaultdict(list)
    qname_to_idx: dict[str, int] = {}

    for fp in py_files:
        try:
            src = open(fp, encoding="utf-8").read()
            tree = ast.parse(src, filename=fp)
        except (OSError, SyntaxError):
            continue
        mod = _module_name(repo_dir, fp)
        col = _DefCollector(mod, fp, extra_adapters)
        col.visit(tree)
        for qname, role, node in col.defs:
            if qname in qname_to_idx:
                continue
            idx = len(symbols)
            symbols.append(qname)
            roles.append(role)
            fn_asts.append((mod, node))
            qname_to_idx[qname] = idx
            short_to_idx[qname.split(".")[-1]].append(idx)

    if change_symbol not in qname_to_idx:
        cands = short_to_idx.get(change_symbol, [])
        if len(cands) == 1:
            change_symbol = symbols[cands[0]]
        else:
            raise ValueError(f"Symbol {change_symbol!r} not found uniquely in {repo_dir} (matches={len(cands)})")
    root_idx = qname_to_idx[change_symbol]

    # Collect raw directed edges; deduplicate (u, v) upgrading E_CALLS -> E_USES_RET
    pair_edge: dict[tuple[int, int], int] = {}
    test_pairs: set[tuple[int, int]] = set()
    for u_idx, (mod, node) in enumerate(fn_asts):
        ex = _CallExtractor()
        for stmt in getattr(node, "body", []):
            ex.visit(stmt)
        for callee_short, uses_ret in ex.calls:
            # Prefer same-module qualified match, else unique short name
            same_mod = f"{mod}.{callee_short}"
            if same_mod in qname_to_idx:
                v_idx = qname_to_idx[same_mod]
            else:
                matches = short_to_idx.get(callee_short, [])
                if len(matches) != 1:
                    continue
                v_idx = matches[0]
            if v_idx == u_idx:
                continue
            if roles[u_idx] == N_CODE_TEST:
                if roles[v_idx] != N_CODE_TEST:
                    test_pairs.add((u_idx, v_idx))
            else:
                if roles[v_idx] != N_CODE_TEST:
                    et = E_USES_RET if uses_ret else E_CALLS
                    prev = pair_edge.get((u_idx, v_idx))
                    if prev is None or (prev == E_CALLS and et == E_USES_RET):
                        pair_edge[(u_idx, v_idx)] = et

    # Pack within degree cap K - 1, prioritizing E_USES_RET then E_CALLS then E_TEST_OF
    deg = [0] * len(symbols)
    call_edges = []
    for (u, v), et in sorted(pair_edge.items(), key=lambda kv: (0 if kv[1] == E_USES_RET else 1, kv[0])):
        if deg[u] < K - 1 and deg[v] < K - 1:
            call_edges.append((u, v, et))
            deg[u] += 1
            deg[v] += 1

    test_edges = []
    for t_idx, v_idx in sorted(test_pairs):
        if deg[t_idx] < K - 1 and deg[v_idx] < K - 1:
            test_edges.append((t_idx, v_idx))
            deg[t_idx] += 1
            deg[v_idx] += 1

    roles_marked = list(roles)
    roles_marked[root_idx] = N_CODE_CHG_SIG if kind == "sig" else N_CODE_CHG_RET
    exact_targets = compute_code_impact_targets(roles_marked, call_edges, test_edges, root_idx)

    nbrs = [[] for _ in range(len(symbols))]
    for u, v, et in call_edges:
        rev = E_CALLED_BY if et == E_CALLS else E_RET_TO
        nbrs[u].append((v, et))
        nbrs[v].append((u, rev))
    for t_idx, v_idx in test_edges:
        nbrs[t_idx].append((v_idx, E_TEST_OF))
        nbrs[v_idx].append((t_idx, E_TESTED_BY))

    node_arr, nb_arr, nt_arr, tg_arr = _pack(roles_marked, nbrs, exact_targets)
    return {
        "symbols": symbols,
        "qname_to_idx": qname_to_idx,
        "root_idx": root_idx,
        "root_symbol": change_symbol,
        "kind": kind,
        "node": node_arr,
        "nbr": nb_arr,
        "etype": nt_arr,
        "exact_targets": exact_targets,
        "target_arr": tg_arr,
    }


@torch.no_grad()
def plan_impact(
    graph: dict,
    ckpt: str | None = None,
    clamps: dict[str, int] | None = None,
    max_iters: int = 256,
    sc_mode: str = "wsc",
) -> dict:
    """Predict impact using CanvasV2/baseline checkpoint (or exact solver fallback) + optional clamps."""
    symbols = graph["symbols"]
    iters_used = 0
    if ckpt is not None and os.path.exists(ckpt + ".pt"):
        from baselines_cv2 import build_graph_model

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        meta = json.load(open(ckpt + ".json"))
        arch = meta.get("arch", "canvas_v2")
        model = build_graph_model(
            arch=arch,
            d=meta.get("d"),
            heads=meta.get("heads", 6),
            use_maxpool=meta.get("use_maxpool", True),
            use_gate=meta.get("use_gate", True),
        ).to(dev).eval()
        model.load_state_dict(torch.load(ckpt + ".pt", map_location=dev, weights_only=True))

        node = torch.from_numpy(graph["node"]).long().unsqueeze(0).to(dev)
        nbr = torch.from_numpy(graph["nbr"]).long().unsqueeze(0).to(dev)
        et = torch.from_numpy(graph["etype"]).long().unsqueeze(0).to(dev)
        canvas = torch.full_like(node, C_MASK)
        if clamps:
            for sym, cls_id in clamps.items():
                if sym in graph["qname_to_idx"]:
                    cid = CLASS_BY_NAME[cls_id] if isinstance(cls_id, str) else int(cls_id)
                    canvas[0, graph["qname_to_idx"][sym]] = cid

        e = model.encode(node, canvas, nbr, et)
        s = model.init_state(1, node.shape[1], dev, e.dtype)
        last_pred, same = None, 0
        for it in range(4, max_iters + 1, 4):
            s_prev = s
            for _ in range(4):
                s = model.step(s, e, nbr, et)
            logits = model.readout(s, nbr, et)
            pred = logits.argmax(dim=-1)
            pred_np = pred[0].cpu().numpy()
            delta = float((s.float() - s_prev.float()).abs().amax().item())
            iters_used = it
            if last_pred is not None:
                if np.array_equal(pred_np, last_pred):
                    same += 1
                else:
                    same = 0
                if same >= 3 or (it >= 8 and delta < 1e-2):
                    last_pred = pred_np
                    break
            last_pred = pred_np

            if sc_mode != "std" and it % 16 == 0 and it < max_iters:
                probs = torch.softmax(logits.float(), dim=-1)
                conf, pmax = probs.max(dim=-1)
                if sc_mode == "sc":
                    fill = (canvas == C_MASK) & (conf > 0.95)
                    if fill.any():
                        canvas = torch.where(fill, pmax, canvas)
                        e = model.encode(node, canvas, nbr, et)
                elif sc_mode == "wsc":
                    fill = (canvas == C_MASK) & (conf > 0.95) & (pmax > 0)
                    if fill.any():
                        canvas = torch.where(fill, pmax, canvas)
                        e = model.encode(node, canvas, nbr, et)
                elif sc_mode == "resc":
                    new_canvas = torch.where(conf > 0.95, pmax, C_MASK)
                    if (new_canvas != canvas).any():
                        canvas = new_canvas
                        e = model.encode(node, canvas, nbr, et)
        preds = [int(x) for x in last_pred]
        solver_name = arch
    else:
        preds = list(graph["exact_targets"])
        if clamps:
            for sym, cls_id in clamps.items():
                if sym in graph["qname_to_idx"]:
                    cid = CLASS_BY_NAME[cls_id] if isinstance(cls_id, str) else int(cls_id)
                    preds[graph["qname_to_idx"][sym]] = cid
        solver_name = "exact_ast_solver"

    return {
        "solver": solver_name,
        "root": graph["root_symbol"],
        "kind": graph["kind"],
        "total_symbols": len(symbols),
        "iters": iters_used,
        "update_callsite": [symbols[i] for i, c in enumerate(preds) if c == CI_UPDATE_CALLSITE],
        "update_body": [symbols[i] for i, c in enumerate(preds) if c == CI_UPDATE_BODY],
        "update_adapter": [symbols[i] for i, c in enumerate(preds) if c == CI_UPDATE_ADAPTER],
        "run_tests": [symbols[i] for i, c in enumerate(preds) if c == CI_RUN_TEST],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--change", required=True)
    ap.add_argument("--kind", choices=["sig", "ret"], default="ret")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--adapters", nargs="*", default=[])
    ap.add_argument("--clamp", action="append", default=[], help="sym=CLASS_NAME")
    a = ap.parse_args()

    clamps = {}
    for item in a.clamp:
        sym, cls = item.split("=", 1)
        clamps[sym] = CLASS_BY_NAME[cls] if cls in CLASS_BY_NAME else int(cls)

    g = extract_repo_graph(a.repo, a.change, kind=a.kind, adapters=a.adapters)
    res = plan_impact(g, ckpt=a.ckpt, clamps=clamps)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
