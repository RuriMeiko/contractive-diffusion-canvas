"""Zero-shot real Python repository topology-transfer benchmark for Canvas v2.

Extracts real AST symbol call graphs from open-source Python packages via `code_graph.py`,
samples non-trivial change roots (`sum(exact_target > 0) >= 3` for both `sig` and `ret`),
and evaluates models trained ONLY on 12-32 node synthetic graphs directly on real software
repositories (typically 60-600 symbols) without any fine-tuning.

  python eval_real_repos.py --ckpts remote_out/canvas_v2,remote_out/cv2_nofp_12k \
      --out remote_out/real_repos_eval.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random

import numpy as np
import torch

from baselines_cv2 import build_graph_model
from canvas_v2 import (
    C_MASK,
    E_CALLED_BY,
    E_CALLS,
    E_RET_TO,
    E_TESTED_BY,
    E_TEST_OF,
    E_USES_RET,
    K,
    N_CODE_CHG_RET,
    N_CODE_CHG_SIG,
    N_CODE_TEST,
    _pack,
    _resolve_amp,
    compute_code_impact_targets,
)
from code_graph import SKIP_DIRS, _CallExtractor, _DefCollector, _module_name


def parse_repo_base(repo_dir: str) -> dict:
    """Parse a Python repository once into symbols, roles, call_edges, test_edges, and adjacency."""
    import ast
    from collections import defaultdict

    repo_dir = os.path.abspath(repo_dir)
    py_files = []
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        for fn in sorted(files):
            if fn.endswith(".py"):
                py_files.append(os.path.join(root, fn))

    symbols, roles, fn_asts = [], [], []
    short_to_idx = defaultdict(list)
    qname_to_idx = {}
    for fp in py_files:
        try:
            src = open(fp, encoding="utf-8").read()
            tree = ast.parse(src, filename=fp)
        except (OSError, SyntaxError):
            continue
        mod = _module_name(repo_dir, fp)
        col = _DefCollector(mod, fp, set())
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

    pair_edge = {}
    test_pairs = set()
    for u_idx, (mod, node) in enumerate(fn_asts):
        ex = _CallExtractor()
        for stmt in getattr(node, "body", []):
            ex.visit(stmt)
        for callee_short, uses_ret in ex.calls:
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
            elif roles[v_idx] != N_CODE_TEST:
                et = E_USES_RET if uses_ret else E_CALLS
                prev = pair_edge.get((u_idx, v_idx))
                if prev is None or (prev == E_CALLS and et == E_USES_RET):
                    pair_edge[(u_idx, v_idx)] = et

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

    nbrs = [[] for _ in range(len(symbols))]
    for u, v, et in call_edges:
        rev = E_CALLED_BY if et == E_CALLS else E_RET_TO
        nbrs[u].append((v, et))
        nbrs[v].append((u, rev))
    for t_idx, v_idx in test_edges:
        nbrs[t_idx].append((v_idx, E_TEST_OF))
        nbrs[v_idx].append((t_idx, E_TESTED_BY))

    return {
        "symbols": symbols,
        "roles": roles,
        "call_edges": call_edges,
        "test_edges": test_edges,
        "nbrs": nbrs,
    }


def sample_repo_tasks(repo_name: str, repo_dir: str, max_tasks: int = 30, seed: int = 42) -> list[dict]:
    base = parse_repo_base(repo_dir)
    V = len(base["symbols"])
    if V < 20:
        return []
    candidates = []
    for root_idx in range(V):
        if base["roles"][root_idx] == N_CODE_TEST:
            continue
        for kind in ("sig", "ret"):
            rm = list(base["roles"])
            rm[root_idx] = N_CODE_CHG_SIG if kind == "sig" else N_CODE_CHG_RET
            tg = compute_code_impact_targets(rm, base["call_edges"], base["test_edges"], root_idx)
            n_pos = sum(1 for x in tg if x > 0)
            if n_pos >= 3:
                node_arr, nb_arr, nt_arr, tg_arr = _pack(rm, base["nbrs"], tg)
                candidates.append({
                    "repo": repo_name,
                    "nodes": V,
                    "root_symbol": base["symbols"][root_idx],
                    "kind": kind,
                    "n_pos": n_pos,
                    "node": node_arr,
                    "nbr": nb_arr,
                    "etype": nt_arr,
                    "target": tg_arr,
                })
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:max_tasks]


@torch.no_grad()
def eval_model_on_tasks(model, tasks: list[dict], dev: torch.device, use_amp: bool, sc_mode: str = "sc", max_iters: int = 128) -> dict:
    exact_ok = 0
    node_ok, node_tot = 0, 0
    tp, fp, fn = 0, 0, 0

    for item in tasks:
        node = torch.from_numpy(item["node"]).long().unsqueeze(0).to(dev)
        nbr = torch.from_numpy(item["nbr"]).long().unsqueeze(0).to(dev)
        et = torch.from_numpy(item["etype"]).long().unsqueeze(0).to(dev)
        target = item["target"]
        canvas = torch.full_like(node, C_MASK)

        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
            e = model.encode(node, canvas, nbr, et)
            s = model.init_state(1, node.shape[1], dev, e.dtype)
            last_pred, same = None, 0
            for it in range(4, max_iters + 1, 4):
                s_prev = s
                for _ in range(4):
                    s = model.step(s, e, nbr, et)
                logits = model.readout(s, nbr, et)
                pred = logits.argmax(dim=-1)
                delta = float((s.float() - s_prev.float()).abs().amax().item())
                if last_pred is not None:
                    if torch.equal(pred, last_pred):
                        same += 1
                    else:
                        same = 0
                    if same >= 3 or (it >= 8 and delta < 1e-2):
                        last_pred = pred
                        break
                last_pred = pred
                if sc_mode != "std" and it % 16 == 0 and it < max_iters:
                    probs = torch.softmax(logits.float(), dim=-1)
                    conf, pmax = probs.max(dim=-1)
                    if sc_mode == "sc":
                        fill = (canvas == C_MASK) & (conf > 0.95)
                        if fill.any():
                            canvas = torch.where(fill, pmax, canvas)
                            e = model.encode(node, canvas, nbr, et)
                    elif sc_mode == "resc":
                        nc = torch.where(conf > 0.95, pmax, C_MASK)
                        if (nc != canvas).any():
                            canvas = nc
                            e = model.encode(node, canvas, nbr, et)

        pred_np = last_pred[0].cpu().numpy()
        exact_ok += int(np.array_equal(pred_np, target))
        node_ok += int((pred_np == target).sum())
        node_tot += len(target)
        # Positive-impact exact-class TP/FP/FN
        pos_t = target > 0
        pos_p = pred_np > 0
        tp += int((pos_t & (pred_np == target)).sum())
        fp += int((pos_p & (pred_np != target)).sum())
        fn += int((pos_t & (pred_np != target)).sum())

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "n_tasks": len(tasks),
        "nodes": tasks[0]["nodes"] if tasks else 0,
        "exact_match": exact_ok / max(len(tasks), 1),
        "node_acc": node_ok / max(node_tot, 1),
        "pos_precision": prec,
        "pos_recall": rec,
        "pos_f1": f1,
    }


def discover_default_repos(lab_root: str) -> list[tuple[str, str]]:
    sp_dirs = glob.glob(os.path.join(lab_root, ".venv/lib/python*/site-packages"))
    sp = sp_dirs[0] if sp_dirs else ""
    candidates = [("loopdiff-lab", lab_root)]
    for pkg in ("click", "h11", "charset_normalizer", "dateutil", "jinja2", "jsonschema"):
        p = os.path.join(sp, pkg)
        if sp and os.path.isdir(p):
            candidates.append((pkg, p))
    return candidates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="remote_out/canvas_v2,remote_out/cv2_nofp_12k")
    ap.add_argument("--max-tasks", type=int, default=30)
    ap.add_argument("--sc-modes", default="std,sc,resc")
    ap.add_argument("--max-iters", type=int, default=128)
    ap.add_argument("--out", default="remote_out/real_repos_eval.json")
    a = ap.parse_args()

    lab_root = os.path.dirname(os.path.abspath(__file__))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    repos = discover_default_repos(lab_root)
    repo_tasks = {}
    for name, path in repos:
        ts = sample_repo_tasks(name, path, max_tasks=a.max_tasks, seed=42)
        if ts:
            repo_tasks[name] = ts
            print(f"Repo {name:20s}: {ts[0]['nodes']:4d} symbols, {len(ts):2d} non-trivial change tasks", flush=True)

    sc_modes = [m.strip() for m in a.sc_modes.split(",") if m.strip()]
    results = {}
    for ckpt in a.ckpts.split(","):
        cname = os.path.basename(ckpt)
        meta = json.load(open(ckpt + ".json"))
        model = build_graph_model(
            arch=meta.get("arch", "canvas_v2"),
            d=meta.get("d"),
            heads=meta.get("heads", 6),
            use_maxpool=meta.get("use_maxpool", True),
            use_gate=meta.get("use_gate", True),
        ).to(dev).eval()
        model.load_state_dict(torch.load(ckpt + ".pt", map_location=dev, weights_only=True))
        use_amp = _resolve_amp(dev, meta.get("amp", "auto"))

        results[cname] = {}
        for mode in sc_modes:
            per_repo = {}
            all_tasks = []
            for rname, ts in repo_tasks.items():
                per_repo[rname] = eval_model_on_tasks(model, ts, dev, use_amp, sc_mode=mode, max_iters=a.max_iters)
                all_tasks.extend(ts)
            overall = eval_model_on_tasks(model, all_tasks, dev, use_amp, sc_mode=mode, max_iters=a.max_iters)
            results[cname][mode] = {"overall": overall, "per_repo": per_repo}
            print(
                f"{cname:16s} [{mode:4s}] OVERALL ({overall['n_tasks']} tasks): "
                f"exact={overall['exact_match']*100:5.1f}% node={overall['node_acc']*100:5.2f}% "
                f"pos_F1={overall['pos_f1']*100:5.1f}%",
                flush=True,
            )

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
