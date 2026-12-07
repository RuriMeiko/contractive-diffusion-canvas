"""Mechanistic proof of the Silent-Relay Paradox on Canvas v2 (`code_impact`).

Compares `canvas_v2` (fp_weight=0.05) vs `cv2_nofp_12k` (fp_weight=0.0) across
structural node roles:
  - active_impact: target > 0 and node != N_CODE_TEST
  - silent_relay:  target == CI_OK (0) AND inside the behavioral `touched` call-cone
  - true_bg:       target == CI_OK (0) AND outside `touched`
  - affected_test: node == N_CODE_TEST and target == CI_RUN_TEST, stratified by
                   minimum silent-relay hop count d_relay in {0, 1, 2, 3, 4+}.

Measures at k in {8, 16, 32, 64, 128}:
  1. Hidden-state velocity ||s^(k) - s^(k-1)||_2 per role.
  2. Linear-probe AUROC & accuracy predicting `1[v in touched]` from s_v^(k)
     restricted strictly to `target[v] == CI_OK` nodes (50/50 graph split).
  3. `CI_RUN_TEST` recall stratified by d_relay.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import deque

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from canvas_v2 import (
    CI_OK,
    CI_RUN_TEST,
    C_MASK,
    C_NA,
    E_CALLED_BY,
    E_RET_TO,
    E_TEST_OF,
    N_CODE_TEST,
    N_PAD,
    CanvasV2,
    _resolve_amp,
    make_set,
)


def classify_graph_roles(node_row: np.ndarray, nbr_row: np.ndarray, et_row: np.ndarray, tgt_row: np.ndarray):
    """Return role IDs and relay hop distances for a single packed code_impact graph."""
    L = len(node_row)
    valid = node_row != N_PAD
    active = {i for i in range(L) if valid[i] and tgt_row[i] > 0 and node_row[i] != N_CODE_TEST}
    dist = {i: 0 for i in active}
    q = deque(active)
    while q:
        v = q.popleft()
        for k in range(nbr_row.shape[1]):
            et = int(et_row[v, k])
            if et in (E_CALLED_BY, E_RET_TO):
                u = int(nbr_row[v, k])
                if valid[u] and node_row[u] != N_CODE_TEST and u not in dist:
                    dist[u] = dist[v] + 1
                    q.append(u)

    # role: 0=pad, 1=active_impact, 2=silent_relay, 3=true_bg, 4=affected_test, 5=bg_test
    role = np.zeros(L, dtype=np.int8)
    d_relay = np.full(L, -1, dtype=np.int16)
    for i in range(L):
        if not valid[i]:
            continue
        if node_row[i] == N_CODE_TEST:
            if tgt_row[i] == CI_RUN_TEST:
                role[i] = 4
                hops = []
                for k in range(nbr_row.shape[1]):
                    if int(et_row[i, k]) == E_TEST_OF:
                        sym = int(nbr_row[i, k])
                        if sym in dist:
                            hops.append(dist[sym])
                d_relay[i] = min(hops) if hops else 0
            else:
                role[i] = 5
        elif i in active:
            role[i] = 1
        elif i in dist:
            role[i] = 2
            d_relay[i] = dist[i]
        else:
            role[i] = 3
    return role, d_relay


@torch.no_grad()
def probe_checkpoint(ckpt: str, sizes: list[int], count: int, ks: list[int], dev: torch.device):
    meta = json.load(open(ckpt + ".json"))
    model = CanvasV2(
        d=meta["d"], heads=meta["heads"],
        use_maxpool=meta.get("use_maxpool", True), use_gate=meta.get("use_gate", True),
    ).to(dev).eval()
    model.load_state_dict(torch.load(ckpt + ".pt", map_location=dev, weights_only=True))
    use_amp = _resolve_amp(dev, meta.get("amp", "auto"))
    k_set = set(ks)
    max_k = max(ks)

    out_summary = {}
    for size in sizes:
        ds = make_set("code_impact", [size], count, seed=9000 + size)
        N, L = ds["node"].shape
        roles_all = np.zeros((N, L), dtype=np.int8)
        d_relay_all = np.full((N, L), -1, dtype=np.int16)
        for i in range(N):
            roles_all[i], d_relay_all[i] = classify_graph_roles(
                ds["node"][i], ds["nbr"][i], ds["etype"][i], ds["target"][i]
            )

        # Accumulators per k
        vel_sum = {k: {r: 0.0 for r in (1, 2, 3, 4)} for k in ks}
        vel_cnt = {k: {r: 0 for r in (1, 2, 3, 4)} for k in ks}
        relay_hits = {k: {b: [0, 0] for b in ("0", "1", "2", "3", "4+")} for k in ks}
        probe_X = {k: [] for k in ks}
        probe_y = {k: [] for k in ks}
        probe_g = {k: [] for k in ks}
        exact_ok = {k: 0 for k in ks}

        ebs = 32 if L <= 150 else 16
        for i0 in range(0, N, ebs):
            i1 = min(N, i0 + ebs)
            node = torch.from_numpy(ds["node"][i0:i1]).long().to(dev)
            nbr = torch.from_numpy(ds["nbr"][i0:i1]).long().to(dev)
            et = torch.from_numpy(ds["etype"][i0:i1]).long().to(dev)
            target = torch.from_numpy(ds["target"][i0:i1]).long().to(dev)
            B = i1 - i0
            out_m = target >= 0
            canvas = torch.where(out_m, C_MASK, C_NA)

            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                e = model.encode(node, canvas, nbr, et)
                s = model.init_state(B, L, dev, e.dtype)
                for it in range(1, max_k + 1):
                    s_prev = s
                    s = model.step(s, e, nbr, et)
                    if it in k_set:
                        vel = (s.float() - s_prev.float()).norm(dim=-1).cpu().numpy()
                        s_np = s.float().cpu().numpy()
                        logits = model.readout(s, nbr, et)
                        pred_np = logits.argmax(dim=-1).cpu().numpy()
                        tgt_np = ds["target"][i0:i1]
                        out_np = tgt_np >= 0
                        exact_ok[it] += int(((pred_np == tgt_np) | ~out_np).all(axis=1).sum())

                        r_sub = roles_all[i0:i1]
                        d_sub = d_relay_all[i0:i1]
                        for r_id in (1, 2, 3, 4):
                            m = r_sub == r_id
                            if m.any():
                                vel_sum[it][r_id] += float(vel[m].sum())
                                vel_cnt[it][r_id] += int(m.sum())

                        # Collect CI_OK non-test nodes (silent_relay=1 vs true_bg=0) for probe
                        ok_m = (r_sub == 2) | (r_sub == 3)
                        if ok_m.any():
                            b_idx, l_idx = np.where(ok_m)
                            probe_X[it].append(s_np[b_idx, l_idx])
                            probe_y[it].append((r_sub[b_idx, l_idx] == 2).astype(np.int32))
                            probe_g[it].append(b_idx + i0)

                        # Affected test recall by d_relay
                        t_m = r_sub == 4
                        if t_m.any():
                            b_idx, l_idx = np.where(t_m)
                            for bi, li in zip(b_idx, l_idx):
                                dh = int(d_sub[bi, li])
                                bkt = str(dh) if dh <= 3 else "4+"
                                relay_hits[it][bkt][1] += 1
                                if pred_np[bi, li] == CI_RUN_TEST:
                                    relay_hits[it][bkt][0] += 1

        size_res = {}
        half = N // 2
        for k in ks:
            X = np.concatenate(probe_X[k], axis=0)
            y = np.concatenate(probe_y[k], axis=0)
            g = np.concatenate(probe_g[k], axis=0)
            tr = g < half
            va = g >= half
            clf = LogisticRegression(max_iter=300, C=1.0)
            clf.fit(X[tr], y[tr])
            probs = clf.predict_proba(X[va])[:, 1]
            auroc = float(roc_auc_score(y[va], probs))
            acc = float(((probs >= 0.5).astype(np.int32) == y[va]).mean())

            size_res[str(k)] = {
                "exact_acc": exact_ok[k] / N,
                "velocity": {
                    "active_impact": vel_sum[k][1] / max(vel_cnt[k][1], 1),
                    "silent_relay": vel_sum[k][2] / max(vel_cnt[k][2], 1),
                    "true_bg": vel_sum[k][3] / max(vel_cnt[k][3], 1),
                    "affected_test": vel_sum[k][4] / max(vel_cnt[k][4], 1),
                },
                "silent_relay_probe": {
                    "auroc": auroc,
                    "acc": acc,
                    "n_val_nodes": int(va.sum()),
                    "pos_rate": float(y[va].mean()),
                },
                "test_recall_by_d_relay": {
                    b: (hits / tot if tot > 0 else None)
                    for b, (hits, tot) in relay_hits[k].items()
                },
                "test_counts_by_d_relay": {b: tot for b, (_, tot) in relay_hits[k].items()},
            }
        out_summary[f"code_impact|{size}"] = size_res
    return out_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="remote_out/canvas_v2,remote_out/cv2_nofp_12k")
    ap.add_argument("--sizes", default="64,128,256")
    ap.add_argument("--count", type=int, default=150)
    ap.add_argument("--ks", default="8,16,32,64,128")
    ap.add_argument("--out", default="remote_out/silent_relay_probe.json")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sizes = [int(x) for x in a.sizes.split(",")]
    ks = [int(x) for x in a.ks.split(",")]

    results = {}
    for ckpt in a.ckpts.split(","):
        name = os.path.basename(ckpt)
        print(f"=== Probing {name} on {dev} ===", flush=True)
        res = probe_checkpoint(ckpt, sizes, a.count, ks, dev)
        results[name] = res
        for sk, kv in res.items():
            d64 = kv["64"]
            tr = d64["test_recall_by_d_relay"]
            tr_s = " ".join(f"d={b}:{(v if v is not None else -1):.3f}" for b, v in tr.items())
            print(
                f"  {sk:16s} @k=64 exact={d64['exact_acc']:.3f} "
                f"probe_auroc={d64['silent_relay_probe']['auroc']:.4f} "
                f"vel(relay/bg)={d64['velocity']['silent_relay']:.3f}/{d64['velocity']['true_bg']:.3f} | {tr_s}",
                flush=True,
            )

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
