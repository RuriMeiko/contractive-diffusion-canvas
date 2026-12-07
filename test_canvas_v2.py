"""Unit tests for Canvas v2 (Stage C): code_impact semantics, graph generators,
contractive norm stability, and CPET forward/backward training."""
import numpy as np
import torch

from canvas_v2 import (
    CI_OK,
    CI_ROOT_CHANGE,
    CI_RUN_TEST,
    CI_UPDATE_ADAPTER,
    CI_UPDATE_BODY,
    CI_UPDATE_CALLSITE,
    E_CALLS,
    E_USES_RET,
    GENS,
    K,
    N_CODE_ADAPTER,
    N_CODE_CHG_RET,
    N_CODE_CHG_SIG,
    N_CODE_FUNC,
    N_CODE_TEST,
    NODE_VOCAB,
    TRAIN_SIZES,
    CanvasV2,
    compute_code_impact_targets,
    cpet_step,
    make_set,
)


def test_code_impact_semantics():
    # Graph:
    # 0: root
    # 1: caller of 0 via E_CALLS (func)
    # 2: caller of 0 via E_USES_RET (func)
    # 3: caller of 2 via E_USES_RET (ADAPTER barrier)
    # 4: caller of 3 via E_USES_RET (func behind adapter)
    # 5: caller of 2 via E_CALLS (func, uses side-effect/call only, not ret)
    # 6: test of 1
    # 7: test of 4
    # 8: unrelated func
    # 9: test of 8
    call_edges = [
        (1, 0, E_CALLS),
        (2, 0, E_USES_RET),
        (3, 2, E_USES_RET),
        (4, 3, E_USES_RET),
        (5, 2, E_CALLS),
    ]
    test_edges = [(6, 1), (7, 4), (9, 8)]

    # Case 1: signature change at root 0 -> 1-hop direct callers only (1, 2), adapter 3 untouched
    roles_sig = [
        N_CODE_CHG_SIG, N_CODE_FUNC, N_CODE_FUNC, N_CODE_ADAPTER,
        N_CODE_FUNC, N_CODE_FUNC, N_CODE_TEST, N_CODE_TEST, N_CODE_FUNC, N_CODE_TEST,
    ]
    tg_sig = compute_code_impact_targets(roles_sig, call_edges, test_edges, root=0)
    assert tg_sig[0] == CI_ROOT_CHANGE
    assert tg_sig[1] == CI_UPDATE_CALLSITE
    assert tg_sig[2] == CI_UPDATE_CALLSITE
    assert tg_sig[3] == CI_OK
    assert tg_sig[4] == CI_OK
    assert tg_sig[5] == CI_OK
    assert tg_sig[6] == CI_RUN_TEST   # test of 1
    assert tg_sig[7] == CI_RUN_TEST   # 4 transitively calls 3->2->0 (affected)
    assert tg_sig[8] == CI_OK
    assert tg_sig[9] == CI_OK         # unrelated test stays OK

    # Case 1b: signature change directly called by an adapter -> adapter gets CI_UPDATE_ADAPTER
    roles_sig_adp = list(roles_sig)
    roles_sig_adp[1] = N_CODE_ADAPTER
    tg_sig_adp = compute_code_impact_targets(roles_sig_adp, call_edges, test_edges, root=0)
    assert tg_sig_adp[1] == CI_UPDATE_ADAPTER

    # Case 2: return-type change at root 0 -> propagates along E_USES_RET to 2 (BODY), stops at adapter 3
    roles_ret = [
        N_CODE_CHG_RET, N_CODE_FUNC, N_CODE_FUNC, N_CODE_ADAPTER,
        N_CODE_FUNC, N_CODE_FUNC, N_CODE_TEST, N_CODE_TEST, N_CODE_FUNC, N_CODE_TEST,
    ]
    tg_ret = compute_code_impact_targets(roles_ret, call_edges, test_edges, root=0)
    assert tg_ret[0] == CI_ROOT_CHANGE
    assert tg_ret[1] == CI_OK              # E_CALLS ignores return type
    assert tg_ret[2] == CI_UPDATE_BODY     # E_USES_RET propagates
    assert tg_ret[3] == CI_UPDATE_ADAPTER  # ADAPTER absorbs return change
    assert tg_ret[4] == CI_OK              # shielded behind adapter
    assert tg_ret[5] == CI_OK              # plain E_CALLS to 2 ignores return change
    assert tg_ret[6] == CI_RUN_TEST        # 1 calls root 0 at runtime, so test 6 runs
    assert tg_ret[7] == CI_RUN_TEST        # 4 calls 3->2->0 behaviorally
    assert tg_ret[9] == CI_OK              # unrelated test stays OK


def test_generators_shapes_and_bounds():
    rng = np.random.default_rng(7)
    for task in GENS:
        sizes = TRAIN_SIZES[task]
        ds = make_set(task, sizes, count=16, seed=11, procs=1)
        assert ds["node"].shape[0] == 16
        assert ds["nbr"].shape[2] == K
        assert ds["etype"].shape[2] == K
        L = ds["node"].shape[1]
        assert ((ds["node"] >= 0) & (ds["node"] < NODE_VOCAB)).all()
        assert ((ds["nbr"] >= 0) & (ds["nbr"] < L)).all()
        assert ((ds["target"] >= -1) & (ds["target"] < 10)).all()
        if task == "code_impact":
            assert (ds["target"] == CI_ROOT_CHANGE).sum() == 16
            assert ((ds["target"] > 0).sum(axis=1) >= 3).all()


def test_contractive_norm_bounded():
    torch.manual_seed(0)
    model = CanvasV2(d=48, heads=4, n_prelude=1, n_core=2, n_coda=1)
    ds = make_set("code_impact", [16], count=4, seed=3, procs=1)
    node = torch.from_numpy(ds["node"]).long()
    nbr = torch.from_numpy(ds["nbr"]).long()
    et = torch.from_numpy(ds["etype"]).long()
    canvas = torch.where(torch.from_numpy(ds["target"]) >= 0, 10, 11)
    e = model.encode(node, canvas, nbr, et)
    s = model.init_state(4, node.shape[1], node.device, e.dtype)
    for _ in range(64):
        s = model.step(s, e, nbr, et)
    assert torch.isfinite(s).all()
    rms = s.pow(2).mean(dim=-1).sqrt()
    assert (rms < 3.0).all() and (rms > 0.1).all()


def test_cpet_loss_and_grads():
    torch.manual_seed(1)
    model = CanvasV2(d=48, heads=4, n_prelude=1, n_core=2, n_coda=1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    ds = make_set("code_impact", [16], count=8, seed=5, procs=1)
    node = torch.from_numpy(ds["node"]).long()
    nbr = torch.from_numpy(ds["nbr"]).long()
    et = torch.from_numpy(ds["etype"]).long()
    target = torch.from_numpy(ds["target"]).long()

    losses = []
    for step in range(6):
        opt.zero_grad()
        loss, metrics = cpet_step(model, node, nbr, et, target, r1=6, grad_iters=4, grad_iters_2=2)
        assert torch.isfinite(loss)
        loss.backward()
        if step == 0:
            for name in ("emb_node.weight", "emb_canvas.weight", "core.gate_proj.weight",
                         "core.blocks.0.ek", "core.blocks.0.ev", "core.blocks.0.o_proj.weight",
                         "coda.0.o_proj.weight"):
                p = dict(model.named_parameters())[name]
                assert p.grad is not None and p.grad.abs().sum() > 0, f"zero grad on {name}"
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0]


def test_baselines_params_norms_and_grads():
    from baselines_cv2 import build_graph_model

    ds = make_set("code_impact", [16], count=4, seed=9, procs=1)
    node = torch.from_numpy(ds["node"]).long()
    nbr = torch.from_numpy(ds["nbr"]).long()
    et = torch.from_numpy(ds["etype"]).long()
    target = torch.from_numpy(ds["target"]).long()
    canvas = torch.where(target >= 0, 10, 11)

    for arch in ("canvas_v2", "ff_gt", "dt_recall", "nar_mpnn"):
        model_full = build_graph_model(arch=arch)
        n_params = sum(p.numel() for p in model_full.parameters())
        assert 2.05e6 <= n_params <= 2.20e6, f"{arch} param count {n_params} out of [2.05M, 2.20M]"

        # Small model for fast 64-step norm & gradient sanity check
        torch.manual_seed(0)
        small = build_graph_model(arch=arch, d=48, heads=4)
        e = small.encode(node, canvas, nbr, et)
        s = small.init_state(4, node.shape[1], node.device, e.dtype)
        for _ in range(64):
            s = small.step(s, e, nbr, et)
        assert torch.isfinite(s).all(), f"{arch} produced non-finite state at 64 steps"
        if arch != "ff_gt":
            rms = s.pow(2).mean(dim=-1).sqrt()
            assert (rms < 3.0).all() and (rms > 0.1).all(), f"{arch} norm out of bounds"

        small.zero_grad()
        loss, _ = cpet_step(small, node, nbr, et, target, r1=6, grad_iters=3, grad_iters_2=2, self_cond_prob=0.5)
        assert torch.isfinite(loss)
        loss.backward()
        zero_grads = [
            name for name, p in small.named_parameters()
            if p.requires_grad and (p.grad is None or p.grad.abs().sum().item() == 0.0)
        ]
        # Unused vocab rows in emb_node/emb_canvas/ek/ev/emb_e can be zero on a single mini-batch,
        # but all linear projections and norm weights must have non-zero gradients.
        bad = [n for n in zero_grads if not any(k in n for k in ("emb_", ".ek", ".ev"))]
        assert not bad, f"{arch} zero grads on {bad}"


def test_eval_batch_vectorized_parity():
    from canvas_v2 import C_MASK, C_NA, _eval_batch

    torch.manual_seed(123)
    model = CanvasV2(d=48, heads=4, n_prelude=1, n_core=2, n_coda=1).eval()
    ds = make_set("deps", [16], count=8, seed=17, procs=1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    node = torch.from_numpy(ds["node"]).long().to(dev)
    nbr = torch.from_numpy(ds["nbr"]).long().to(dev)
    et = torch.from_numpy(ds["etype"]).long().to(dev)
    target = torch.from_numpy(ds["target"]).long().to(dev)
    checkpoints = [8, 16, 32]

    # Reference numpy logic (matching pre-vectorized _eval_batch)
    @torch.no_grad()
    def ref_eval(sc_mode):
        B, L = node.shape
        out = target >= 0
        canvas = torch.where(out, C_MASK, C_NA)
        e = model.encode(node, canvas, nbr, et)
        s = model.init_state(B, L, dev, e.dtype)
        accs = {c: 0 for c in checkpoints}
        done_at = np.full(B, -1)
        pred_halt = np.zeros((B, L), np.int64)
        last_pred = None
        same = np.zeros(B, int)
        tgt_np = target.cpu().numpy()
        out_np = out.cpu().numpy()
        for it in range(4, 33, 4):
            s_prev = s
            for _ in range(4):
                s = model.step(s, e, nbr, et)
            logits = model.readout(s, nbr, et)
            probs = torch.softmax(logits.float(), dim=-1)
            pred_np = logits.argmax(dim=-1).cpu().numpy()
            delta = (s.float() - s_prev.float()).abs().amax(dim=(1, 2)).cpu().numpy()
            if last_pred is not None:
                unchanged = (pred_np == last_pred).all(axis=1)
                same = np.where(unchanged, same + 1, 0)
                newly = ((same >= 3) | ((it >= 8) & (delta < 1e-2))) & (done_at < 0)
                done_at[newly] = it
                pred_halt[newly] = pred_np[newly]
            last_pred = pred_np
            if it in accs:
                accs[it] = int(((pred_np == tgt_np) | ~out_np).all(axis=1).sum())
            if sc_mode == "sc" and it % 16 == 0 and it < 32:
                conf, pmax = probs.max(dim=-1)
                fill = (canvas == C_MASK) & (conf > 0.95)
                if fill.any():
                    canvas = torch.where(fill, pmax, canvas)
                    e = model.encode(node, canvas, nbr, et)
        pred_halt[done_at < 0] = last_pred[done_at < 0]
        done_at[done_at < 0] = 32
        ok_h = int(((pred_halt == tgt_np) | ~out_np).all(axis=1).sum())
        return accs, ok_h, done_at

    for mode in ("std", "sc"):
        torch.manual_seed(77)
        a_ref, h_ref, d_ref = ref_eval(mode)
        torch.manual_seed(77)
        a_vec, h_vec, d_vec = _eval_batch(model, node, nbr, et, target, checkpoints, dev, use_amp=False, sc_mode=mode)
        assert a_vec == a_ref and h_vec == h_ref and np.array_equal(d_vec, d_ref)

    # Smoke test wsc and resc modes
    for mode in ("wsc", "resc"):
        torch.manual_seed(77)
        a_m, h_m, d_m = _eval_batch(model, node, nbr, et, target, checkpoints, dev, use_amp=False, sc_mode=mode)
        assert set(a_m.keys()) == set(checkpoints) and len(d_m) == 8
