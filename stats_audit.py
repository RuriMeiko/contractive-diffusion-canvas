#!/usr/bin/env python3
"""Comprehensive Statistical, Parameter, FLOPs/NFE, and Seed-Variance Audit.

Reads all experimental JSON artifacts across Stage C, Stage A, and Stage T
(plus any newly landed upgrade JSONs when re-run), computes exact 10,000-resample
bootstrap 95% confidence intervals, exact total vs. active parameter counts,
FLOPs/NFE budgets, seed variance tables, and discrepancy checks, and writes a
machine-readable summary to `stats_summary.json`.

Usage:
    cd <repo-root>
    .venv/bin/python stats_audit.py
"""
from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "stats_summary.json"
N_BOOT = 10_000
BOOT_SEED = 2027


# ---------------------------------------------------------------------------
# Bootstrap & statistical helpers
# ---------------------------------------------------------------------------
def bootstrap_proportion_ci(
    p: float,
    n: int,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact nonparametric bootstrap 95% CI from k = round(p * n) Bernoulli trials.

    Since a binary outcome vector x in {0,1}^n with sum(x) = k is exchangeable,
    resampling n observations with replacement from x is distributionally
    identical to drawing K* ~ Binomial(n, k/n) and taking K*/n.
    Also reports Wilson score 95% CI as an analytical cross-check for p in {0, 1}.
    """
    if n <= 0:
        return {"p": p, "k": 0, "n": 0, "ci_lo": None, "ci_hi": None, "wilson_lo": None, "wilson_hi": None}
    k = int(round(p * n))
    k = max(0, min(n, k))
    p_hat = k / n
    rng = np.random.default_rng(seed)
    draws = rng.binomial(n, p_hat, size=n_boot) / float(n)
    lo = float(np.quantile(draws, alpha / 2.0))
    hi = float(np.quantile(draws, 1.0 - alpha / 2.0))

    # Wilson score interval (especially informative when p_hat == 0 or 1 where bootstrap width is 0)
    z = 1.959963984540054
    denom = 1.0 + (z * z) / n
    center = (p_hat + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat)) / n + (z * z) / (4.0 * n * n))
    w_lo = max(0.0, center - half)
    w_hi = min(1.0, center + half)

    return {
        "p": round(p_hat, 6),
        "k": k,
        "n": n,
        "ci_lo": round(lo, 6),
        "ci_hi": round(hi, 6),
        "half_width": round(0.5 * (hi - lo), 6),
        "wilson_lo": round(w_lo, 6),
        "wilson_hi": round(w_hi, 6),
    }


def bootstrap_diff_proportions(
    p1: float,
    n1: int,
    p2: float,
    n2: int,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED + 1,
) -> dict[str, Any]:
    """Independent two-sample bootstrap 95% CI for delta = p2 - p1 and two-sided p-value."""
    k1 = max(0, min(n1, int(round(p1 * n1))))
    k2 = max(0, min(n2, int(round(p2 * n2))))
    ph1, ph2 = k1 / n1, k2 / n2
    rng = np.random.default_rng(seed)
    d1 = rng.binomial(n1, ph1, size=n_boot) / float(n1)
    d2 = rng.binomial(n2, ph2, size=n_boot) / float(n2)
    diff = d2 - d1
    lo, hi = float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))

    # Two-proportion pooled z-test (and permutation-free analytical p-value)
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2), 1e-12))
    z_stat = (ph2 - ph1) / se
    # Complementary error function for two-sided normal p-value
    p_val = math.erfc(abs(z_stat) / math.sqrt(2.0))
    return {
        "p1": round(ph1, 6),
        "n1": n1,
        "p2": round(ph2, 6),
        "n2": n2,
        "delta": round(ph2 - ph1, 6),
        "ci_lo": round(lo, 6),
        "ci_hi": round(hi, 6),
        "z_stat": round(z_stat, 4),
        "p_value_2sided": float(f"{p_val:.4e}"),
    }


def _binom_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided Binomial(n, 0.5) p-value: 2 * min(P(X<=k), P(X>=k)), capped at 1."""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def paired_mcnemar_bootstrap(
    hits1: list[int | bool],
    hits2: list[int | bool],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED + 7,
) -> dict[str, Any]:
    """Exact paired McNemar test + paired bootstrap 95% CI on identical items."""
    a1 = np.asarray(hits1, dtype=np.int8)
    a2 = np.asarray(hits2, dtype=np.int8)
    assert a1.shape == a2.shape and a1.ndim == 1
    n = int(len(a1))
    b = int(((a1 == 0) & (a2 == 1)).sum())  # gained (0 -> 1)
    c = int(((a1 == 1) & (a2 == 0)).sum())  # lost   (1 -> 0)
    n11 = int(((a1 == 1) & (a2 == 1)).sum())
    n00 = int(((a1 == 0) & (a2 == 0)).sum())
    p1 = float(a1.mean())
    p2 = float(a2.mean())
    delta = p2 - p1

    # Exact McNemar p-value (two-sided Binomial on discordant pairs b + c)
    p_exact = _binom_two_sided_p(b, b + c)
    # Continuity-corrected McNemar chi2
    chi2_cc = ((abs(b - c) - 1.0) ** 2) / (b + c) if (b + c) > 0 and abs(b - c) >= 1 else 0.0
    p_chi2_cc = math.erfc(math.sqrt(chi2_cc / 2.0)) if chi2_cc > 0 else 1.0

    # Paired bootstrap on per-item difference d_i = a2_i - a1_i in {-1, 0, +1}
    d = (a2 - a1).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_deltas = d[idx].mean(axis=1)
    lo, hi = float(np.quantile(boot_deltas, 0.025)), float(np.quantile(boot_deltas, 0.975))

    return {
        "n": n,
        "p1": round(p1, 6),
        "p2": round(p2, 6),
        "delta": round(delta, 6),
        "paired_boot_ci_lo": round(lo, 6),
        "paired_boot_ci_hi": round(hi, 6),
        "discordant_0to1": b,
        "discordant_1to0": c,
        "concordant_11": n11,
        "concordant_00": n00,
        "mcnemar_exact_p_2sided": float(f"{p_exact:.4e}"),
        "mcnemar_chi2_cc": round(chi2_cc, 4),
        "mcnemar_chi2_cc_p": float(f"{p_chi2_cc:.4e}"),
    }


def cochran_q_test(
    hits_matrix: list[list[int | bool]],
    cond_names: list[str],
    n_perm: int = N_BOOT,
    seed: int = BOOT_SEED + 13,
) -> dict[str, Any]:
    """Cochran's Q test across M matched binary conditions + permutation p-value + linear trend test."""
    # X shape: [N_items, M_conds]
    X = np.asarray(hits_matrix, dtype=np.float64).T
    N, M = X.shape
    C = X.sum(axis=0)  # column totals [M]
    R = X.sum(axis=1)  # row totals [N]
    T = float(C.sum())
    denom = M * T - float((R * R).sum())
    if denom <= 0:
        Q = 0.0
    else:
        Q = float((M - 1) * (M * float((C * C).sum()) - T * T) / denom)

    # Exact chi2 survival via scipy if available, else permutation p-value
    p_asymp = None
    try:
        from scipy.stats import chi2
        p_asymp = float(chi2.sf(Q, df=M - 1))
    except Exception:
        pass

    # Row-wise exact permutation test (keeps each item's row sum R_i invariant)
    rng = np.random.default_rng(seed)
    # Only items with 0 < R_i < M contribute to permutation variance
    active_rows = X[(R > 0) & (R < M)]
    n_act = active_rows.shape[0]
    weights = np.linspace(-1.0, 1.0, M)  # monotone linear contrast across ordered conditions
    obs_trend = float(np.dot(C / N, weights))

    if n_act > 0 and denom > 0:
        q_ge = 0
        tr_ge = 0
        tr_2s = 0
        for _ in range(n_perm):
            # Permute columns independently within each active row
            keys = rng.random((n_act, M))
            order = np.argsort(keys, axis=1)
            perm = np.take_along_axis(active_rows, order, axis=1)
            # Add back constant all-1 rows (each adds 1 to every column, doesn't affect Q or centered trend)
            n_all1 = int((R == M).sum())
            Cp = perm.sum(axis=0) + n_all1
            Qp = (M - 1) * (M * float((Cp * Cp).sum()) - T * T) / denom
            if Qp >= Q - 1e-12:
                q_ge += 1
            tr_p = float(np.dot(Cp / N, weights))
            if tr_p >= obs_trend - 1e-12:
                tr_ge += 1
            if abs(tr_p) >= abs(obs_trend) - 1e-12:
                tr_2s += 1
        p_perm = (q_ge + 1) / (n_perm + 1)
        p_trend_1s = (tr_ge + 1) / (n_perm + 1)
        p_trend_2s = (tr_2s + 1) / (n_perm + 1)
    else:
        p_perm = 1.0
        p_trend_1s = 1.0
        p_trend_2s = 1.0

    return {
        "n_items": N,
        "n_conditions": M,
        "conditions": cond_names,
        "rates": [round(float(c / N), 6) for c in C],
        "n_discordant_items": n_act,
        "cochran_Q": round(Q, 4),
        "df": M - 1,
        "p_asymp_chi2": float(f"{p_asymp:.4e}") if p_asymp is not None else None,
        "p_perm": float(f"{p_perm:.4e}"),
        "monotone_trend_perm_p_1sided": float(f"{p_trend_1s:.4e}"),
        "monotone_trend_perm_p_2sided": float(f"{p_trend_2s:.4e}"),
    }


def seed_stats(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    std_sample = float(arr.std(ddof=1)) if n > 1 else 0.0
    std_pop = float(arr.std(ddof=0))
    return {
        "n_seeds": n,
        "values": [round(float(x), 6) for x in arr],
        "mean": round(mean, 6),
        "std_sample": round(std_sample, 6),
        "std_pop": round(std_pop, 6),
        "min": round(float(arr.min()), 6),
        "max": round(float(arr.max()), 6),
        "range": round(float(arr.max() - arr.min()), 6),
    }


def load_json(rel_path: str) -> Any | None:
    p = ROOT / rel_path
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 1. Exact Parameter Counts (Total vs Active)
# ---------------------------------------------------------------------------
def audit_parameter_counts() -> dict[str, Any]:
    from baselines_cv2 import DEFAULT_D, build_graph_model
    from inline_canvas_v2 import InlineCanvasV2
    from text_canvas import TextContractiveCore

    stage_c = {}
    for arch in ["canvas_v2", "ff_gt", "dt_recall", "nar_mpnn"]:
        m = build_graph_model(arch)
        tot = sum(p.numel() for p in m.parameters())
        stage_c[arch] = {
            "d": DEFAULT_D[arch],
            "total_params": tot,
            "active_params": tot,
            "active_pct": 100.0,
            "total_M": round(tot / 1e6, 4),
            "active_M": round(tot / 1e6, 4),
            "notes": (
                "4 non-recurrent GraphCoreBlock layers with Dual Attention+MaxPool"
                if arch == "ff_gt"
                else "100% active parameters"
            ),
        }

    # Ablations of CanvasV2: exact inactive parameter audit
    m_nomp = build_graph_model("canvas_v2", use_maxpool=False)
    tot_cv2 = sum(p.numel() for p in m_nomp.parameters())
    # In GraphCoreBlock, o_proj is Linear(2*d, d); second half multiplies zeros when use_maxpool=False
    d_cv2 = DEFAULT_D["canvas_v2"]
    n_blocks_cv2 = 1 + 2 + 1  # prelude + core + coda
    inactive_nomp = n_blocks_cv2 * (d_cv2 * d_cv2)
    stage_c["canvas_v2_no_maxpool"] = {
        "d": d_cv2,
        "total_params": tot_cv2,
        "active_params": tot_cv2 - inactive_nomp,
        "inactive_params": inactive_nomp,
        "active_pct": round(100.0 * (tot_cv2 - inactive_nomp) / tot_cv2, 2),
        "total_M": round(tot_cv2 / 1e6, 4),
        "active_M": round((tot_cv2 - inactive_nomp) / 1e6, 4),
        "notes": "Second half of o_proj (4*d^2=147,456 weights) multiplies zero tensor y_max.",
    }

    m_nogate = build_graph_model("canvas_v2", use_gate=False)
    inactive_nogate = (
        sum(p.numel() for p in m_nogate.core.gate_proj.parameters())
        + sum(p.numel() for p in m_nogate.core.norm_c.parameters())
    )
    stage_c["canvas_v2_no_gate"] = {
        "d": d_cv2,
        "total_params": tot_cv2,
        "active_params": tot_cv2 - inactive_nogate,
        "inactive_params": inactive_nogate,
        "active_pct": round(100.0 * (tot_cv2 - inactive_nogate) / tot_cv2, 2),
        "total_M": round(tot_cv2 / 1e6, 4),
        "active_M": round((tot_cv2 - inactive_nogate) / 1e6, 4),
        "notes": "core.gate_proj (110,784) + core.norm_c (192) bypassed when use_gate=False.",
    }

    # Stage A: InlineCanvasV2
    ic2 = InlineCanvasV2(d_llm=1024, d_canvas=256, heads=8, n_local=28, n_reg=4, n_core=2)
    ic2_tot = sum(p.numel() for p in ic2.parameters())
    ic2_train_only = (
        sum(p.numel() for p in ic2.step_head.parameters())
        + sum(p.numel() for p in ic2.jepa_pred.parameters())
    )
    stage_a = {
        "inline_canvas_v2": {
            "total_params": ic2_tot,
            "train_only_heads": ic2_train_only,
            "inference_active_params": ic2_tot - ic2_train_only,
            "total_M": round(ic2_tot / 1e6, 4),
            "inference_active_M": round((ic2_tot - ic2_train_only) / 1e6, 4),
        }
    }

    # Stage T: TextContractiveCore (+ mask_emb) & Qwen3-0.6B + LoRA
    tc = TextContractiveCore(d_llm=1024, d_canvas=512, heads=8, n_core=2)
    tc_core_tot = sum(p.numel() for p in tc.parameters())
    mask_emb_p = 1024
    tc_tot = tc_core_tot + mask_emb_p

    inactive_tc_nodraft = sum(p.numel() for p in tc.tok_norm.parameters()) + sum(
        p.numel() for p in tc.tok_proj.parameters()
    )
    inactive_tc_nogate = (
        sum(p.numel() for p in tc.gate_proj.parameters())
        + sum(p.numel() for p in tc.norm_c.parameters())
        + sum(p.numel() for p in tc.norm_e.parameters())
    )
    inactive_tc_nomax = 2 * (512 * 512)

    qwen_info: dict[str, Any] = {}
    try:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoConfig, AutoModelForCausalLM

        cfg = AutoConfig.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
        with torch.device("meta"):
            base = AutoModelForCausalLM.from_config(cfg)
            qwen_tot = sum(p.numel() for p in set(base.parameters()))
            qwen_emb = base.model.embed_tokens.weight.numel()
            qwen_non_emb = qwen_tot - qwen_emb

            m_lora_t = get_peft_model(
                base,
                LoraConfig(
                    r=32,
                    lora_alpha=64,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    lora_dropout=0.05,
                    bias="none",
                    task_type="CAUSAL_LM",
                ),
            )
            lora_t = sum(p.numel() for p in m_lora_t.parameters() if p.requires_grad)

        with torch.device("meta"):
            base2 = AutoModelForCausalLM.from_config(cfg)
            m_lora_a = get_peft_model(
                base2,
                LoraConfig(
                    r=16,
                    lora_alpha=32,
                    target_modules=["q_proj", "v_proj", "o_proj"],
                    layers_to_transform=list(range(14, 28)),
                    lora_dropout=0.05,
                    bias="none",
                    task_type="CAUSAL_LM",
                ),
            )
            lora_a = sum(p.numel() for p in m_lora_a.parameters() if p.requires_grad)

        qwen_info = {
            "qwen3_06b_unique_params": qwen_tot,
            "qwen3_06b_unique_M": round(qwen_tot / 1e6, 4),
            "qwen3_06b_embed_tied_params": qwen_emb,
            "qwen3_06b_non_embed_params": qwen_non_emb,
            "stage_t_lora_r32_params": lora_t,
            "stage_t_lora_r32_M": round(lora_t / 1e6, 4),
            "stage_a_lora_r16_upper14_params": lora_a,
            "stage_a_lora_r16_upper14_M": round(lora_a / 1e6, 4),
            "stage_t_total_trainable_params": lora_t + tc_tot,
            "stage_t_total_trainable_M": round((lora_t + tc_tot) / 1e6, 4),
            "stage_t_total_system_params": qwen_tot + lora_t + tc_tot,
            "stage_t_total_system_M": round((qwen_tot + lora_t + tc_tot) / 1e6, 4),
        }
    except Exception as exc:
        qwen_info = {"error": str(exc)}

    stage_t = {
        "text_contractive_core_plus_mask_emb": {
            "total_params": tc_tot,
            "core_only_params": tc_core_tot,
            "mask_emb_params": mask_emb_p,
            "total_M": round(tc_tot / 1e6, 4),
            "ablation_active_params": {
                "tc_abl_full": tc_tot,
                "tc_abl_nodraft": tc_tot - inactive_tc_nodraft,
                "tc_abl_nogate": tc_tot - inactive_tc_nogate,
                "tc_abl_nomaxpool": tc_tot - inactive_tc_nomax,
                "tc_abl_fp005": tc_tot,
            },
        },
        **qwen_info,
    }

    # Optional: MidLayerQwenTextCanvas if created by staget-upgrade
    if (ROOT / "mid_text_canvas.py").exists():
        try:
            import importlib
            mtc = importlib.import_module("mid_text_canvas")
            if hasattr(mtc, "MidLayerTextContractiveCore"):
                mc = mtc.MidLayerTextContractiveCore(d_llm=1024, d_canvas=512, heads=8, n_core=2)
                mc_tot = sum(p.numel() for p in mc.parameters()) + 1024  # + mask_emb
                jepa_p = sum(p.numel() for p in mc.jepa_proj.parameters()) if hasattr(mc, "jepa_proj") else 0
                stage_t["mid_layer_core_plus_mask_emb"] = {
                    "total_params": mc_tot,
                    "jepa_train_only_params": jepa_p,
                    "inference_active_params": mc_tot - jepa_p,
                    "total_M": round(mc_tot / 1e6, 4),
                    "inference_active_M": round((mc_tot - jepa_p) / 1e6, 4),
                }
        except Exception as exc:
            stage_t["mid_layer_core_audit_note"] = str(exc)

    return {"stage_c": stage_c, "stage_a": stage_a, "stage_t": stage_t}


# ---------------------------------------------------------------------------
# 2. Exact FLOPs and NFE Comparisons
# ---------------------------------------------------------------------------
def audit_flops_and_nfe() -> dict[str, Any]:
    """Analytical FLOPs (2 * MACs) & NFE budgets for Stage C and Stage T."""
    # --- Stage C (graph of L nodes, max degree K_deg=12) ---
    def graph_block_flops(L: int, d: int, K_deg: int, kind: str) -> float:
        inter = 8 * d // 3
        ffn = 2.0 * L * (d * 2 * inter + inter * d)
        if kind == "dual":  # GraphCoreBlock: qkv(3d) + o_proj(2d->d) + local attn(L*K*d*2)
            proj = 2.0 * L * (d * 3 * d + 2 * d * d)
            attn = 4.0 * L * K_deg * d
            return proj + attn + ffn
        if kind == "attn":  # AttnOnlyBlock: qkv(3d) + o_proj(d->d) + local attn
            proj = 2.0 * L * (d * 3 * d + d * d)
            attn = 4.0 * L * K_deg * d
            return proj + attn + ffn
        if kind == "mpnn":  # MPNNBlock: w_src + w_dst + w_upd (on L) + w_msg (on L*K)
            proj = 2.0 * L * (3 * d * d) + 2.0 * L * K_deg * (d * d)
            return proj + ffn
        raise ValueError(kind)

    K_deg = 12
    stage_c_flops = {}
    for L in (128, 256, 512):
        # CanvasV2 (d=192): prelude(1 dual) + step(in_proj d^2 + 2 dual + gate 3d^2) + readout(1 dual + head 10d)
        cv2_enc = graph_block_flops(L, 192, K_deg, "dual")
        cv2_step = 2.0 * L * (192 * 192 + 3 * 192 * 192) + 2.0 * graph_block_flops(L, 192, K_deg, "dual")
        cv2_read = graph_block_flops(L, 192, K_deg, "dual") + 2.0 * L * 192 * 10

        # ff_gt (d=198): encode(4 dual), step=0, readout=head(10d)
        ff_enc = 4.0 * graph_block_flops(L, 198, K_deg, "dual")
        ff_read = 2.0 * L * 198 * 10

        # dt_recall (d=204): prelude(1 attn), step(recall_proj 2d^2 + 2 attn), readout(1 attn + head)
        dt_enc = graph_block_flops(L, 204, K_deg, "attn")
        dt_step = 2.0 * L * (2 * 204 * 204) + 2.0 * graph_block_flops(L, 204, K_deg, "attn")
        dt_read = graph_block_flops(L, 204, K_deg, "attn") + 2.0 * L * 204 * 10

        # nar_mpnn (d=204): prelude(1 mpnn), step(in_comb 2d^2 + 2 mpnn), readout(1 mpnn + head)
        nar_enc = graph_block_flops(L, 204, K_deg, "mpnn")
        nar_step = 2.0 * L * (2 * 204 * 204) + 2.0 * graph_block_flops(L, 204, K_deg, "mpnn")
        nar_read = graph_block_flops(L, 204, K_deg, "mpnn") + 2.0 * L * 204 * 10

        stage_c_flops[f"L={L}"] = {
            "canvas_v2_step_MFLOPs": round(cv2_step / 1e6, 2),
            "canvas_v2_r512_GFLOPs": round((cv2_enc + 512 * cv2_step + cv2_read) / 1e9, 3),
            "canvas_v2_halt50_GFLOPs": round((cv2_enc + 50 * cv2_step + cv2_read) / 1e9, 3),
            "ff_gt_1pass_MFLOPs": round((ff_enc + ff_read) / 1e6, 2),
            "ff_gt_resc32enc_GFLOPs": round((32 * ff_enc + 32 * ff_read) / 1e9, 3),
            "dt_recall_step_MFLOPs": round(dt_step / 1e6, 2),
            "dt_recall_r512_GFLOPs": round((dt_enc + 512 * dt_step + dt_read) / 1e9, 3),
            "nar_mpnn_step_MFLOPs": round(nar_step / 1e6, 2),
            "nar_mpnn_r512_GFLOPs": round((nar_enc + 512 * nar_step + nar_read) / 1e9, 3),
            "note_nar_mpnn_edge_cost": "NARMaxMPNN computes w_msg on all L*K_deg=12L edges per block, making per-step FLOPs ~1.79x higher than CanvasV2 despite matched 2.12M params.",
        }

    # --- Stage T (Qwen3-0.6B: P=128 prompt, M=128 canvas, S=256 total) ---
    P, M = 128, 128
    S = P + M
    n_layers = 28
    d_llm = 1024
    n_heads = 16
    n_kv = 8
    hd = 128
    inter_llm = 3072
    vocab = 151_936

    # Linear params per Qwen3-0.6B layer
    layer_lin_params = (
        d_llm * (n_heads * hd)          # q_proj
        + d_llm * (n_kv * hd)           # k_proj
        + d_llm * (n_kv * hd)           # v_proj
        + (n_heads * hd) * d_llm        # o_proj
        + 3 * d_llm * inter_llm         # gate, up, down
    )
    qwen_lin_total = n_layers * layer_lin_params  # 440,401,920
    # Attention active pairs in Shift-1 mask: prompt causal P*(P+1)/2 + canvas full M*S
    active_pairs_bidir = P * (P + 1) / 2.0 + M * S
    qwen_attn_flops_1nfe = n_layers * 4.0 * active_pairs_bidir * (n_heads * hd)
    qwen_lin_flops_1nfe = 2.0 * qwen_lin_total * S
    lm_head_flops_M = 2.0 * M * d_llm * vocab
    backbone_1nfe_flops = qwen_lin_flops_1nfe + qwen_attn_flops_1nfe + lm_head_flops_M

    # TextContractiveCore per inner step k (d_c=512, n_core=2, active_read + draft_fb)
    dc = 512
    inter_c = 8 * dc // 3  # 1365
    # One-time prepare_context: proj_in (M*d_llm*dc) + read_k,read_v (2*P*d_llm*dc)
    core_prep_flops = 2.0 * (M * d_llm * dc + 2 * P * d_llm * dc)
    # Per-step linear FLOPs: read_q + read_out + tok_proj + core_in + 2*(qkv 3dc^2 + o 2dc^2 + ffn 3*dc*inter_c) + gate 3dc^2 + w_out(dc*d_llm)
    block_c_lin = 2.0 * M * (5 * dc * dc + 3 * dc * inter_c)
    step_c_lin = (
        2.0 * M * (dc * dc + dc * dc + d_llm * dc + dc * dc + 3 * dc * dc + dc * d_llm)
        + 2.0 * block_c_lin
    )
    step_c_attn = 4.0 * M * P * dc + 2.0 * 4.0 * M * M * dc  # active_read cross + 2 self-attn
    # NOTE: draft feedback calls decode_logits(h_prev) (lm_head on all M slots) for it = 2..K!
    core_k4_flops = core_prep_flops + 4.0 * (step_c_lin + step_c_attn) + 3.0 * lm_head_flops_M
    core_k4_nodraft_flops = core_prep_flops + 4.0 * (step_c_lin + step_c_attn)

    # Autoregressive Qwen3-0.6B baseline with KV-cache (prefill P=128, decode M=128)
    ar_prefill = 2.0 * qwen_lin_total * P + n_layers * 4.0 * (P * (P + 1) / 2.0) * (n_heads * hd)
    ar_decode_lin = M * (2.0 * qwen_lin_total + 2.0 * d_llm * vocab)
    ar_decode_attn = n_layers * 4.0 * sum(P + t for t in range(1, M + 1)) * (n_heads * hd)
    ar_total_flops = ar_prefill + ar_decode_lin + ar_decode_attn

    # Load empirical elapsed_s from text_canvas_decode_modes.json & text_canvas_main_eval.json
    dm = load_json("colab_out/text_canvas_decode_modes.json")
    me = load_json("colab_out/text_canvas_main_eval.json")

    def _elapsed(d: dict | None, key: str) -> float | None:
        if d and "grid" in d and key in d["grid"]:
            return d["grid"][key].get("elapsed_s")
        return None

    stage_t_modes = {
        "ar_kv_cache_128tok": {
            "backbone_nfes_fullseq_equiv": 1.0,
            "sequential_steps": 129,
            "total_GFLOPs_P128_M128": round(ar_total_flops / 1e9, 2),
            "note": "Memory-bandwidth bound (128 sequential single-token steps), cannot satisfy right-hand clamped suffixes without rejection/FIM re-training.",
        },
        "global_sc_T1_K0": {
            "backbone_nfes": 1,
            "inner_K": 0,
            "total_GFLOPs_P128_M128": round(1 * backbone_1nfe_flops / 1e9, 2),
            "eval_suite_elapsed_s": _elapsed(me, "T1_K0"),
        },
        "global_sc_T8_K0": {
            "backbone_nfes": 8,
            "inner_K": 0,
            "total_GFLOPs_P128_M128": round(8 * backbone_1nfe_flops / 1e9, 2),
            "eval_suite_elapsed_s": _elapsed(me, "T8_K0"),
        },
        "global_sc_T8_K4": {
            "backbone_nfes": 8,
            "inner_K": 4,
            "total_GFLOPs_P128_M128": round(8 * (backbone_1nfe_flops + core_k4_flops) / 1e9, 2),
            "eval_suite_elapsed_s": _elapsed(me, "T8_K4"),
        },
        "global_sc_T32_K0": {
            "backbone_nfes": 32,
            "inner_K": 0,
            "total_GFLOPs_P128_M128": round(32 * backbone_1nfe_flops / 1e9, 2),
            "eval_suite_elapsed_s": _elapsed(dm, "global_sc_T32_K0"),
        },
        "global_sc_T32_K4": {
            "backbone_nfes": 32,
            "inner_K": 4,
            "total_GFLOPs_P128_M128": round(32 * (backbone_1nfe_flops + core_k4_flops) / 1e9, 2),
            "eval_suite_elapsed_s": _elapsed(dm, "global_sc_T32_K4"),
        },
        "block_sc_B16_S8_K0": {
            "backbone_nfes_max": 64,
            "inner_K": 0,
            "total_GFLOPs_max_no_kvcache": round(64 * backbone_1nfe_flops / 1e9, 2),
            "eval_suite_elapsed_s": _elapsed(dm, "block_sc_T8_K0"),
            "note": "Up to 8 blocks * 8 steps = 64 NFEs (early-stops after EOS block; empirical runtime 276.9s = 1.75x global_sc T=32 -> ~56 realized NFEs).",
        },
        "block_resc_B16_S8_K0": {
            "backbone_nfes_max": 96,
            "inner_K": 0,
            "total_GFLOPs_max_no_kvcache": round(96 * backbone_1nfe_flops / 1e9, 2),
            "eval_suite_elapsed_s": _elapsed(dm, "block_resc_T8_K0"),
            "note": "Up to 8 blocks * (8 + 2*2 repair) = 96 NFEs (empirical runtime 407.6s = 1.47x block_sc_T8_K0, 2.58x global_sc_T32_K0).",
        },
        "block_resc_B16_S8_K4": {
            "backbone_nfes_max": 96,
            "inner_K": 4,
            "total_GFLOPs_max_no_kvcache": round(96 * (backbone_1nfe_flops + core_k4_flops) / 1e9, 2),
            "eval_suite_elapsed_s": _elapsed(dm, "block_resc_T8_K4"),
            "note": "Empirical runtime 634.2s = 1.56x block_resc_T8_K0; matches analytical +47% per-NFE overhead caused mainly by 3 extra lm_head calls (119.5 GFLOPs) inside draft feedback!",
        },
    }

    # MidLayerQwenTextCanvas (Layer 14): draft_fb calls lm_head ONLY on masked slots (avg ~50% of M during unmasking)
    mid_core_k4_50mask_flops = (
        core_prep_flops
        + 4.0 * (step_c_lin + step_c_attn + 2.0 * M * dc * d_llm)  # + draft_to_emb
        + 3.0 * (0.5 * lm_head_flops_M)
    )

    return {
        "stage_c": stage_c_flops,
        "stage_t_unit_costs": {
            "backbone_1nfe_GFLOPs_P128_M128": round(backbone_1nfe_flops / 1e9, 2),
            "lm_head_M128_GFLOPs": round(lm_head_flops_M / 1e9, 2),
            "core_K4_with_draft_fb_GFLOPs": round(core_k4_flops / 1e9, 2),
            "core_K4_no_draft_fb_GFLOPs": round(core_k4_nodraft_flops / 1e9, 2),
            "core_K4_overhead_vs_backbone_pct": round(100.0 * core_k4_flops / backbone_1nfe_flops, 2),
            "core_K4_nodraft_overhead_pct": round(100.0 * core_k4_nodraft_flops / backbone_1nfe_flops, 2),
            "mid_layer_core_K4_50pct_mask_GFLOPs": round(mid_core_k4_50mask_flops / 1e9, 2),
            "mid_layer_core_K4_50pct_mask_overhead_pct": round(100.0 * mid_core_k4_50mask_flops / backbone_1nfe_flops, 2),
            "note_mid_layer_draft_lm_head": (
                "mid_text_canvas.py:218 runs lm_head only on currently masked slots N_m (~50% avg over unmasking), "
                "halving inner-step draft lm_head FLOPs vs Post-Layer-28 (+26% vs +47% analytical, matching empirical +15.6% to +26.6% latency)."
            ),
        },
        "stage_t_modes": stage_t_modes,
    }


# ---------------------------------------------------------------------------
# 3. Stage C Audit (3-seed variance, external baselines, OOD resc, probe, real repos)
# ---------------------------------------------------------------------------
def audit_stage_c() -> dict[str, Any]:
    out: dict[str, Any] = {}

    # 3A. CanvasV2 4k 3-seed variance (fp=0.05 vs fp=0.0)
    full_paths = [
        ("s0_3060_bf16", "remote_out/abl_cv2_full_eval.json"),
        ("s1_T4_fp32", "kaggle_out/cv2_seeds/ckpt/cv2_full_s1_eval.json"),
        ("s2_T4_fp32", "kaggle_out/cv2_seeds/ckpt/cv2_full_s2_eval.json"),
    ]
    nofp_paths = [
        ("s0_3060_bf16", "remote_out/abl_cv2_no_fp_eval.json"),
        ("s1_T4_fp32", "kaggle_out/cv2_seeds/ckpt/cv2_nofp_s1_eval.json"),
        ("s2_T4_fp32", "kaggle_out/cv2_seeds/ckpt/cv2_nofp_s2_eval.json"),
    ]
    full_js = [(lbl, load_json(p)) for lbl, p in full_paths]
    nofp_js = [(lbl, load_json(p)) for lbl, p in nofp_paths]

    tasks_sc = [
        "maze|10|sc",
        "maze|15|sc",
        "add|96|sc",
        "deps|128|sc",
        "deps|256|sc",
        "deps|512|sc",
        "code_impact|128|sc",
        "code_impact|256|sc",
    ]
    seed_audit = {}
    for t in tasks_sc:
        f_r512 = [d[t]["acc"]["512"] for _, d in full_js if d and t in d]
        n_r512 = [d[t]["acc"]["512"] for _, d in nofp_js if d and t in d]
        f_halt = [d[t]["halt_acc"] for _, d in full_js if d and t in d]
        n_halt = [d[t]["halt_acc"] for _, d in nofp_js if d and t in d]
        deltas = [b - a for a, b in zip(f_r512, n_r512)]
        seed_audit[t] = {
            "fp005_r512": seed_stats(f_r512),
            "fp000_r512": seed_stats(n_r512),
            "fp005_halt": seed_stats(f_halt),
            "fp000_halt": seed_stats(n_halt),
            "paired_delta_r512": seed_stats(deltas),
            "fp0_wins_all_seeds_r512": all(b > a for a, b in zip(f_r512, n_r512)),
            "min_nofp_ge_max_full": min(n_r512) >= max(f_r512),
        }
    out["canvas_v2_4k_3seed_audit"] = {
        "n_eval_per_seed": 200,
        "hardware_precision_confound": "seed 0 trained on RTX 3060 (bf16); seeds 1 & 2 trained on Kaggle T4 (fp32); sample std uses ddof=1.",
        "tasks": seed_audit,
    }

    # 3B. Stage C 4-way ablations (4k, s0, n=200)
    abl_models = {
        "abl_cv2_full": "remote_out/abl_cv2_full_eval.json",
        "abl_cv2_no_maxpool": "remote_out/abl_cv2_no_maxpool_eval.json",
        "abl_cv2_no_gate": "remote_out/abl_cv2_no_gate_eval.json",
        "abl_cv2_no_fp": "remote_out/abl_cv2_no_fp_eval.json",
    }
    abl_out = {}
    for name, path in abl_models.items():
        d = load_json(path)
        if not d:
            continue
        abl_out[name] = {}
        for t in ["maze|10|sc", "maze|15|sc", "deps|128|sc", "deps|256|sc", "deps|512|sc", "code_impact|128|sc", "code_impact|256|sc"]:
            if t in d:
                abl_out[name][t] = {
                    "r512": bootstrap_proportion_ci(d[t]["acc"]["512"], 200),
                    "halt": bootstrap_proportion_ci(d[t]["halt_acc"], 200),
                    "halt_iters": round(d[t]["halt_iters"], 2),
                }
    out["canvas_v2_4way_ablation_4k_n200"] = abl_out

    # 3C. Stage C External Baselines (4k, s0, n=200)
    ext_models = {
        "ff_gt_s0": "colab_out/ff_gt_s0_eval.json",
        "dt_full_s0": "colab_out/dt_full_s0_eval.json",
        "dt_nofp_s0": "colab_out/dt_nofp_s0_eval.json",
        "nar_full_s0": "colab_out/nar_full_s0_eval.json",
        "nar_nofp_s0": "colab_out/nar_nofp_s0_eval.json",
    }
    ext_out = {}
    for name, path in ext_models.items():
        d = load_json(path)
        if not d:
            continue
        ext_out[name] = {}
        for base_t in ["maze|10", "add|96", "deps|128", "deps|256", "deps|512", "code_impact|128", "code_impact|256"]:
            ext_out[name][base_t] = {}
            for suf in ["", "|sc", "|resc"]:
                k = base_t + suf
                if k in d:
                    lbl = suf[1:] if suf else "std"
                    ext_out[name][base_t][lbl] = {
                        "r64": bootstrap_proportion_ci(d[k]["acc"]["64"], 200),
                        "r512": bootstrap_proportion_ci(d[k]["acc"]["512"], 200),
                        "halt": bootstrap_proportion_ci(d[k]["halt_acc"], 200),
                        "halt_iters": round(d[k]["halt_iters"], 2),
                    }
    out["external_baselines_4k_s0_n200"] = ext_out

    # 3D. Stage C 12k comparison (canvas_v2 vs cv2_nofp_12k, n=300)
    c12_full = load_json("remote_out/canvas_v2_eval.json")
    c12_nofp = load_json("remote_out/cv2_nofp_12k_eval.json")
    if c12_full and c12_nofp:
        comp12 = {}
        for t in ["maze|10|sc", "maze|15|sc", "maze|20|sc", "add|96|sc", "deps|128|sc", "deps|256|sc", "deps|512|sc", "code_impact|128|sc", "code_impact|256|sc"]:
            comp12[t] = {
                "fp005_r512": bootstrap_proportion_ci(c12_full[t]["acc"]["512"], 300),
                "fp000_r512": bootstrap_proportion_ci(c12_nofp[t]["acc"]["512"], 300),
                "fp005_halt": bootstrap_proportion_ci(c12_full[t]["halt_acc"], 300),
                "fp000_halt": bootstrap_proportion_ci(c12_nofp[t]["halt_acc"], 300),
                "diff_r512": bootstrap_diff_proportions(
                    c12_full[t]["acc"]["512"], 300, c12_nofp[t]["acc"]["512"], 300
                ),
            }
        out["canvas_v2_12k_n300"] = comp12

    # 3E. 16x OOD Reversible SC (cv2_nofp_12k_sc_ood.json, n=100, max_iters=128)
    ood = load_json("remote_out/cv2_nofp_12k_sc_ood.json")
    if ood:
        ood_out = {"n_eval": 100, "max_iters": 128, "benchmarks": {}}
        for base_t in ["deps|256", "deps|512", "code_impact|256", "code_impact|512"]:
            ood_out["benchmarks"][base_t] = {}
            for suf in ["", "|wsc", "|sc", "|resc"]:
                k = base_t + suf
                if k in ood:
                    lbl = suf[1:] if suf else "std"
                    ood_out["benchmarks"][base_t][lbl] = {
                        "r128": bootstrap_proportion_ci(ood[k]["acc"]["128"], 100),
                        "halt": bootstrap_proportion_ci(ood[k]["halt_acc"], 100),
                        "halt_iters": round(ood[k]["halt_iters"], 2),
                    }
            # Pairwise sc -> resc significance
            ood_out["benchmarks"][base_t]["diff_sc_to_resc_halt"] = bootstrap_diff_proportions(
                ood[base_t + "|sc"]["halt_acc"], 100, ood[base_t + "|resc"]["halt_acc"], 100
            )
            ood_out["benchmarks"][base_t]["diff_std_to_resc_halt"] = bootstrap_diff_proportions(
                ood[base_t]["halt_acc"], 100, ood[base_t + "|resc"]["halt_acc"], 100
            )
        out["ood_16x_resc_n100"] = ood_out

    # 3F. Mechanistic Silent-Relay Probe (n=150 graphs)
    srp = load_json("remote_out/silent_relay_probe.json")
    if srp:
        probe_out = {}
        for sz in ["code_impact|64", "code_impact|128", "code_impact|256"]:
            probe_out[sz] = {}
            for mname in ["canvas_v2", "cv2_nofp_12k"]:
                v64 = srp[mname][sz]["64"]
                vel = v64["velocity"]
                n_d4 = v64["test_counts_by_d_relay"]["4+"]
                probe_out[sz][mname] = {
                    "exact_acc_k64": bootstrap_proportion_ci(v64["exact_acc"], 150),
                    "probe_auroc_k64": round(v64["silent_relay_probe"]["auroc"], 6),
                    "probe_acc_k64": bootstrap_proportion_ci(
                        v64["silent_relay_probe"]["acc"], v64["silent_relay_probe"]["n_val_nodes"]
                    ),
                    "d_relay_4plus_recall_k64": bootstrap_proportion_ci(
                        v64["test_recall_by_d_relay"]["4+"], n_d4
                    ),
                    "vel_silent_relay": round(vel["silent_relay"], 6),
                    "vel_true_bg": round(vel["true_bg"], 6),
                    "velocity_snr": round(vel["silent_relay"] / vel["true_bg"], 4),
                }
            probe_out[sz]["diff_exact_k64"] = bootstrap_diff_proportions(
                srp["canvas_v2"][sz]["64"]["exact_acc"],
                150,
                srp["cv2_nofp_12k"][sz]["64"]["exact_acc"],
                150,
            )
            probe_out[sz]["diff_d4plus_k64"] = bootstrap_diff_proportions(
                srp["canvas_v2"][sz]["64"]["test_recall_by_d_relay"]["4+"],
                srp["canvas_v2"][sz]["64"]["test_counts_by_d_relay"]["4+"],
                srp["cv2_nofp_12k"][sz]["64"]["test_recall_by_d_relay"]["4+"],
                srp["cv2_nofp_12k"][sz]["64"]["test_counts_by_d_relay"]["4+"],
            )
        out["silent_relay_probe_k64_n150"] = probe_out

    # 3G. Zero-Shot Real Python Repositories AST Benchmark (n=209 tasks)
    rr = load_json("remote_out/real_repos_eval.json")
    if rr:
        rr_out = {}
        for mname, modes in rr.items():
            rr_out[mname] = {}
            for mode, data in modes.items():
                ov = data["overall"]
                per = {}
                for rname, rv in data["per_repo"].items():
                    per[rname] = {
                        "nodes": rv["nodes"],
                        "n_tasks": rv["n_tasks"],
                        "exact_match": bootstrap_proportion_ci(rv["exact_match"], rv["n_tasks"]),
                        "node_acc": round(rv["node_acc"], 6),
                        "pos_precision": round(rv["pos_precision"], 6),
                        "pos_recall": round(rv["pos_recall"], 6),
                        "pos_f1": round(rv["pos_f1"], 6),
                    }
                rr_out[mname][mode] = {
                    "overall_exact_match": bootstrap_proportion_ci(ov["exact_match"], ov["n_tasks"]),
                    "overall_node_acc": round(ov["node_acc"], 6),
                    "overall_pos_precision": round(ov["pos_precision"], 6),
                    "overall_pos_recall": round(ov["pos_recall"], 6),
                    "overall_pos_f1": round(ov["pos_f1"], 6),
                    "per_repo": per,
                }
        rr_out["diff_canvas_v2_vs_nofp_resc_exact"] = bootstrap_diff_proportions(
            rr["cv2_nofp_12k"]["resc"]["overall"]["exact_match"],
            rr["cv2_nofp_12k"]["resc"]["overall"]["n_tasks"],
            rr["canvas_v2"]["resc"]["overall"]["exact_match"],
            rr["canvas_v2"]["resc"]["overall"]["n_tasks"],
        )
        out["real_repos_zero_shot_n209"] = rr_out

    # 3H. Auto-detect newly generated Stage C upgrade JSONs (from @stagec-rigor)
    cv2_resc_files = [
        ("s0", "kaggle_out/stagec_rigor/ckpt/cv2_nofp_s0_resc_eval.json"),
        ("s1", "kaggle_out/stagec_rigor/ckpt/cv2_nofp_s1_resc_eval.json"),
        ("s2", "kaggle_out/stagec_rigor/ckpt/cv2_nofp_s2_resc_eval.json"),
    ]
    cv2_resc_js = [(lbl, load_json(p)) for lbl, p in cv2_resc_files]
    if all(d is not None for _, d in cv2_resc_js):
        resc_audit = {}
        for t in [
            "maze|10|resc", "maze|15|resc", "add|96|resc",
            "deps|128|resc", "deps|256|resc", "deps|512|resc",
            "code_impact|128|resc", "code_impact|256|resc",
        ]:
            if all(t in d for _, d in cv2_resc_js):
                resc_audit[t] = {
                    "r512": seed_stats([d[t]["acc"]["512"] for _, d in cv2_resc_js]),
                    "halt": seed_stats([d[t]["halt_acc"] for _, d in cv2_resc_js]),
                }
        out["upgrade_cv2_nofp_4k_3seed_resc"] = resc_audit

    s3_new = load_json("remote_out/stagec_3seed_summary.json")
    if s3_new is not None:
        out["upgrade_stagec_3seed_summary"] = s3_new
    rr_new = load_json("remote_out/real_repos_all_baselines.json")
    if rr_new is not None:
        rr_new_cis: dict[str, Any] = {
            "total_tasks": rr_new.get("total_tasks", 209),
            "repos": rr_new.get("repos", {}),
            "group_summaries": rr_new.get("group_summaries", {}),
            "models": {},
            "pairwise_tests": {},
        }
        models_dict = rr_new.get("models", {})
        for mname, mdata in models_dict.items():
            if not isinstance(mdata, dict) or "modes" not in mdata:
                continue
            rr_new_cis["models"][mname] = {
                "arch": mdata.get("arch"),
                "fp_weight": mdata.get("fp_weight"),
                "steps": mdata.get("steps"),
                "modes": {},
            }
            for mode, data in mdata["modes"].items():
                if isinstance(data, dict) and "overall" in data:
                    ov = data["overall"]
                    rr_new_cis["models"][mname]["modes"][mode] = {
                        "overall_exact_match": bootstrap_proportion_ci(ov["exact_match"], int(ov["n_tasks"])),
                        "overall_node_acc": round(ov["node_acc"], 6),
                        "overall_pos_precision": round(ov["pos_precision"], 6),
                        "overall_pos_recall": round(ov["pos_recall"], 6),
                        "overall_pos_f1": round(ov["pos_f1"], 6),
                    }
        # Key pairwise tests (resc mode, n=209)
        if "ff_gt_s0" in models_dict:
            ff_em = models_dict["ff_gt_s0"]["modes"]["resc"]["overall"]["exact_match"]
            for cmp_name in ("dt_full_s0", "nar_full_s0", "canvas_v2_12k", "cv2_nofp_12k"):
                if cmp_name in models_dict:
                    c_em = models_dict[cmp_name]["modes"]["resc"]["overall"]["exact_match"]
                    rr_new_cis["pairwise_tests"][f"ff_gt_to_{cmp_name}_resc"] = bootstrap_diff_proportions(
                        ff_em, 209, c_em, 209
                    )
        if "canvas_v2_12k" in models_dict and "cv2_nofp_12k" in models_dict:
            rr_new_cis["pairwise_tests"]["cv2_12k_nofp_to_fp005_resc"] = bootstrap_diff_proportions(
                models_dict["cv2_nofp_12k"]["modes"]["resc"]["overall"]["exact_match"],
                209,
                models_dict["canvas_v2_12k"]["modes"]["resc"]["overall"]["exact_match"],
                209,
            )
        out["upgrade_real_repos_all_baselines"] = rr_new_cis

    return out


# ---------------------------------------------------------------------------
# 4. Stage A Audit (InlineCanvasV2 CE scaling + HumanEval Pass@1 CIs)
# ---------------------------------------------------------------------------
def audit_stage_a() -> dict[str, Any]:
    out: dict[str, Any] = {}

    ce_files = {
        "gpu_v2_p1_full": "kaggle_out/v2_gpu/ckpt/gpu_v2_p1_v2_eval.json",
        "gpu_v2_p2_lora": "kaggle_out/v2_gpu/ckpt/gpu_v2_p2_v2_eval.json",
        "abl_no_active": "kaggle_out/v2_ablation/ckpt/abl_no_active_v2_eval.json",
        "abl_no_jepa": "kaggle_out/v2_ablation/ckpt/abl_no_jepa_v2_eval.json",
        "inline_agent_mix_v1": "remote_out/inline_agent_mix_eval.json",
    }
    ce_summary = {}
    for name, p in ce_files.items():
        d = load_json(p)
        if not d:
            continue
        k0 = d["k0"]["ce"]
        k1 = d["k1"]["ce"]
        k8 = d["k8"]["ce"]
        k16 = d["k16"]["ce"]
        ce_summary[name] = {
            "k0_ce": round(k0, 6),
            "k1_ce": round(k1, 6),
            "k8_ce": round(k8, 6),
            "k16_ce": round(k16, 6),
            "delta_k1_to_k8": round(k8 - k1, 6),
            "ood_drift_k8_to_k16": round(k16 - k8, 6),
        }
    out["ce_scaling"] = ce_summary

    # HumanEval Pass@1 (n=164)
    he_files = {
        "p1_nothink": "remote_out/pass1_v2_p1_nothink.json",
        "p2_nothink": "remote_out/pass1_v2_p2_nothink.json",
        "p2_raw": "remote_out/pass1_v2_p2_raw.json",
    }
    he_out = {}
    for name, p in he_files.items():
        d = load_json(p)
        if not d:
            continue
        he_out[name] = {}
        for k, v in d.items():
            n = int(v["total"])
            he_out[name][k] = {
                "pass_at_1": bootstrap_proportion_ci(v["pass_at_1"], n),
                "syntax_ok": bootstrap_proportion_ci(v["syntax_ok"], n),
                "unclosed_think": int(v["unclosed_think"]),
                "avg_tokens": round(float(v["avg_tokens"]), 2),
            }
        he_out[name]["diff_k0_to_k1_pass1"] = bootstrap_diff_proportions(
            d["k0"]["pass_at_1"], int(d["k0"]["total"]), d["k1"]["pass_at_1"], int(d["k1"]["total"])
        )
        he_out[name]["diff_k0_to_k8_pass1"] = bootstrap_diff_proportions(
            d["k0"]["pass_at_1"], int(d["k0"]["total"]), d["k8"]["pass_at_1"], int(d["k8"]["total"])
        )
    out["humaneval_pass1_n164"] = he_out
    return out


# ---------------------------------------------------------------------------
# 5. Stage T Audit (QwenTextCanvas decode modes, ablations, & upgrade JSONs)
# ---------------------------------------------------------------------------
def _audit_stage_t_grid_entry(v: dict[str, Any], json_n_nominal: int = 50, json_n_unique: int = 10) -> dict[str, Any]:
    res = {
        "T": v.get("T"),
        "K": v.get("K"),
        "decode_mode": v.get("decode_mode", "global_sc"),
        "gsm8k_em": bootstrap_proportion_ci(v["gsm8k_em"], int(v["gsm8k_n"])),
        "mbpp_syntax": bootstrap_proportion_ci(v["mbpp_syntax"], int(v["mbpp_n"])),
        "mbpp_pass1": bootstrap_proportion_ci(v["mbpp_pass1"], int(v["mbpp_n"])),
        "mbpp_inpaint_syntax": bootstrap_proportion_ci(v["mbpp_inpaint_syntax"], int(v["mbpp_inpaint_n"])),
        "mbpp_inpaint_pass1": bootstrap_proportion_ci(v["mbpp_inpaint_pass1"], int(v["mbpp_inpaint_n"])),
        "json_inpaint_valid_nominal50": bootstrap_proportion_ci(v["json_inpaint_valid"], json_n_nominal),
        "json_inpaint_valid_unique10": bootstrap_proportion_ci(v["json_inpaint_valid"], json_n_unique),
        "elapsed_s": v.get("elapsed_s"),
    }
    if "json_inpaint_n" in v:
        jn = int(v["json_inpaint_n"])
        res["json_inpaint_valid_reported_n"] = bootstrap_proportion_ci(v["json_inpaint_valid"], jn)
    return res


def audit_stage_t() -> dict[str, Any]:
    out: dict[str, Any] = {}

    # 5A. Main 5k model PPL
    ppl_main = load_json("colab_out/text_canvas_main_ppl.json")
    if ppl_main:
        out["text_canvas_main_ppl"] = {
            "t050": {
                "K0_ce": round(ppl_main["t050"]["0"]["ce"], 6),
                "K4_ce": round(ppl_main["t050"]["4"]["ce"], 6),
                "K8_ce": round(ppl_main["t050"]["8"]["ce"], 6),
                "K16_ce": round(ppl_main["t050"]["16"]["ce"], 6),
                "delta_K0_to_K8": round(ppl_main["t050"]["8"]["ce"] - ppl_main["t050"]["0"]["ce"], 6),
                "ood_drift_K8_to_K16": round(ppl_main["t050"]["16"]["ce"] - ppl_main["t050"]["8"]["ce"], 6),
            },
            "t100": {
                "K0_ce": round(ppl_main["t100"]["0"]["ce"], 6),
                "K4_ce": round(ppl_main["t100"]["4"]["ce"], 6),
                "K8_ce": round(ppl_main["t100"]["8"]["ce"], 6),
                "K16_ce": round(ppl_main["t100"]["16"]["ce"], 6),
                "delta_K0_to_K8": round(ppl_main["t100"]["8"]["ce"] - ppl_main["t100"]["0"]["ce"], 6),
            },
        }

    # 5B. Main 5k eval & decode modes (n=100 GSM8K/MBPP, n=88 Inpaint, 10 unique JSON prompts repeated 5x -> 50)
    me = load_json("colab_out/text_canvas_main_eval.json")
    dm = load_json("colab_out/text_canvas_decode_modes.json")
    modes_audit = {}
    if me:
        for k in ["T1_K0", "T4_K0", "T8_K0", "T8_K4", "T8_K8"]:
            if k in me["grid"]:
                modes_audit[f"global_sc_{k}"] = _audit_stage_t_grid_entry(me["grid"][k])
    if dm:
        for k, v in dm["grid"].items():
            modes_audit[k] = _audit_stage_t_grid_entry(v)

    comparisons = {}
    if me and dm:
        g_t8k0 = me["grid"]["T8_K0"]
        g_t32k0 = dm["grid"]["global_sc_T32_K0"]
        b_sc = dm["grid"]["block_sc_T8_K0"]
        b_resc0 = dm["grid"]["block_resc_T8_K0"]
        b_resc4 = dm["grid"]["block_resc_T8_K4"]

        comparisons["gsm8k_globalT8K0_to_blockRescK4"] = bootstrap_diff_proportions(
            g_t8k0["gsm8k_em"], 100, b_resc4["gsm8k_em"], 100
        )
        comparisons["gsm8k_globalT32K0_to_blockRescK4"] = bootstrap_diff_proportions(
            g_t32k0["gsm8k_em"], 100, b_resc4["gsm8k_em"], 100
        )
        comparisons["gsm8k_blockScK0_to_blockRescK0"] = bootstrap_diff_proportions(
            b_sc["gsm8k_em"], 100, b_resc0["gsm8k_em"], 100
        )
        comparisons["gsm8k_blockRescK0_to_blockRescK4"] = bootstrap_diff_proportions(
            b_resc0["gsm8k_em"], 100, b_resc4["gsm8k_em"], 100
        )
        comparisons["mbpp_syn_globalT8K0_to_blockRescK0"] = bootstrap_diff_proportions(
            g_t8k0["mbpp_syntax"], 100, b_resc0["mbpp_syntax"], 100
        )
        comparisons["mbpp_p1_globalT8K0_to_blockRescK0"] = bootstrap_diff_proportions(
            g_t8k0["mbpp_pass1"], 100, b_resc0["mbpp_pass1"], 100
        )
    out["text_canvas_main_decode_modes_n100"] = {
        "json_prompt_duplication_bug": (
            "eval_text_canvas.py:_build_json_inpaint_prompts(50) cycles 10 items with i%2 language switch; "
            "because gcd(10,2)=2, n=50 consists of 5 identical deterministic copies of 10 unique prompts."
        ),
        "modes": modes_audit,
        "pairwise_tests": comparisons,
    }

    # 5C. Stage T 4-Way Post-Norm v2 Ablations (2k steps, Kaggle 2x T4)
    abl_names = ["tc_abl_full", "tc_abl_nodraft", "tc_abl_nogate", "tc_abl_fp005"]
    tc_abl_out = {}
    for name in abl_names:
        ppl = load_json(f"kaggle_out/tc_abl_v5/ckpt/{name}_ppl.json")
        ev = load_json(f"kaggle_out/tc_abl_v5/ckpt/{name}_eval.json")
        if not ppl or not ev:
            continue
        tc_abl_out[name] = {
            "t050_K0_ce": round(ppl["t050"]["0"]["ce"], 6),
            "t050_K8_ce": round(ppl["t050"]["8"]["ce"], 6),
            "t050_K16_ce": round(ppl["t050"]["16"]["ce"], 6),
            "t050_delta_K0_to_K8": round(ppl["t050"]["8"]["ce"] - ppl["t050"]["0"]["ce"], 6),
            "t100_K0_ce": round(ppl["t100"]["0"]["ce"], 6),
            "t100_K8_ce": round(ppl["t100"]["8"]["ce"], 6),
            "T1_K0": _audit_stage_t_grid_entry(ev["grid"]["T1_K0"]),
            "T8_K0": _audit_stage_t_grid_entry(ev["grid"]["T8_K0"]),
            "T8_K4": _audit_stage_t_grid_entry(ev["grid"]["T8_K4"]),
            "T8_K8": _audit_stage_t_grid_entry(ev["grid"]["T8_K8"]),
        }
    out["tc_abl_v5_2k"] = {
        "confound_warning": (
            "In text_canvas.py:775, U_det = U_c.detach() severs gradients from TextContractiveCore to LoRA. "
            "Thus K=0 differences across variants arise from shared global grad-norm clipping (line 1052) "
            "and FP16 GradScaler dynamics on T4 rather than direct core inference; within-checkpoint K=0->K=8 "
            "CE deltas are <= 0.0001 across all 4 variants."
        ),
        "variants": tc_abl_out,
    }

    # 5D. Auto-detect newly generated Stage T upgrade JSONs (from @staget-upgrade)
    upgrades: dict[str, Any] = {}
    ar_data = load_json("colab_out/ar_sft_eval.json")
    if ar_data is not None and "results" in ar_data:
        r = ar_data["results"]
        gn = int(r["gsm8k_n"])
        mn = int(r["mbpp_n"])
        fn = int(r["mbpp_inpaint_n"])
        jn = int(r["json_inpaint_n"])
        upgrades["ar_sft_eval"] = {
            "meta": ar_data.get("meta"),
            "gsm8k_em": bootstrap_proportion_ci(r["gsm8k_em"], gn),
            "mbpp_pass1": bootstrap_proportion_ci(r["mbpp_pass1"], mn),
            "mbpp_syntax": bootstrap_proportion_ci(r["mbpp_syntax"], mn),
            "fim_slot_clamped_pass1": bootstrap_proportion_ci(r["fim_slot_clamped_pass1"], fn),
            "fim_slot_clamped_syntax": bootstrap_proportion_ci(r["fim_slot_clamped_syntax"], fn),
            "fim_slot_clamped_dup_return_rate": bootstrap_proportion_ci(r["fim_slot_clamped_dup_return_rate"], fn),
            "fim_prompted_pass1": bootstrap_proportion_ci(r["fim_prompted_pass1"], fn),
            "fim_prompted_suffix_exact": bootstrap_proportion_ci(r["fim_prompted_suffix_exact"], fn),
            "fim_prompted_strict_pass1": bootstrap_proportion_ci(r["fim_prompted_strict_pass1"], fn),
            "json_slot_clamped_valid": bootstrap_proportion_ci(r["json_slot_clamped_valid"], jn),
            "json_free_valid": bootstrap_proportion_ci(r["json_free_valid"], jn),
            "throughput": {
                "gsm8k_batch_tok_s": r.get("gsm8k_batch_tok_s"),
                "gsm8k_mean_gen_toks": r.get("gsm8k_mean_gen_toks"),
                "bs1_tok_s": r.get("bs1_tok_s"),
                "bs1_mean_nfe": r.get("bs1_mean_nfe"),
                "bs1_latency_s": r.get("bs1_latency_s"),
            },
        }
        # Exact comparison vs QwenTextCanvas (global_sc T=32 K=0 & block_resc T=8 K=4)
        if dm and "grid" in dm:
            g32 = dm["grid"]["global_sc_T32_K0"]
            br4 = dm["grid"]["block_resc_T8_K4"]
            upgrades["ar_sft_vs_qwen_text_canvas"] = {
                "gsm8k_ar_vs_blockRescK4": bootstrap_diff_proportions(
                    br4["gsm8k_em"], 100, r["gsm8k_em"], gn
                ),
                "json_slot_clamped_ar_vs_globalT32K0_unique10": bootstrap_diff_proportions(
                    r["json_slot_clamped_valid"], jn, g32["json_inpaint_valid"], 10
                ),
                "fim_slot_clamped_pass1_ar_vs_globalT32K0": bootstrap_diff_proportions(
                    r["fim_slot_clamped_pass1"], fn, g32["mbpp_inpaint_pass1"], int(g32["mbpp_inpaint_n"])
                ),
            }

    for key, rel in [
        ("tc_main_n300_eval", "colab_out/tc_main_n300_eval.json"),
        ("mid_tc_main_ppl", "colab_out/mid_tc_main_ppl.json"),
        ("mid_tc_main_eval", "colab_out/mid_tc_main_eval.json"),
        ("mid_tc_decode_modes", "colab_out/mid_tc_decode_modes.json"),
        ("mid_tc_paired_eval", "colab_out/mid_tc_paired_eval.json"),
        ("mid_tc_elastic_ppl", "colab_out/mid_tc_elastic_ppl.json"),
        ("mid_tc_elastic_eval", "colab_out/mid_tc_elastic_eval.json"),
        ("mid_tc_elastic_rb_eval", "colab_out/mid_tc_elastic_rb_eval.json"),
        ("mid_tc_17b_ppl", "colab_out/mid_tc_17b_ppl.json"),
        ("mid_tc_17b_eval", "colab_out/mid_tc_17b_eval.json"),
    ]:
        data = load_json(rel)
        if data is None:
            continue
        if "grid" in data and isinstance(data["grid"], dict):
            parsed_grid = {}
            for gk, gv in data["grid"].items():
                if isinstance(gv, dict) and "gsm8k_em" in gv:
                    jn = int(gv.get("json_inpaint_n", 30))
                    entry = _audit_stage_t_grid_entry(gv, json_n_nominal=jn, json_n_unique=jn)
                    for tk in ("gsm8k_batch_tok_s", "bs1_tok_s", "bs1_mean_nfe", "bs1_latency_s", "gsm8k_mean_nfe_batch", "json_exact_valid", "json_exact_complete"):
                        if tk in gv:
                            entry[tk] = gv[tk]
                    parsed_grid[gk] = entry
                else:
                    parsed_grid[gk] = gv
            upgrades[key] = {"meta": data.get("meta"), "grid": parsed_grid}
        elif isinstance(data, dict) and "gsm8k_em" in data:
            jn = int(data.get("json_inpaint_n", 30))
            upgrades[key] = _audit_stage_t_grid_entry(data, json_n_nominal=jn, json_n_unique=jn)
        else:
            upgrades[key] = data

    # Auto-audit paired McNemar & Cochran's Q whenever per-item hit lists are present
    def _run_paired_suite(grid_dict: dict[str, Any]) -> dict[str, Any]:
        suite: dict[str, Any] = {"mcnemar": {}, "cochran_q": {}, "json_oversized_vs_exact": {}}
        hit_fields = [
            "gsm8k_hits", "mbpp_syn_hits", "mbpp_pass_hits",
            "fim_syn_hits", "fim_pass_hits", "json_valid_hits", "json_exact_valid_hits",
        ]
        # Paired McNemar across standard pairs
        pairs = [
            ("block_resc_T8_K0", "block_resc_T8_K1"),
            ("block_resc_T8_K0", "block_resc_T8_K4"),
            ("block_resc_T8_K0", "block_resc_T8_K8"),
            ("global_sc_T32_K0", "global_sc_T32_K4"),
            ("block_sc_T8_K0", "block_resc_T8_K0"),
            ("block_sc_T8_K4", "block_resc_T8_K4"),
        ]
        for k1, k2 in pairs:
            if k1 in grid_dict and k2 in grid_dict:
                for hf in hit_fields:
                    h1 = grid_dict[k1].get(hf)
                    h2 = grid_dict[k2].get(hf)
                    if isinstance(h1, list) and isinstance(h2, list) and len(h1) == len(h2) and len(h1) > 0:
                        suite["mcnemar"][f"{k1}_to_{k2}__{hf}"] = paired_mcnemar_bootstrap(h1, h2)
        # Within-config oversized vs exact-span JSON McNemar
        for cfg_k, gv in grid_dict.items():
            if not isinstance(gv, dict):
                continue
            ho = gv.get("json_valid_hits")
            he = gv.get("json_exact_valid_hits")
            if isinstance(ho, list) and isinstance(he, list) and len(ho) == len(he) and len(ho) > 0:
                suite["json_oversized_vs_exact"][cfg_k] = paired_mcnemar_bootstrap(ho, he)
        # Cochran's Q across block_resc K=0,1,4,8
        seq_keys = [k for k in ("block_resc_T8_K0", "block_resc_T8_K1", "block_resc_T8_K4", "block_resc_T8_K8") if k in grid_dict]
        if len(seq_keys) >= 3:
            for hf in hit_fields:
                mats = [grid_dict[k].get(hf) for k in seq_keys]
                if all(isinstance(m, list) and len(m) > 0 for m in mats) and len({len(m) for m in mats}) == 1:
                    suite["cochran_q"][f"block_resc_K_sweep__{hf}"] = cochran_q_test(mats, seq_keys)
        return suite

    for pname, rel in [
        ("mid_tc_paired_tests", "colab_out/mid_tc_paired_eval.json"),
        ("mid_tc_elastic_paired_tests", "colab_out/mid_tc_elastic_eval.json"),
        ("mid_tc_elastic_rb_paired_tests", "colab_out/mid_tc_elastic_rb_eval.json"),
        ("mid_tc_17b_paired_tests", "colab_out/mid_tc_17b_eval.json"),
    ]:
        pdata = load_json(rel)
        if pdata and isinstance(pdata.get("grid"), dict):
            upgrades[pname] = _run_paired_suite(pdata["grid"])

    # Round-3 paired McNemar: Elastic pre-RB vs post-RB & 0.6B vs 1.7B scaling
    post_rb = load_json("colab_out/mid_tc_elastic_rb_eval.json")
    post_el = load_json("colab_out/mid_tc_elastic_eval.json")
    if post_el and post_rb and isinstance(post_el.get("grid"), dict) and isinstance(post_rb.get("grid"), dict):
        rb_cmp: dict[str, Any] = {}
        for cfg in ("block_resc_T8_K0", "block_resc_T8_K1", "block_resc_T8_K4", "block_resc_T8_K8", "global_sc_T32_K4"):
            if cfg in post_el["grid"] and cfg in post_rb["grid"]:
                rb_cmp[cfg] = {}
                for hf in ("json_valid_hits", "json_exact_valid_hits", "gsm8k_hits", "mbpp_syn_hits", "fim_syn_hits"):
                    h1 = post_el["grid"][cfg].get(hf)
                    h2 = post_rb["grid"][cfg].get(hf)
                    if isinstance(h1, list) and isinstance(h2, list) and len(h1) == len(h2) and len(h1) > 0:
                        rb_cmp[cfg][hf] = paired_mcnemar_bootstrap(h1, h2)
        upgrades["mid_tc_elastic_pre_vs_post_rb_mcnemar"] = rb_cmp

    m17b_ev = load_json("colab_out/mid_tc_17b_eval.json")
    m17b_ppl = load_json("colab_out/mid_tc_17b_ppl.json")
    if m17b_ppl and "t050" in m17b_ppl:
        upgrades["mid_tc_17b_ppl_deltas"] = {
            "t050_K0": round(m17b_ppl["t050"]["0"]["ce"], 6),
            "t050_K1": round(m17b_ppl["t050"]["1"]["ce"], 6),
            "t050_K4": round(m17b_ppl["t050"]["4"]["ce"], 6),
            "t050_K8": round(m17b_ppl["t050"]["8"]["ce"], 6),
            "t050_K16": round(m17b_ppl["t050"]["16"]["ce"], 6),
            "t050_delta_K0_to_K4": round(m17b_ppl["t050"]["4"]["ce"] - m17b_ppl["t050"]["0"]["ce"], 6),
            "t050_delta_K0_to_K16": round(m17b_ppl["t050"]["16"]["ce"] - m17b_ppl["t050"]["0"]["ce"], 6),
            "t050_ood_drift_K4_to_K16": round(m17b_ppl["t050"]["16"]["ce"] - m17b_ppl["t050"]["4"]["ce"], 6),
            "t100_K0": round(m17b_ppl["t100"]["0"]["ce"], 6),
            "t100_K4": round(m17b_ppl["t100"]["4"]["ce"], 6),
            "t100_K16": round(m17b_ppl["t100"]["16"]["ce"], 6),
            "t100_delta_K0_to_K4": round(m17b_ppl["t100"]["4"]["ce"] - m17b_ppl["t100"]["0"]["ce"], 6),
        }
    if m17b_ev and post_el and isinstance(m17b_ev.get("grid"), dict) and isinstance(post_el.get("grid"), dict):
        sc_cmp: dict[str, Any] = {}
        for cfg in ("block_resc_T8_K0", "block_resc_T8_K1", "block_resc_T8_K4", "block_resc_T8_K8", "global_sc_T32_K4"):
            if cfg in post_el["grid"] and cfg in m17b_ev["grid"]:
                sc_cmp[cfg] = {}
                for hf in ("gsm8k_hits", "mbpp_syn_hits", "mbpp_pass_hits", "fim_syn_hits", "fim_pass_hits", "json_valid_hits", "json_exact_valid_hits"):
                    h1 = post_el["grid"][cfg].get(hf)
                    h2 = m17b_ev["grid"][cfg].get(hf)
                    if isinstance(h1, list) and isinstance(h2, list) and len(h1) == len(h2) and len(h1) > 0:
                        sc_cmp[cfg][hf] = paired_mcnemar_bootstrap(h1, h2)
        upgrades["mid_tc_06b_vs_17b_mcnemar"] = sc_cmp

    # Paired pre-elastic vs post-elastic McNemar tests (mid_tc_paired_eval vs mid_tc_elastic_eval)
    pre_el = load_json("colab_out/mid_tc_paired_eval.json")
    post_el = load_json("colab_out/mid_tc_elastic_eval.json")
    if pre_el and post_el and isinstance(pre_el.get("grid"), dict) and isinstance(post_el.get("grid"), dict):
        el_cmp: dict[str, Any] = {}
        for cfg in ("block_resc_T8_K0", "block_resc_T8_K1", "block_resc_T8_K4", "block_resc_T8_K8", "global_sc_T32_K4"):
            if cfg in pre_el["grid"] and cfg in post_el["grid"]:
                el_cmp[cfg] = {}
                for hf in ("json_valid_hits", "json_exact_valid_hits", "gsm8k_hits", "mbpp_syn_hits", "mbpp_pass_hits"):
                    h1 = pre_el["grid"][cfg].get(hf)
                    h2 = post_el["grid"][cfg].get(hf)
                    if isinstance(h1, list) and isinstance(h2, list) and len(h1) == len(h2) and len(h1) > 0:
                        el_cmp[cfg][hf] = paired_mcnemar_bootstrap(h1, h2)
        upgrades["mid_tc_pre_vs_post_elastic_mcnemar"] = el_cmp

    # Auto-audit Round-2 Layer-14 Clean-Canvas JEPA ablation in kaggle_out/round2_abl/ckpt/
    r2_dir = ROOT / "kaggle_out" / "round2_abl" / "ckpt"
    if r2_dir.exists():
        r2_summary: dict[str, Any] = {}
        for jpath in sorted(r2_dir.glob("*.json")):
            rel_str = str(jpath.relative_to(ROOT))
            if "mid_abl_" not in jpath.name:
                continue
            d = load_json(rel_str)
            if not isinstance(d, dict):
                continue
            if jpath.name.endswith("_ppl.json") and "t050" in d:
                r2_summary[jpath.stem] = {
                    "t050_K0": round(d["t050"]["0"]["ce"], 6),
                    "t050_K1": round(d["t050"]["1"]["ce"], 6),
                    "t050_K2": round(d["t050"]["2"]["ce"], 6),
                    "t050_K4": round(d["t050"]["4"]["ce"], 6),
                    "t050_K8": round(d["t050"]["8"]["ce"], 6),
                    "t050_K16": round(d["t050"]["16"]["ce"], 6),
                    "t050_delta_K0_to_K4": round(d["t050"]["4"]["ce"] - d["t050"]["0"]["ce"], 6),
                    "t050_delta_K0_to_K8": round(d["t050"]["8"]["ce"] - d["t050"]["0"]["ce"], 6),
                    "t050_delta_K1_to_K8": round(d["t050"]["8"]["ce"] - d["t050"]["1"]["ce"], 6),
                    "t050_ood_drift_K8_to_K16": round(d["t050"]["16"]["ce"] - d["t050"]["8"]["ce"], 6),
                    "t100_K0": round(d["t100"]["0"]["ce"], 6),
                    "t100_K1": round(d["t100"]["1"]["ce"], 6),
                    "t100_K4": round(d["t100"]["4"]["ce"], 6),
                    "t100_K8": round(d["t100"]["8"]["ce"], 6),
                    "t100_K16": round(d["t100"]["16"]["ce"], 6),
                    "t100_delta_K0_to_K4": round(d["t100"]["4"]["ce"] - d["t100"]["0"]["ce"], 6),
                }
            elif "grid" in d and isinstance(d["grid"], dict):
                g_out = {}
                for gk, gv in d["grid"].items():
                    if isinstance(gv, dict) and "gsm8k_em" in gv:
                        jn = int(gv.get("json_inpaint_n", 30))
                        g_out[gk] = _audit_stage_t_grid_entry(gv, json_n_nominal=jn, json_n_unique=jn)
                r2_summary[jpath.stem] = {"grid": g_out, "paired": _run_paired_suite(d["grid"])}
        # Direct full vs nojepa comparison if both eval files exist (paired McNemar + unpaired fallback)
        f_ev = load_json("kaggle_out/round2_abl/ckpt/mid_abl_full_eval.json")
        n_ev = load_json("kaggle_out/round2_abl/ckpt/mid_abl_nojepa_eval.json")
        if f_ev and n_ev and "grid" in f_ev and "grid" in n_ev:
            cmp_jn = {}
            for cfg in ("block_resc_T8_K0", "block_resc_T8_K1", "block_resc_T8_K4", "block_resc_T8_K8"):
                if cfg in f_ev["grid"] and cfg in n_ev["grid"]:
                    fv, nv = f_ev["grid"][cfg], n_ev["grid"][cfg]
                    entry_cmp: dict[str, Any] = {
                        "gsm8k_nojepa_to_full_unpaired": bootstrap_diff_proportions(
                            nv["gsm8k_em"], int(nv["gsm8k_n"]), fv["gsm8k_em"], int(fv["gsm8k_n"])
                        ),
                        "mbpp_syn_nojepa_to_full_unpaired": bootstrap_diff_proportions(
                            nv["mbpp_syntax"], int(nv["mbpp_n"]), fv["mbpp_syntax"], int(fv["mbpp_n"])
                        ),
                    }
                    for hf in ("gsm8k_hits", "mbpp_syn_hits", "mbpp_pass_hits", "fim_syn_hits", "fim_pass_hits"):
                        h_no = nv.get(hf)
                        h_fu = fv.get(hf)
                        if isinstance(h_no, list) and isinstance(h_fu, list) and len(h_no) == len(h_fu) and len(h_no) > 0:
                            entry_cmp[f"paired_mcnemar__{hf}"] = paired_mcnemar_bootstrap(h_no, h_fu)
                    cmp_jn[cfg] = entry_cmp
            r2_summary["full_vs_nojepa_tests"] = cmp_jn
        if r2_summary:
            upgrades["round2_jepa_ablation"] = r2_summary

    # Pairwise significance tests for MidLayerQwenTextCanvas (n=300/150/88/30)
    mid_ev = load_json("colab_out/mid_tc_main_eval.json")
    mid_dm = load_json("colab_out/mid_tc_decode_modes.json")
    mid_ppl = load_json("colab_out/mid_tc_main_ppl.json")
    if mid_ppl:
        upgrades["mid_tc_ppl_deltas"] = {
            "t050_delta_K0_to_K4": round(mid_ppl["t050"]["4"]["ce"] - mid_ppl["t050"]["0"]["ce"], 6),
            "t050_delta_K0_to_K16": round(mid_ppl["t050"]["16"]["ce"] - mid_ppl["t050"]["0"]["ce"], 6),
            "t050_ood_drift_K4_to_K16": round(mid_ppl["t050"]["16"]["ce"] - mid_ppl["t050"]["4"]["ce"], 6),
            "t100_delta_K0_to_K2": round(mid_ppl["t100"]["2"]["ce"] - mid_ppl["t100"]["0"]["ce"], 6),
            "t100_delta_K0_to_K16": round(mid_ppl["t100"]["16"]["ce"] - mid_ppl["t100"]["0"]["ce"], 6),
            "jepa_cos_note": (
                "At K=0, jepa_cos measures raw H_low_c vs H_clean_14 (high at t050 because 50% slots are unmasked); "
                "for K>=1 it measures jepa_proj(s^(k)) vs H_clean_14. Compare K>=1 trajectories (t100: 0.6220 -> 0.6249)."
            ),
        }
    if mid_ev and mid_dm:
        eg = mid_ev["grid"]
        dg = mid_dm["grid"]
        upgrades["mid_tc_pairwise_tests_n300"] = {
            "gsm8k_globalT8K4_to_blockRescK8": bootstrap_diff_proportions(
                dg["global_sc_T8_K4"]["gsm8k_em"], 300, eg["block_resc_T8_K8"]["gsm8k_em"], 300
            ),
            "gsm8k_globalT32K0_to_globalT32K4": bootstrap_diff_proportions(
                dg["global_sc_T32_K0"]["gsm8k_em"], 300, eg["global_sc_T32_K4"]["gsm8k_em"], 300
            ),
            "gsm8k_blockScK0_to_blockScK4": bootstrap_diff_proportions(
                dg["block_sc_T8_K0"]["gsm8k_em"], 300, dg["block_sc_T8_K4"]["gsm8k_em"], 300
            ),
            "gsm8k_blockScK0_to_blockRescK0": bootstrap_diff_proportions(
                dg["block_sc_T8_K0"]["gsm8k_em"], 300, eg["block_resc_T8_K0"]["gsm8k_em"], 300
            ),
            "gsm8k_blockRescK0_to_blockRescK8": bootstrap_diff_proportions(
                eg["block_resc_T8_K0"]["gsm8k_em"], 300, eg["block_resc_T8_K8"]["gsm8k_em"], 300
            ),
            "mbpp_syn_blockScK0_to_blockRescK0": bootstrap_diff_proportions(
                dg["block_sc_T8_K0"]["mbpp_syntax"], 150, eg["block_resc_T8_K0"]["mbpp_syntax"], 150
            ),
            "mbpp_syn_blockScK4_to_blockRescK4": bootstrap_diff_proportions(
                dg["block_sc_T8_K4"]["mbpp_syntax"], 150, eg["block_resc_T8_K4"]["mbpp_syntax"], 150
            ),
            "mbpp_syn_blockRescK0_to_blockRescK1": bootstrap_diff_proportions(
                eg["block_resc_T8_K0"]["mbpp_syntax"], 150, eg["block_resc_T8_K1"]["mbpp_syntax"], 150
            ),
            "mbpp_syn_blockRescK0_to_blockRescK8": bootstrap_diff_proportions(
                eg["block_resc_T8_K0"]["mbpp_syntax"], 150, eg["block_resc_T8_K8"]["mbpp_syntax"], 150
            ),
            "fim_syn_globalT32K0_to_globalT32K4": bootstrap_diff_proportions(
                dg["global_sc_T32_K0"]["mbpp_inpaint_syntax"], 88, eg["global_sc_T32_K4"]["mbpp_inpaint_syntax"], 88
            ),
        }

    if upgrades:
        out["upgrades"] = upgrades

    return out


def main() -> None:
    json_inventory = sorted(
        [
            str(Path(p).relative_to(ROOT))
            for pat in [
                "remote_out/*.json",
                "colab_out/*.json",
                "kaggle_out/tc_abl_v5/ckpt/*.json",
                "kaggle_out/cv2_seeds/ckpt/*.json",
                "kaggle_out/v2_gpu/ckpt/*.json",
                "kaggle_out/v2_ablation/ckpt/*.json",
                "kaggle_out/stagec_rigor/ckpt/*.json",
                "kaggle_out/round2_abl/ckpt/*.json",
                "kaggle_out/round3_3s/ckpt/*.json",
            ]
            for p in glob.glob(str(ROOT / pat), recursive=True)
        ]
    )

    summary = {
        "audit_config": {
            "n_bootstrap_resamples": N_BOOT,
            "bootstrap_seed": BOOT_SEED,
            "ci_level": 0.95,
            "n_json_artifacts_scanned": len(json_inventory),
            "json_artifacts_scanned": json_inventory,
        },
        "parameter_counts": audit_parameter_counts(),
        "flops_and_nfe": audit_flops_and_nfe(),
        "stage_c": audit_stage_c(),
        "stage_a": audit_stage_a(),
        "stage_t": audit_stage_t(),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes, {len(json_inventory)} JSONs audited).")

    # Concise stdout highlights
    sc = summary["stage_c"]
    print("\n--- Key Bootstrap 95% CIs (10,000 resamples) ---")
    if "ood_16x_resc_n100" in sc:
        for b in ("deps|512", "code_impact|512"):
            bm = sc["ood_16x_resc_n100"]["benchmarks"][b]
            sc_h = bm["sc"]["halt"]
            re_h = bm["resc"]["halt"]
            df = bm["diff_sc_to_resc_halt"]
            print(
                f"  {b:16s} (n=100): sc={sc_h['p']*100:.1f}% [{sc_h['ci_lo']*100:.1f}, {sc_h['ci_hi']*100:.1f}] "
                f"-> resc={re_h['p']*100:.1f}% [{re_h['ci_lo']*100:.1f}, {re_h['ci_hi']*100:.1f}] "
                f"(Wilson [{re_h['wilson_lo']*100:.1f}, {re_h['wilson_hi']*100:.1f}], p={df['p_value_2sided']})"
            )
    st = summary["stage_t"]["text_canvas_main_decode_modes_n100"]
    for mk in ("global_sc_T8_K0", "global_sc_T32_K0", "block_sc_T8_K0", "block_resc_T8_K0", "block_resc_T8_K4"):
        if mk in st["modes"]:
            g = st["modes"][mk]["gsm8k_em"]
            ms = st["modes"][mk]["mbpp_syntax"]
            mp = st["modes"][mk]["mbpp_pass1"]
            print(
                f"  {mk:20s}: GSM8K={g['p']*100:4.1f}% [{g['ci_lo']*100:4.1f}, {g['ci_hi']*100:4.1f}] | "
                f"MBPP syn={ms['p']*100:4.1f}% [{ms['ci_lo']*100:4.1f}, {ms['ci_hi']*100:4.1f}] | "
                f"pass1={mp['p']*100:4.1f}% [{mp['ci_lo']*100:4.1f}, {mp['ci_hi']*100:4.1f}]"
            )
    pt = st["pairwise_tests"]
    for k, v in pt.items():
        print(f"  Test {k:36s}: delta={v['delta']*100:+.1f}pp [{v['ci_lo']*100:+.1f}, {v['ci_hi']*100:+.1f}] p={v['p_value_2sided']}")


if __name__ == "__main__":
    main()
