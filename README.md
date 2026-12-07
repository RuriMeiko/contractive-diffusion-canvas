# Contractive Diffusion Canvases

**Hypersphere Equilibrium, Mid-Layer Latent JEPA, and Reversible Self-Conditioning for Algorithmic and Parallel Text Generation**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Applied Intelligence](https://img.shields.io/badge/Journal-Applied%20Intelligence%20(Springer%20Nature)-purple.svg)](#citation)
[![Unit Tests](https://img.shields.io/badge/pytest-24%2F24%20passed-brightgreen.svg)](#reproduction--verification)
[![Verified Artifacts](https://img.shields.io/badge/JSON%20Proofs-114%20audited-orange.svg)](stats_summary.json)

> **Official PyTorch & JAX implementation, 24 unit tests, 114 audited experimental JSON artifacts, and statistical & $32\times$-horizon ($r=1{,}024$) verification suite accompanying the manuscript submitted to *Applied Intelligence* (Springer Nature).**
> Pretrained Stage C (`CanvasV2 2.12M`) and Stage T (`MidLayerQwenTextCanvas` / `QwenTextCanvas`) checkpoints are attached to the [v1.0.0 GitHub Release](../../releases/tag/v1.0.0).

---

## Core Contributions

Iterative "canvas" architectures—spanning recurrent algorithmic graph reasoners (`2.12M`) and masked diffusion language models (`Qwen3-0.6B / 1.7B`)—suffer from two dual failure modes:
1. **Continuous State Drift vs. the *Silent-Relay Paradox***: Unnormalized recurrence diverges at large out-of-distribution (OOD) step counts, while output-conditioned fixed-point penalties ($\mathcal{L}_{\mathrm{fp}}$) freeze nodes whose output label stays stationary (`0`) even though their hidden state must relay multi-hop signals.
2. **Irreversible Discrete Commitment**: Greedy self-conditioning (`sc`) prematurely locks zeros on $16\times$ OOD graphs and causes EOS-first collapse + parallel bigram collisions (`"in in"`) in masked text diffusion.

**Contractive Diffusion Canvases** resolves both failure modes with three unified pillars:
- **Hypersphere Equilibrium (`ContractiveCore`, $\lambda_{\mathrm{fp}} = 0$)**: Conservatively initialized convex gating ($b_g = -1.0$), unit-sphere `RMSNorm` ($\|s^{(k)}\|_2 = \sqrt{d}$, exact angular bound $\cos\theta_k \ge \sqrt{1 - \kappa_k^2}$), and Dual Propagation (Softmax Attention + Edge/Kernel-5 Max-Pool).
- **Mid-Layer Latent JEPA & Active Prompt Re-Read (Layer 14 of `Qwen3-0.6B / 1.7B`)**: Splitting the transformer backbone at Layer 14 with Clean-Canvas JEPA supervision eliminates Post-Layer-28 marginal saturation ($166\times$ larger $\Delta\mathrm{CE}$), prevents multi-step shortcut collapse ($p = 0.00183$), and scales positively to `Qwen3-1.7B` ($2.8\times$ scale).
- **Reversible Self-Conditioning (`resc` / `block_resc`) + Elastic `<BLANK>` Spans + Right-Boundary Guard**: Zero-retraining unlocking lifts $16\times$ OOD graphs (`deps|512`: `54% -> 100.0%`) and parallel `[MASK]`-to-text GSM8K $12.5\times$, while Elastic `<BLANK>` spans + right-boundary clamp guard solve variable-length `<MASK:N>` inpainting where causal AR SFT collapses to `0.0%`.

---

## Headline Verified Results

### 1. Stage C — Algorithmic Reasoning ($2.12\text{M}$, Uniform $7\times 3$-Seed + $16\times$ OOD + 7 Real Python ASTs)

| Model ($\sim 2.12\text{M}$, `resc`, `r=512`) | `maze\|10` | `add\|96` | `deps\|256` (`std`/`sc`/`resc`) | `deps\|512` | `ci\|256` (`std`/`sc`/`resc`) | Real-AST 7 Repos (`N=209`, Exact / Rec) |
|---|---|---|---|---|---|---|
| `ff_gt` (4L FF, 4k, 3s) | `.237±.064` | `.992` | `.000 / .402 / .722` | `.480` | `.025 / .002 / .002` | `75.0±9.0%` / `93.1%` |
| `dt_recall` (`fp=0`, 4k, 3s) | `.742±.033` | `1.000` | `.357 / .435 / .465` | `.168` | `.682 / .750 / .753` | `80.4±7.0%` / `99.8%` |
| `nar_mpnn` (`fp=0`, 4k, 3s) | `.508±.095` | `1.000` | `.498 / .578 / .878` | `.472` | `.253 / .358 / .405` | `92.8±5.6%` / `100.0%` |
| **`CanvasV2` (`fp=0`, 4k, 3s)** | **`.743±.026`** | **`1.000`** | **`.503 / .847 / .943`** | **`.615`** | `.420 / .690 / .742` | `74.6±8.0%` / `100.0%` |
| **`CanvasV2` (`fp=0`, 12k + `resc` OOD)** | **`.770`** (`sc`) | **`1.000`** | **`.573 / 1.000 / 1.000`** | **`1.000@50`** | **`.813 / .990 / .990`** | `88.0%` (`fp=.05`) / `100.0%` |

- **Mechanistic Silent-Relay Probe (`ci|256 @k=64`, `std`)**: Removing $\mathcal{L}_{\mathrm{fp}}$ raises exact graph accuracy **`5.6×`** (`0.147 -> 0.827`), hidden relay probe AUROC to **`1.0000`**, `d_relay >= 4` recall `0.945 -> 0.991`, and velocity SNR **`2.39× -> 5.94×`**.

### 2. Stage A & Stage T — Mid-Layer Latent JEPA & `[MASK]`-to-Text Generation (`Qwen3-0.6B` & `1.7B`)

| Model / Decode Mode | Val `t050` $\Delta\mathrm{CE}$ (OOD $K{=}16$ drift) | `bs=1` tok/s | GSM8K EM | MBPP Syn / Pass@1 | Clamped `<MASK:N>` JSON (Exact / Oversized) |
|---|---|---|---|---|---|
| `QwenTextCanvas` Post-L28 (`0.6B`, 5k, `block_resc K=4`, `n=100`) | `-0.0004` (`+0.0001`) | — | `25.0%` (`12.5×` `T=8`) | `14.0%` / `3.0%` | `—` / `30.0%` (`40.0%` `T=32`) |
| `MidLayerQwenTextCanvas` (`0.6B`, 3k, `block_resc K=8`, `n=300`) | **`-0.0664`** (`<1e-4`, **`166×`**) | `8.93` (`14.3` at `K=1`) | `21.3%` (`12.5×` `T=8`) | **`20.0%`** (`22.7%` `K=1`) / `6.0%` | `90.0%` / `3.3%` *(pre-elastic)* |
| `MidLayerQwenTextCanvas` Elastic (`0.6B`, 3.8k, `block_resc`, `n=300`) | **`-0.0701`** (`+0.0001`) | `15.28` (`K=0`) | `19.0%` (`K=1`) | `16.0%` / `4.0%` | **`100.0%`** / **`53.3%`** (`p=3.05e-5`) |
| **`MidLayerQwenTextCanvas-1.7B`** Elastic+RB (`1.5k`, `n=300`) | **`-0.0564`** (`<1e-4`) | `11.78` (`K=0`) | **`23.7%`** (`K=4`) | **`18.0%` / `7.3%`** (`T=32 K=4`) | **`96.7%`** / **`46.7%`** (`26.7%` `T=32`) |
| Matched Causal `AR SFT` (`0.6B`, 1.5k, `n=300`) | — | `11.86` | **`55.3%`** | **`99.3%` / `39.3%`** | `—` / **`0.0% (0/30)`** *(100% violation)* |

- **Controlled Layer-14 Clean-Canvas JEPA Ablation (`1.2k` steps, `seed=0`)**: Removing JEPA causes a statistically significant `-7.0 pp` GSM8K collapse as $K$ increases (`p = 0.0385`, Cochran `Q = 8.54, p = 0.0360`), whereas Clean-Canvas JEPA delivers `1.73×` larger `t050` $\Delta\mathrm{CE}$ and **`5×` higher `K=8` MBPP syntax** (`10.0%` vs `2.0%`, paired McNemar `p = 0.00183`).

---

## Repository Map

```text
├── canvas_v2.py                 # Stage C ContractiveCore + Dual Propagation + CPET + resc
├── baselines_cv2.py             # Parameter-matched (~2.12M) ff_gt, DeepThinkingRecall, NARMaxMPNN
├── code_graph.py                # Multi-relational code_impact benchmark (silent relays + ADAPTERs)
├── probe_silent_relay.py        # Linear probe, velocity SNR, and d_relay recall mechanistic test
├── eval_real_repos.py           # Zero-shot AST extraction & evaluation across 7 real Python packages
├── inline_canvas_v2.py          # Stage A Mid-Layer Latent Thought JEPA (PyTorch)
├── jax_inline_v2.py             # Stage A Pure-JAX multi-GPU training & evaluation
├── modeling_recurrent_qwen.py   # 1-Body unified HF PreTrainedModel (Qwen3 & hybrid DeltaNet)
├── text_canvas.py               # Stage T Post-Norm v2 QwenTextCanvas + block_resc CLI
├── mid_text_canvas.py           # Stage T Mid-Layer-14 Clean-Canvas JEPA + Elastic <BLANK> + RB-Guard
├── ar_baseline_qwen.py          # Matched causal LoRA Qwen3-0.6B baseline + FIM/JSON clamping audit
├── data_text_canvas.py          # Deterministic 12k mixed GSM8K/MBPP/VI-EN/JSON dataset builder
├── stats_audit.py               # Zero-tolerance auditor (113 JSONs, 10k bootstrap/Wilson/McNemar/Q -> stats_summary.json)
├── colab_out/ remote_out/ kaggle_out/  # All 114 verified experimental JSON artifacts
├── probe_journal_theory.py      # 50k Prop. 1 MC + 32x horizon (r=1,024) + Prop. 3 false-zero lock probe
└── CITATION.cff                 # Official authorship & citation metadata (Apache-2.0)
```

---

## Reproduction & Verification

```bash
# 1. Install dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run all 24 core unit tests (Stage C, real AST, Stage T Post-L28 & Mid-L14 + Elastic/RB-Guard, Propositions 1 & 3)
pytest -q test_text_canvas.py test_mid_text_canvas.py test_canvas_v2.py test_code_graph.py test_eval_real_repos.py test_journal_theory.py

# 3. Run 50,000-trial Prop. 1 Monte Carlo, r=1,024 (32x horizon), and Prop. 3 unlocking verification
python probe_journal_theory.py

# 4. Recompute all bootstrap CIs, paired McNemar, and Cochran's Q statistics
python stats_audit.py
```

### Interactive `[MASK] -> Text` & `<MASK:N>` Inpainting CLI
Download `mid_abl_full_ckpt.tar.gz` or `tc_post28_abl_full_ckpt.tar.gz` from the [v1.0.0 Release](../../releases/tag/v1.0.0), extract, and run:

```bash
# Parallel [MASK] -> text generation with Reversible Block Self-Conditioning
python text_canvas.py generate \
  --ckpt kaggle_out/tc_abl_v5/ckpt/tc_abl_full \
  --prompt "Explain in two clear sentences why diffusion language models can edit text in parallel." \
  --decode-mode block_resc --block-size 16 --steps-per-block 8 --K 4 --canvas-len 64 --show-steps

# Bidirectional <MASK:N> Clamp & Inpaint
python text_canvas.py generate \
  --ckpt kaggle_out/tc_abl_v5/ckpt/tc_abl_full \
  --prompt "Create a compact JSON action plan with keys plan, tool, and target for stale cache entry in src/cache/lru.py." \
  --inpaint '{"plan": "<MASK:12>", "tool": "<MASK:3>", "target": "<MASK:7>"}' \
  --decode-mode block_resc --block-size 16 --steps-per-block 8 --K 4 --show-steps
```

---

## Citation & Authorship Priority

Copyright © 2026 **Tran Hoang Long Nguyen** (Nam Can Tho University). All source code and experimental artifacts are released under the [Apache-2.0 License](LICENSE) (see [CITATION.cff](CITATION.cff)). The full manuscript and formal proofs are currently under peer review at *Applied Intelligence* (Springer Nature); the official DOI will be linked upon publication.

```bibtex
@article{nguyen2026contractive,
  title   = {Contractive Diffusion Canvases: Hypersphere Equilibrium, Mid-Layer Latent JEPA, and Reversible Self-Conditioning},
  author  = {Nguyen, Tran Hoang Long},
  journal = {Applied Intelligence (Under Review)},
  year    = {2026},
  url     = {https://github.com/RuriMeiko/contractive-diffusion-canvas}
}
```
