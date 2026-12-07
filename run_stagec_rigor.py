"""Stage C statistical rigor & real-repo baseline runner.

Manages:
  1. Building & pushing Kaggle 2x Tesla T4 kernels for matched 3-seed training/eval
     of external baselines (`dt_recall`, `nar_mpnn`, `ff_gt`).
  2. Running local GPU `resc` evaluation on existing 3-seed `CanvasV2` checkpoints
     so all 3 recurrent families have matched 3-seed `std`, `sc`, and `resc` metrics.
  3. Running `eval_real_repos.py` locally across all architectures on the exact 7
     real Python repositories (209 AST change-impact tasks).
  4. Aggregating exact 3-seed `mean ± std` summaries into:
       - `remote_out/stagec_3seed_summary.json`
       - `remote_out/real_repos_all_baselines.json`
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
KAGGLE = os.path.join(ROOT, ".venv", "bin", "kaggle")
PYTHON = os.path.join(ROOT, ".venv", "bin", "python")

STAGE_C_CODE = [
    "data.py",
    "canvas_v2.py",
    "baselines_cv2.py",
    "code_graph.py",
    "eval_real_repos.py",
]

ROUND2_CODE = STAGE_C_CODE + [
    "data_text_canvas.py",
    "text_canvas.py",
    "eval_text_canvas.py",
    "mid_text_canvas.py",
]

POOL_PREGEN_CMD = (
    "python -c 'import os, time, numpy as np, canvas_v2 as c; "
    "os.makedirs(\"pools\", exist_ok=True); "
    "t0 = time.time(); "
    "[np.savez(f\"pools/canvasv2_{t}_60000.npz\", **c.make_set(t, c.TRAIN_SIZES[t], 60000, seed=100+i, pad_to=c.PADS[t])) "
    "for i, t in enumerate([\"maze\", \"add\", \"deps\", \"code_impact\"])]; "
    "print(f\"POOLS READY in {time.time()-t0:.1f}s\", flush=True)'"
)

RUNNER = r'''
import base64, io, os, subprocess, sys, tarfile, time
T0 = time.time()
LAB, OUT = "/tmp/lab", "/kaggle/working"
os.makedirs(LAB, exist_ok=True)
os.makedirs(f"{OUT}/logs", exist_ok=True)
os.makedirs(f"{OUT}/ckpt", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE_B64)), mode="r:gz").extractall(LAB)
os.chdir(LAB)

def sh(cmd, log=None):
    print(f"\n[{time.time()-T0:7.0f}s] $ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    f = open(log, "a") if log else None
    for line in p.stdout:
        if "UserWarning:" in line or "warnings.warn(" in line:
            continue
        sys.stdout.write(line)
        sys.stdout.flush()
        if f:
            f.write(line)
            f.flush()
    if f:
        f.close()
    return p.wait()

sh("nproc; free -g | head -2; nvidia-smi -L; python -c 'import torch; print(torch.__version__, torch.cuda.device_count(), torch.cuda.is_bf16_supported(including_emulation=False))'")
for i, cmd in enumerate(CMDS):
    rc = sh(cmd, f"{OUT}/logs/job{i}.log")
    print(f"[{time.time()-T0:7.0f}s] job{i} exit {rc}", flush=True)
    if rc != 0:
        sys.exit(rc)
print(f"[{time.time()-T0:7.0f}s] ALL DONE", flush=True)
'''


def kaggle_username() -> str:
    return json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"]


def _train_eval_block(gpu: int, arch: str, fp: float, seed: int, name: str, do_eval: bool = True, use_compile: bool = True) -> str:
    comp = " --compile" if (use_compile and arch != "ff_gt") else ""
    log = f"/kaggle/working/logs/{name}.log"
    ckpt = f"/kaggle/working/ckpt/{name}"
    cmd = (
        f"CUDA_VISIBLE_DEVICES={gpu} python canvas_v2.py train "
        f"--arch {arch} --steps 4000 --fp-weight {fp} --seed {seed} "
        f"--amp auto{comp} --save-every 4000 --out {ckpt} > {log} 2>&1"
    )
    if do_eval:
        cmd += (
            f" && CUDA_VISIBLE_DEVICES={gpu} python canvas_v2.py eval "
            f"--ckpt {ckpt} --count 200 --iters 16,32,64,128,256,512 "
            f"--sc-modes std,sc,resc --amp auto >> {log} 2>&1"
        )
    return cmd


def cmds_s1() -> list[str]:
    gpu0 = " && ".join([
        _train_eval_block(0, "dt_recall", 0.0, 1, "dt_nofp_s1", do_eval=True),
        _train_eval_block(0, "dt_recall", 0.05, 0, "dt_full_s0", do_eval=False),
    ])
    gpu1 = " && ".join([
        _train_eval_block(1, "nar_mpnn", 0.0, 1, "nar_nofp_s1", do_eval=True),
        _train_eval_block(1, "nar_mpnn", 0.05, 0, "nar_full_s0", do_eval=False),
        _train_eval_block(1, "ff_gt", 0.05, 0, "ff_gt_s0", do_eval=False, use_compile=False),
    ])
    parallel = (
        f"( {gpu0} ) & P0=$!; "
        f"( {gpu1} ) & P1=$!; "
        f"wait $P0; RC0=$?; wait $P1; RC1=$?; "
        f"echo DONE RC0=$RC0 RC1=$RC1; "
        f"tail -n 25 /kaggle/working/logs/*.log; "
        f"test $RC0 -eq 0 -a $RC1 -eq 0"
    )
    return [POOL_PREGEN_CMD, parallel]


def cmds_s2() -> list[str]:
    gpu0 = _train_eval_block(0, "dt_recall", 0.0, 2, "dt_nofp_s2", do_eval=True)
    gpu1 = _train_eval_block(1, "nar_mpnn", 0.0, 2, "nar_nofp_s2", do_eval=True)
    parallel = (
        f"( {gpu0} ) & P0=$!; "
        f"( {gpu1} ) & P1=$!; "
        f"wait $P0; RC0=$?; wait $P1; RC1=$?; "
        f"echo DONE RC0=$RC0 RC1=$RC1; "
        f"tail -n 25 /kaggle/working/logs/*.log; "
        f"test $RC0 -eq 0 -a $RC1 -eq 0"
    )
    return [POOL_PREGEN_CMD, parallel]


def cmds_all() -> list[str]:
    gpu0 = " && ".join([
        _train_eval_block(0, "dt_recall", 0.0, 1, "dt_nofp_s1", do_eval=True),
        _train_eval_block(0, "dt_recall", 0.0, 2, "dt_nofp_s2", do_eval=True),
        _train_eval_block(0, "dt_recall", 0.05, 0, "dt_full_s0", do_eval=False),
    ])
    gpu1 = " && ".join([
        _train_eval_block(1, "ff_gt", 0.05, 0, "ff_gt_s0", do_eval=False, use_compile=False),
        _train_eval_block(1, "nar_mpnn", 0.0, 1, "nar_nofp_s1", do_eval=True),
        _train_eval_block(1, "nar_mpnn", 0.0, 2, "nar_nofp_s2", do_eval=True),
        _train_eval_block(1, "nar_mpnn", 0.05, 0, "nar_full_s0", do_eval=False),
    ])
    parallel = (
        f"( {gpu0} ) & P0=$!; "
        f"( {gpu1} ) & P1=$!; "
        f"wait $P0; RC0=$?; wait $P1; RC1=$?; "
        f"echo DONE RC0=$RC0 RC1=$RC1; "
        f"tail -n 25 /kaggle/working/logs/*.log; "
        f"test $RC0 -eq 0 -a $RC1 -eq 0"
    )
    return [POOL_PREGEN_CMD, parallel]


def cmds_round2() -> list[str]:
    deps_and_model = (
        "pip uninstall -y torchao || true; "
        "python -c 'import transformers, datasets, safetensors, huggingface_hub, peft, accelerate; "
        "import torch.nn as nn; from peft import LoraConfig, get_peft_model; "
        "m = nn.Sequential(nn.Linear(8, 8)); "
        "m = get_peft_model(m, LoraConfig(r=4, target_modules=[\"0\"])); "
        "print(\"HF + PEFT LORA OK\")' "
        "|| (pip install -q -U transformers datasets safetensors huggingface_hub peft accelerate && "
        "pip uninstall -y torchao || true); "
        "python -c 'import time; from transformers import AutoTokenizer, AutoModelForCausalLM; "
        "err = None\n"
        "for a in range(1, 6):\n"
        "  try:\n"
        "    AutoTokenizer.from_pretrained(\"Qwen/Qwen3-0.6B\")\n"
        "    AutoModelForCausalLM.from_pretrained(\"Qwen/Qwen3-0.6B\")\n"
        "    print(f\"QWEN CACHED (try {a})\", flush=True)\n"
        "    err = None; break\n"
        "  except Exception as e:\n"
        "    err = e; print(f\"HF retry {a}: {e}\", flush=True); time.sleep(5 * a)\n"
        "if err is not None: raise err'"
    )
    prep_data = (
        "for a in 1 2 3 4 5; do "
        "python text_canvas.py prepare --data-dir /tmp/text_canvas_mix && break; "
        "echo prepare retry $a; sleep $((5 * a)); "
        "done; test -f /tmp/text_canvas_mix/train.jsonl"
    )

    def _mid_block(gpu: int, name: str, jepa_w: float) -> str:
        log = f"/kaggle/working/logs/{name}.log"
        ckpt = f"/kaggle/working/ckpt/{name}"
        return " && ".join([
            (
                f"CUDA_VISIBLE_DEVICES={gpu} python mid_text_canvas.py train "
                f"--data-dir /tmp/text_canvas_mix --out {ckpt} "
                f"--split-layer 14 --phase1-steps 300 --steps 1200 "
                f"--bs 4 --grad-accum 4 --canvas-len 128 "
                f"--jepa-weight {jepa_w} --draft-weight 0.10 --fp-weight 0.0 "
                f"--grad-ckpt --save-every 1200 --seed 0 > {log} 2>&1"
            ),
            (
                f"CUDA_VISIBLE_DEVICES={gpu} python mid_text_canvas.py eval_ppl "
                f"--ckpt {ckpt} --data-dir /tmp/text_canvas_mix "
                f"--ks 0,1,2,4,8,12,16 --bs 8 --max-val 300 "
                f"--out {ckpt}_ppl.json >> {log} 2>&1"
            ),
            (
                f"CUDA_VISIBLE_DEVICES={gpu} python mid_text_canvas.py eval_bench "
                f"--arch mid --ckpt {ckpt} --data-dir /tmp/text_canvas_mix "
                f"--configs block_resc:8:0,block_resc:8:1,block_resc:8:4,block_resc:8:8 "
                f"--max-gsm8k 200 --max-mbpp 150 --max-fim 88 --n-json 30 "
                f"--bs 16 --profile-bs1-n 8 --no-showcases "
                f"--out {ckpt}_eval.json >> {log} 2>&1"
            ),
        ])

    gpu0 = " && ".join([
        _mid_block(0, "mid_abl_full", 0.15),
        _train_eval_block(0, "ff_gt", 0.05, 1, "ff_gt_s1", do_eval=True, use_compile=False),
    ])
    gpu1 = " && ".join([
        _mid_block(1, "mid_abl_nojepa", 0.0),
        _train_eval_block(1, "ff_gt", 0.05, 2, "ff_gt_s2", do_eval=True, use_compile=False),
    ])
    parallel = (
        f"( {gpu0} ) & P0=$!; "
        f"( {gpu1} ) & P1=$!; "
        f"wait $P0; RC0=$?; wait $P1; RC1=$?; "
        f"echo DONE RC0=$RC0 RC1=$RC1; "
        f"tail -n 25 /kaggle/working/logs/*.log; "
        f"test $RC0 -eq 0 -a $RC1 -eq 0"
    )
    return [deps_and_model, POOL_PREGEN_CMD, prep_data, parallel]


def cmds_round2_ffgt() -> list[str]:
    gpu0 = _train_eval_block(0, "ff_gt", 0.05, 1, "ff_gt_s1", do_eval=True, use_compile=False)
    gpu1 = _train_eval_block(1, "ff_gt", 0.05, 2, "ff_gt_s2", do_eval=True, use_compile=False)
    parallel = (
        f"( {gpu0} ) & P0=$!; "
        f"( {gpu1} ) & P1=$!; "
        f"wait $P0; RC0=$?; wait $P1; RC1=$?; "
        f"echo DONE RC0=$RC0 RC1=$RC1; "
        f"tail -n 25 /kaggle/working/logs/*.log; "
        f"test $RC0 -eq 0 -a $RC1 -eq 0"
    )
    return [POOL_PREGEN_CMD, parallel]


def cmds_round3() -> list[str]:
    gpu0 = " && ".join([
        _train_eval_block(0, "dt_recall", 0.05, 1, "dt_full_s1", do_eval=True),
        _train_eval_block(0, "dt_recall", 0.05, 2, "dt_full_s2", do_eval=True),
    ])
    gpu1 = " && ".join([
        _train_eval_block(1, "nar_mpnn", 0.05, 1, "nar_full_s1", do_eval=True),
        _train_eval_block(1, "nar_mpnn", 0.05, 2, "nar_full_s2", do_eval=True),
    ])
    parallel = (
        f"( {gpu0} ) & P0=$!; "
        f"( {gpu1} ) & P1=$!; "
        f"wait $P0; RC0=$?; wait $P1; RC1=$?; "
        f"echo DONE RC0=$RC0 RC1=$RC1; "
        f"tail -n 25 /kaggle/working/logs/*.log; "
        f"test $RC0 -eq 0 -a $RC1 -eq 0"
    )
    return [POOL_PREGEN_CMD, parallel]


def push_kernel(slug: str, cmds: list[str], accel: str = "NvidiaTeslaT4", code_files: list[str] | None = None) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for fn in (code_files or STAGE_C_CODE):
            t.add(os.path.join(ROOT, fn), arcname=fn)
    b64 = base64.b64encode(buf.getvalue()).decode()
    kdir = os.path.join(ROOT, "kaggle", slug)
    os.makedirs(kdir, exist_ok=True)
    script = f"CODE_B64 = {b64!r}\nCMDS = {cmds!r}\n" + RUNNER
    with open(os.path.join(kdir, "run.py"), "w") as f:
        f.write(script)
    meta = {
        "id": f"{kaggle_username()}/{slug}",
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": accel.startswith("Nvidia"),
        "enable_tpu": accel.startswith("Tpu"),
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    with open(os.path.join(kdir, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    args = [KAGGLE, "kernels", "push", "-p", kdir] + (["--accelerator", accel] if accel != "none" else [])
    subprocess.run(args, check=True)


def check_status(slugs: list[str]) -> None:
    user = kaggle_username()
    for slug in slugs:
        print(f"=== {user}/{slug} ===", flush=True)
        subprocess.run([KAGGLE, "kernels", "status", f"{user}/{slug}"], check=False)


def pull_outputs(slugs: list[str], out_dir: str) -> None:
    user = kaggle_username()
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "ckpt"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    for slug in slugs:
        sub = os.path.join(out_dir, slug)
        os.makedirs(sub, exist_ok=True)
        subprocess.run([KAGGLE, "kernels", "output", f"{user}/{slug}", "-p", sub], check=True)
        for kind in ("ckpt", "logs"):
            src_dir = os.path.join(sub, kind)
            if os.path.isdir(src_dir):
                for fn in os.listdir(src_dir):
                    sp = os.path.join(src_dir, fn)
                    dp = os.path.join(out_dir, kind, fn)
                    if os.path.isdir(sp):
                        shutil.copytree(sp, dp, dirs_exist_ok=True)
                    else:
                        shutil.copy2(sp, dp)
        for fn in os.listdir(sub):
            if fn.endswith(".log"):
                shutil.copy2(os.path.join(sub, fn), os.path.join(out_dir, fn))
    print(f"Pulled and merged outputs into {out_dir}", flush=True)


def eval_cv2_resc(out_dir: str, include_full: bool = True) -> None:
    ckpt_out = os.path.join(out_dir, "ckpt")
    os.makedirs(ckpt_out, exist_ok=True)
    targets = [
        ("cv2_nofp_s0", os.path.join(ROOT, "remote_out/abl_cv2_no_fp")),
        ("cv2_nofp_s1", os.path.join(ROOT, "kaggle_out/cv2_seeds/ckpt/cv2_nofp_s1")),
        ("cv2_nofp_s2", os.path.join(ROOT, "kaggle_out/cv2_seeds/ckpt/cv2_nofp_s2")),
    ]
    if include_full:
        targets.extend([
            ("cv2_full_s0", os.path.join(ROOT, "remote_out/abl_cv2_full")),
            ("cv2_full_s1", os.path.join(ROOT, "kaggle_out/cv2_seeds/ckpt/cv2_full_s1")),
            ("cv2_full_s2", os.path.join(ROOT, "kaggle_out/cv2_seeds/ckpt/cv2_full_s2")),
        ])
    for name, ckpt in targets:
        out_json = os.path.join(ckpt_out, f"{name}_resc_eval.json")
        if os.path.exists(out_json):
            print(f"[skip] {out_json} already exists", flush=True)
            continue
        cmd = [
            PYTHON, os.path.join(ROOT, "canvas_v2.py"), "eval",
            "--ckpt", ckpt,
            "--count", "200",
            "--iters", "16,32,64,128,256,512",
            "--sc-modes", "resc",
            "--amp", "auto",
            "--out-eval", out_json,
        ]
        print(f"[run] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)


def train_ffgt_local(out_dir: str) -> None:
    ckpt_dir = os.path.join(out_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    for seed in (1, 2):
        ckpt = os.path.join(ckpt_dir, f"ff_gt_s{seed}")
        if not os.path.exists(ckpt + ".pt"):
            cmd = [
                PYTHON, os.path.join(ROOT, "canvas_v2.py"), "train",
                "--arch", "ff_gt", "--steps", "4000", "--fp-weight", "0.05",
                "--seed", str(seed), "--amp", "auto", "--save-every", "4000",
                "--out", ckpt,
            ]
            print(f"[run] {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
        eval_json = ckpt + "_eval.json"
        if not os.path.exists(eval_json):
            cmd = [
                PYTHON, os.path.join(ROOT, "canvas_v2.py"), "eval",
                "--ckpt", ckpt, "--count", "200",
                "--iters", "16,32,64,128,256,512",
                "--sc-modes", "std,sc,resc", "--amp", "auto",
            ]
            print(f"[run] {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)


def eval_real_repos_all(rigor_dir: str, out_path: str, round2_dir: str | None = None, round3_dir: str | None = None) -> None:
    ckpt_dir = os.path.join(rigor_dir, "ckpt")
    r2_ckpt = os.path.join(round2_dir or os.path.join(ROOT, "kaggle_out/round2_abl"), "ckpt")
    r3_ckpt = os.path.join(round3_dir or os.path.join(ROOT, "kaggle_out/round3_3s"), "ckpt")
    entries = [
        ("ff_gt_s0", os.path.join(ckpt_dir, "ff_gt_s0")),
        ("ff_gt_s1", os.path.join(r2_ckpt, "ff_gt_s1")),
        ("ff_gt_s2", os.path.join(r2_ckpt, "ff_gt_s2")),
        ("dt_full_s0", os.path.join(ckpt_dir, "dt_full_s0")),
        ("dt_full_s1", os.path.join(r3_ckpt, "dt_full_s1")),
        ("dt_full_s2", os.path.join(r3_ckpt, "dt_full_s2")),
        ("dt_nofp_s0", os.path.join(r2_ckpt, "dt_nofp_s0")),
        ("dt_nofp_s1", os.path.join(ckpt_dir, "dt_nofp_s1")),
        ("dt_nofp_s2", os.path.join(ckpt_dir, "dt_nofp_s2")),
        ("nar_full_s0", os.path.join(ckpt_dir, "nar_full_s0")),
        ("nar_full_s1", os.path.join(r3_ckpt, "nar_full_s1")),
        ("nar_full_s2", os.path.join(r3_ckpt, "nar_full_s2")),
        ("nar_nofp_s0", os.path.join(r2_ckpt, "nar_nofp_s0")),
        ("nar_nofp_s1", os.path.join(ckpt_dir, "nar_nofp_s1")),
        ("nar_nofp_s2", os.path.join(ckpt_dir, "nar_nofp_s2")),
        ("cv2_full_s0_4k", os.path.join(ROOT, "remote_out/abl_cv2_full")),
        ("cv2_full_s1_4k", os.path.join(ROOT, "kaggle_out/cv2_seeds/ckpt/cv2_full_s1")),
        ("cv2_full_s2_4k", os.path.join(ROOT, "kaggle_out/cv2_seeds/ckpt/cv2_full_s2")),
        ("cv2_nofp_s0_4k", os.path.join(ROOT, "remote_out/abl_cv2_no_fp")),
        ("cv2_nofp_s1_4k", os.path.join(ROOT, "kaggle_out/cv2_seeds/ckpt/cv2_nofp_s1")),
        ("cv2_nofp_s2_4k", os.path.join(ROOT, "kaggle_out/cv2_seeds/ckpt/cv2_nofp_s2")),
        ("canvas_v2_12k", os.path.join(ROOT, "remote_out/canvas_v2")),
        ("cv2_nofp_12k", os.path.join(ROOT, "remote_out/cv2_nofp_12k")),
    ]
    entries = [(name, p) for name, p in entries if os.path.exists(p + ".pt")]
    if not entries:
        raise FileNotFoundError("No checkpoints found for real-repo eval")

    # Import eval_real_repos directly so we keep explicit friendly keys and exact 7 local repos.
    sys.path.insert(0, ROOT)
    import torch
    from baselines_cv2 import build_graph_model
    from canvas_v2 import _resolve_amp
    from eval_real_repos import discover_default_repos, eval_model_on_tasks, sample_repo_tasks

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    repos = discover_default_repos(ROOT)
    repo_tasks = {}
    for rname, rpath in repos:
        ts = sample_repo_tasks(rname, rpath, max_tasks=30, seed=42)
        if ts:
            repo_tasks[rname] = ts
            print(f"Repo {rname:20s}: {ts[0]['nodes']:4d} symbols, {len(ts):2d} tasks", flush=True)

    sc_modes = ["std", "sc", "resc"]
    per_model = {}
    for label, ckpt in entries:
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

        per_model[label] = {
            "arch": meta.get("arch", "canvas_v2"),
            "fp_weight": meta.get("fp_weight", 0.05),
            "steps": meta.get("steps"),
            "ckpt_path": os.path.relpath(ckpt, ROOT),
            "modes": {},
        }
        for mode in sc_modes:
            per_repo = {}
            all_tasks = []
            for rname, ts in repo_tasks.items():
                per_repo[rname] = eval_model_on_tasks(model, ts, dev, use_amp, sc_mode=mode, max_iters=128)
                all_tasks.extend(ts)
            overall = eval_model_on_tasks(model, all_tasks, dev, use_amp, sc_mode=mode, max_iters=128)
            per_model[label]["modes"][mode] = {"overall": overall, "per_repo": per_repo}
            print(
                f"{label:16s} [{mode:4s}] OVERALL ({overall['n_tasks']} tasks): "
                f"exact={overall['exact_match']*100:5.1f}% node={overall['node_acc']*100:5.2f}% "
                f"pos_F1={overall['pos_f1']*100:5.1f}%",
                flush=True,
            )

    # Multi-seed summaries where >1 seed exists
    groups = {
        "ff_gt_4k": ["ff_gt_s0", "ff_gt_s1", "ff_gt_s2"],
        "dt_full_4k": ["dt_full_s0", "dt_full_s1", "dt_full_s2"],
        "dt_nofp_4k": ["dt_nofp_s0", "dt_nofp_s1", "dt_nofp_s2"],
        "nar_full_4k": ["nar_full_s0", "nar_full_s1", "nar_full_s2"],
        "nar_nofp_4k": ["nar_nofp_s0", "nar_nofp_s1", "nar_nofp_s2"],
        "cv2_full_4k": ["cv2_full_s0_4k", "cv2_full_s1_4k", "cv2_full_s2_4k"],
        "cv2_nofp_4k": ["cv2_nofp_s0_4k", "cv2_nofp_s1_4k", "cv2_nofp_s2_4k"],
    }
    group_summaries = {}
    for gname, members in groups.items():
        avail = [m for m in members if m in per_model]
        if len(avail) < 2:
            continue
        group_summaries[gname] = {"seeds": avail, "modes": {}}
        for mode in sc_modes:
            m_summary = {}
            for metric in ("exact_match", "node_acc", "pos_precision", "pos_recall", "pos_f1"):
                vals = [per_model[m]["modes"][mode]["overall"][metric] for m in avail]
                m_summary[metric] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "values": vals,
                }
            group_summaries[gname]["modes"][mode] = m_summary

    payload = {
        "repos": {r: {"nodes": ts[0]["nodes"], "n_tasks": len(ts)} for r, ts in repo_tasks.items()},
        "total_tasks": sum(len(ts) for ts in repo_tasks.values()),
        "max_iters": 128,
        "models": per_model,
        "group_summaries": group_summaries,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=1)
    print(f"wrote {out_path}", flush=True)


def _merge_eval_dicts(paths: list[str]) -> dict:
    merged = {}
    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing eval JSON: {p}")
        d = json.load(open(p))
        for k, v in d.items():
            if k not in merged:
                merged[k] = v
    return merged


def _summarize_seeds(seed_dicts: list[dict], seed_labels: list[str], source_files: dict[str, list[str]]) -> dict:
    all_keys = sorted(set.intersection(*(set(d.keys()) for d in seed_dicts)))
    metrics = {}
    for k in all_keys:
        if not isinstance(seed_dicts[0][k], dict) or "acc" not in seed_dicts[0][k]:
            continue
        r512 = [float(d[k]["acc"]["512"]) for d in seed_dicts]
        r128 = [float(d[k]["acc"]["128"]) for d in seed_dicts]
        halt_acc = [float(d[k]["halt_acc"]) for d in seed_dicts]
        halt_it = [float(d[k]["halt_iters"]) for d in seed_dicts]

        def stats(vals):
            return {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "std_pop": float(np.std(vals, ddof=0)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "values": vals,
            }

        metrics[k] = {
            "nodes": int(seed_dicts[0][k]["nodes"]),
            "r512": stats(r512),
            "r128": stats(r128),
            "halt_acc": stats(halt_acc),
            "halt_iters": stats(halt_it),
        }
    return {
        "n_seeds": len(seed_dicts),
        "seeds": seed_labels,
        "sources": source_files,
        "metrics": metrics,
    }


def aggregate_3seed(rigor_dir: str, out_path: str) -> None:
    ckpt_dir = os.path.join(rigor_dir, "ckpt")

    cv2_nofp_sources = {
        "s0": ["remote_out/abl_cv2_no_fp_eval.json", "kaggle_out/stagec_rigor/ckpt/cv2_nofp_s0_resc_eval.json"],
        "s1": ["kaggle_out/cv2_seeds/ckpt/cv2_nofp_s1_eval.json", "kaggle_out/stagec_rigor/ckpt/cv2_nofp_s1_resc_eval.json"],
        "s2": ["kaggle_out/cv2_seeds/ckpt/cv2_nofp_s2_eval.json", "kaggle_out/stagec_rigor/ckpt/cv2_nofp_s2_resc_eval.json"],
    }
    cv2_full_sources = {
        "s0": ["remote_out/abl_cv2_full_eval.json", "kaggle_out/stagec_rigor/ckpt/cv2_full_s0_resc_eval.json"],
        "s1": ["kaggle_out/cv2_seeds/ckpt/cv2_full_s1_eval.json", "kaggle_out/stagec_rigor/ckpt/cv2_full_s1_resc_eval.json"],
        "s2": ["kaggle_out/cv2_seeds/ckpt/cv2_full_s2_eval.json", "kaggle_out/stagec_rigor/ckpt/cv2_full_s2_resc_eval.json"],
    }
    dt_nofp_sources = {
        "s0": ["colab_out/dt_nofp_s0_eval.json"],
        "s1": ["kaggle_out/stagec_rigor/ckpt/dt_nofp_s1_eval.json"],
        "s2": ["kaggle_out/stagec_rigor/ckpt/dt_nofp_s2_eval.json"],
    }
    nar_nofp_sources = {
        "s0": ["colab_out/nar_nofp_s0_eval.json"],
        "s1": ["kaggle_out/stagec_rigor/ckpt/nar_nofp_s1_eval.json"],
        "s2": ["kaggle_out/stagec_rigor/ckpt/nar_nofp_s2_eval.json"],
    }

    ff_gt_sources = {
        "s0": ["colab_out/ff_gt_s0_eval.json"],
        "s1": ["kaggle_out/round2_abl/ckpt/ff_gt_s1_eval.json"],
        "s2": ["kaggle_out/round2_abl/ckpt/ff_gt_s2_eval.json"],
    }
    dt_full_sources = {
        "s0": ["colab_out/dt_full_s0_eval.json"],
        "s1": ["kaggle_out/round3_3s/ckpt/dt_full_s1_eval.json"],
        "s2": ["kaggle_out/round3_3s/ckpt/dt_full_s2_eval.json"],
    }
    nar_full_sources = {
        "s0": ["colab_out/nar_full_s0_eval.json"],
        "s1": ["kaggle_out/round3_3s/ckpt/nar_full_s1_eval.json"],
        "s2": ["kaggle_out/round3_3s/ckpt/nar_full_s2_eval.json"],
    }

    families = {}
    for fam, src_map in [
        ("canvas_v2_nofp_4k", cv2_nofp_sources),
        ("canvas_v2_full_4k", cv2_full_sources),
        ("dt_recall_nofp_4k", dt_nofp_sources),
        ("dt_recall_full_4k", dt_full_sources),
        ("nar_mpnn_nofp_4k", nar_nofp_sources),
        ("nar_mpnn_full_4k", nar_full_sources),
        ("ff_gt_4k", ff_gt_sources),
    ]:
        if fam in ("canvas_v2_full_4k", "ff_gt_4k", "dt_recall_full_4k", "nar_mpnn_full_4k") and not all(
            os.path.exists(os.path.join(ROOT, p)) for ps in src_map.values() for p in ps
        ):
            continue
        seed_labels = list(src_map.keys())
        seed_dicts = [_merge_eval_dicts([os.path.join(ROOT, p) for p in src_map[s]]) for s in seed_labels]
        families[fam] = _summarize_seeds(seed_dicts, seed_labels, src_map)

    # Also include single-seed reference controls (4k s0) for complete table generation
    single_seed_controls = {}
    for name, rel in [
        ("ff_gt_s0_4k", "colab_out/ff_gt_s0_eval.json"),
        ("dt_recall_full_s0_4k", "colab_out/dt_full_s0_eval.json"),
        ("nar_mpnn_full_s0_4k", "colab_out/nar_full_s0_eval.json"),
    ]:
        full_p = os.path.join(ROOT, rel)
        if os.path.exists(full_p):
            single_seed_controls[name] = _summarize_seeds([json.load(open(full_p))], ["s0"], {"s0": [rel]})

    # Key headline comparison table across OOD benchmarks
    headline_keys = [
        "maze|10", "maze|10|sc", "maze|10|resc",
        "maze|15", "maze|15|sc", "maze|15|resc",
        "add|96", "add|96|resc",
        "deps|128", "deps|128|sc", "deps|128|resc",
        "deps|256", "deps|256|sc", "deps|256|resc",
        "deps|512", "deps|512|sc", "deps|512|resc",
        "code_impact|128", "code_impact|128|sc", "code_impact|128|resc",
        "code_impact|256", "code_impact|256|sc", "code_impact|256|resc",
    ]
    headline = {}
    for fam, obj in families.items():
        headline[fam] = {}
        for k in headline_keys:
            if k in obj["metrics"]:
                m = obj["metrics"][k]
                headline[fam][k] = {
                    "r512_mean": m["r512"]["mean"],
                    "r512_std": m["r512"]["std"],
                    "halt_acc_mean": m["halt_acc"]["mean"],
                    "halt_acc_std": m["halt_acc"]["std"],
                    "halt_iters_mean": m["halt_iters"]["mean"],
                    "r512_values": m["r512"]["values"],
                    "halt_acc_values": m["halt_acc"]["values"],
                }

    payload = {
        "protocol": {
            "steps": 4000,
            "eval_count": 200,
            "sc_modes": ["std", "sc", "resc"],
            "std_convention": "sample_std_ddof1",
        },
        "headline": headline,
        "families": families,
        "single_seed_controls": single_seed_controls,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=1)
    print(f"wrote {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("push-s1")
    p1.add_argument("--slug", default="loopdiff-stagec-rigor")

    p2 = sub.add_parser("push-s2")
    p2.add_argument("--slug", default="loopdiff-stagec-rigor-s2")

    pall = sub.add_parser("push-all")
    pall.add_argument("--slug", default="loopdiff-stagec-rigor-v2")

    pr2 = sub.add_parser("push-round2")
    pr2.add_argument("--slug", default="loopdiff-round2-abl")

    pr2f = sub.add_parser("push-round2-ffgt")
    pr2f.add_argument("--slug", default="loopdiff-round2-ffgt")

    pr3 = sub.add_parser("push-round3")
    pr3.add_argument("--slug", default="loopdiff-round3-3s")

    pff = sub.add_parser("train-ffgt-local")
    pff.add_argument("--out", default=os.path.join(ROOT, "kaggle_out/round2_abl"))

    ps = sub.add_parser("status")
    ps.add_argument("--slugs", default="loopdiff-stagec-rigor-v2")

    pp = sub.add_parser("pull")
    pp.add_argument("--slugs", default="loopdiff-stagec-rigor-v2")
    pp.add_argument("--out", default=os.path.join(ROOT, "kaggle_out/stagec_rigor"))

    pc = sub.add_parser("eval-cv2-resc")
    pc.add_argument("--out", default=os.path.join(ROOT, "kaggle_out/stagec_rigor"))
    pc.add_argument("--nofp-only", action="store_true")

    pr = sub.add_parser("eval-real-repos")
    pr.add_argument("--rigor-dir", default=os.path.join(ROOT, "kaggle_out/stagec_rigor"))
    pr.add_argument("--out", default=os.path.join(ROOT, "remote_out/real_repos_all_baselines.json"))

    pa = sub.add_parser("aggregate")
    pa.add_argument("--rigor-dir", default=os.path.join(ROOT, "kaggle_out/stagec_rigor"))
    pa.add_argument("--out", default=os.path.join(ROOT, "remote_out/stagec_3seed_summary.json"))

    a = ap.parse_args()
    if a.cmd == "push-s1":
        push_kernel(a.slug, cmds_s1())
    elif a.cmd == "push-s2":
        push_kernel(a.slug, cmds_s2())
    elif a.cmd == "push-all":
        push_kernel(a.slug, cmds_all())
    elif a.cmd == "push-round2":
        push_kernel(a.slug, cmds_round2(), code_files=ROUND2_CODE)
    elif a.cmd == "push-round2-ffgt":
        push_kernel(a.slug, cmds_round2_ffgt(), code_files=STAGE_C_CODE)
    elif a.cmd == "push-round3":
        push_kernel(a.slug, cmds_round3(), code_files=STAGE_C_CODE)
    elif a.cmd == "train-ffgt-local":
        train_ffgt_local(a.out)
    elif a.cmd == "status":
        check_status([s.strip() for s in a.slugs.split(",") if s.strip()])
    elif a.cmd == "pull":
        pull_outputs([s.strip() for s in a.slugs.split(",") if s.strip()], a.out)
    elif a.cmd == "eval-cv2-resc":
        eval_cv2_resc(a.out, include_full=not a.nofp_only)
    elif a.cmd == "eval-real-repos":
        eval_real_repos_all(a.rigor_dir, a.out)
    elif a.cmd == "aggregate":
        aggregate_3seed(a.rigor_dir, a.out)


if __name__ == "__main__":
    main()
