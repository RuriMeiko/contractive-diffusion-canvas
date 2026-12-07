"""Build and push a Kaggle script kernel that runs a queue of lab commands.

  python tools/kaggle_job.py push <name> <accelerator> "<cmd1>" "<cmd2>" ...
      accelerator: TpuV5E8 | NvidiaTeslaT4 | none
  python tools/kaggle_job.py status <name>
  python tools/kaggle_job.py output <name> <local_dir>

The kernel unpacks the lab code (embedded as a base64 tarball) into /tmp/lab, generates
the maze pools there, then runs each command from /tmp/lab. Commands should write
checkpoints/logs under /kaggle/working (the only directory Kaggle keeps as output).
"""
import base64
import io
import json
import os
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KAGGLE = os.path.join(ROOT, ".venv", "bin", "kaggle")
CODE = ["data.py", "models.py", "common.py", "train.py", "jax_train.py", "evaluate.py", "canvas.py",
        "canvas_v2.py", "baselines_cv2.py", "data_text_canvas.py", "text_canvas.py", "eval_text_canvas.py",
        "inline_canvas.py", "inline_canvas_v2.py", "train_inline_agent.py",
        "code_graph.py", "jax_inline_qwen.py", "jax_inline_v2.py",
        "chem.py", "mvpa_hash.py", "mvpa_pca.py", "mvpa_data.py", "mvpa_stream.py", "mvpa_train.py"]

RUNNER = r'''
import base64, io, os, subprocess, sys, tarfile, time
T0 = time.time()
LAB, OUT = "/tmp/lab", "/kaggle/working"
os.makedirs(LAB, exist_ok=True); os.makedirs(f"{OUT}/logs", exist_ok=True); os.makedirs(f"{OUT}/ckpt", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE_B64)), mode="r:gz").extractall(LAB)
os.chdir(LAB)

def sh(cmd, log=None):
    print(f"\n[{time.time()-T0:7.0f}s] $ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    f = open(log, "a") if log else None
    for line in p.stdout:
        if "Warning" in line or "warn(" in line:
            continue
        sys.stdout.write(line); sys.stdout.flush()
        if f: f.write(line); f.flush()
    return p.wait()

if NEEDS_JAX:
    want = "tpu" if ACCEL.startswith("Tpu") else "gpu"
    if sh(f'python -c "import jax; d=jax.devices(); print(d); assert d[0].platform==\'{want}\'"') != 0:
        sh('pip install -q -U "jax[tpu]" optax' if want == "tpu" else 'pip install -q -U "jax[cuda12]" optax')
        sh('python -c "import jax; print(jax.devices())"')
    sh('python -c "import optax" || pip install -q optax')
if NEEDS_INLINE_DEPS:
    sh('python -c "import ml_dtypes, transformers, datasets, safetensors, huggingface_hub, peft, accelerate" || pip install -q ml_dtypes transformers datasets safetensors huggingface_hub peft accelerate')
sh("nproc; free -g | head -2; python -c 'import torch; print(torch.__version__, torch.cuda.is_available())' || true")
import re as _re
if any(_re.search(r"(^|\s)(train\.py|jax_train\.py)", c) for c in CMDS):
    sh('python -c "import train; train.get_pools()"')
for i, cmd in enumerate(CMDS):
    rc = sh(cmd, f"{OUT}/logs/job{i}.log")
    print(f"[{time.time()-T0:7.0f}s] exit {rc}", flush=True)
print("ALL DONE", flush=True)
'''


def username():
    return json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"]


def push(name, accel, cmds):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for f in CODE:
            t.add(os.path.join(ROOT, f), arcname=f)
    b64 = base64.b64encode(buf.getvalue()).decode()
    d = os.path.join(ROOT, "kaggle", name)
    os.makedirs(d, exist_ok=True)
    script = (f"CODE_B64 = {b64!r}\nCMDS = {cmds!r}\nNEEDS_JAX = {any(('jax_train' in c) or ('canvas.py' in c) or ('jax_inline_qwen' in c) or ('jax_inline_v2' in c) for c in cmds)!r}\nNEEDS_INLINE_DEPS = {any(('jax_inline_qwen' in c) or ('jax_inline_v2' in c) or ('inline_canvas_v2' in c) or ('train_inline_agent' in c) or ('text_canvas' in c) for c in cmds)!r}\nACCEL = {accel!r}\n" + RUNNER)
    open(os.path.join(d, "run.py"), "w").write(script)
    meta = {"id": f"{username()}/{name}", "title": name, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": accel.startswith("Nvidia"),
            "enable_tpu": accel.startswith("Tpu"), "enable_internet": True,
            "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [f"{username()}/{k}" for k in os.environ.get("KAGGLE_KERNEL_SOURCES", "").split(",") if k]}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    args = [KAGGLE, "kernels", "push", "-p", d] + (["--accelerator", accel] if accel != "none" else [])
    subprocess.run(args, check=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "push":
        push(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif cmd == "status":
        subprocess.run([KAGGLE, "kernels", "status", f"{username()}/{sys.argv[2]}"])
    elif cmd == "output":
        os.makedirs(sys.argv[3], exist_ok=True)
        subprocess.run([KAGGLE, "kernels", "output", f"{username()}/{sys.argv[2]}", "-p", sys.argv[3]])
