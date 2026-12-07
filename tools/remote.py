"""Run lab jobs on a remote SSH GPU box in detached tmux sessions.

  python tools/remote.py push                      # rsync code (no ckpt/pools/.venv/kaggle outputs)
  python tools/remote.py setup                     # uv venv + torch (CUDA) + jax[cuda12] + deps
  python tools/remote.py run <name> "<cmd>"        # push, then run cmd in tmux session <name>, log to logs/<name>.log
  python tools/remote.py status                    # tmux sessions, GPU usage, last line of each job log
  python tools/remote.py log <name> [N]            # tail a job log
  python tools/remote.py stop <name>               # kill the tmux session
  python tools/remote.py pull <remote_path> [local_dir]   # rsync results back (default ./remote_out)
  python tools/remote.py sh "<cmd>"                # one-off command in the remote lab dir
"""
import os
import shlex
import subprocess
import sys

HOST = os.environ.get("REMOTE_SSH_HOST", "user@remote-gpu")
RDIR = "$HOME/loopdiff-lab"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", HOST]
EXCLUDE = [".venv", "ckpt", "pools", "kaggle", "kaggle_out", "remote_out", "__pycache__", "logs",
           "*.npy", "*.npz", "*.pt", "results*.json", "logs_*", ".git"]


def ssh(cmd, check=True, capture=False):
    script = f"cd {RDIR} 2>/dev/null || mkdir -p {RDIR} && cd {RDIR}; {cmd}"
    full = SSH + ["bash -lc " + shlex.quote(script)]  # remote login shell is zsh; run everything in bash
    r = subprocess.run(full, text=True, capture_output=capture)
    if check and r.returncode != 0:
        sys.exit(r.returncode)
    return r.stdout if capture else r.returncode


def push():
    ssh("true")
    args = ["rsync", "-az"] + sum([["--exclude", e] for e in EXCLUDE], []) + \
           ["-e", "ssh -o BatchMode=yes", "./", f"{HOST}:loopdiff-lab/"]
    subprocess.run(args, check=True)


SETUP = r"""
set -e
export PATH=$HOME/.local/bin:$PATH
uv venv -q --python 3.12 .venv 2>/dev/null || true
uv pip install -q --python .venv/bin/python torch numpy pytest websocket-client sympy scikit-learn \
    transformers datasets peft accelerate optax "jax[cuda12]"
.venv/bin/python - <<'EOF'
import torch, jax
print("torch", torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("jax", jax.__version__, jax.devices())
EOF
"""


def main():
    cmd = sys.argv[1]
    if cmd == "push":
        push()
        print("pushed")
    elif cmd == "setup":
        push()
        ssh(SETUP)
    elif cmd == "run":
        name, job = sys.argv[2], sys.argv[3]
        push()
        inner = f"cd {RDIR} && export PATH=$HOME/.local/bin:$PATH && source .venv/bin/activate && (\n{job}\n) 2>&1 | tee -a logs/{name}.log; echo EXIT=$? >> logs/{name}.log"
        ssh(f"mkdir -p logs && tmux new-session -d -s {shlex.quote(name)} {shlex.quote('bash -lc ' + shlex.quote(inner))} && echo started {name}")
    elif cmd == "status":
        ssh("tmux ls 2>/dev/null || echo 'no tmux sessions'; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader; "
            "shopt -s nullglob; for f in logs/*.log; do echo \"$f: $(tail -n1 \"$f\" | cut -c1-160)\"; done", check=False)
    elif cmd == "log":
        n = sys.argv[3] if len(sys.argv) > 3 else "40"
        ssh(f"tail -n {n} logs/{sys.argv[2]}.log", check=False)
    elif cmd == "stop":
        ssh(f"tmux kill-session -t {shlex.quote(sys.argv[2])}", check=False)
    elif cmd == "pull":
        dst = sys.argv[3] if len(sys.argv) > 3 else "remote_out/"
        subprocess.run(["rsync", "-az", "-e", "ssh -o BatchMode=yes", f"{HOST}:loopdiff-lab/{sys.argv[2]}", dst], check=True)
    elif cmd == "sh":
        ssh(f"export PATH=$HOME/.local/bin:$PATH; [ -f .venv/bin/activate ] && source .venv/bin/activate; {sys.argv[2]}", check=False)


if __name__ == "__main__":
    main()
