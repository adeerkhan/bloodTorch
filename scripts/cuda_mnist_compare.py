#!/usr/bin/env python3
"""Compare GPU MNIST MLP training (cuda_demo mnist) with CPU Blood and PyTorch.

Same model (784-128-10 ReLU), same BendTorch initial weights (data/bendtorch/mnist/init.bin),
same seeded shuffle (std.rand seeded 0) and batch size 64, AdamW lr 1e-3 wd 0.01, 1 epoch.
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent


def splitmix(state):
    state = (state + 11400714819323198485) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 13787848793156543929) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 10723151780598845931) & 0xFFFFFFFFFFFFFFFF
    return state, (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


class Rng:
    def __init__(self):
        self.state = 0

    def next(self):
        self.state, v = splitmix(self.state)
        return v

    def below(self, n):
        skip = ((1 << 64) - n) % n
        while True:
            x = self.next()
            if x >= skip:
                return x % n

    def shuffle(self, xs):
        i = len(xs)
        while i > 1:
            j = self.below(i)
            i -= 1
            if j != i:
                xs[i], xs[j] = xs[j], xs[i]


def torch_twin():
    torch.set_num_threads(1)
    order = list(range(60000))
    Rng().shuffle(order)
    raw = np.fromfile("data/bendtorch/mnist/init.bin", dtype="<f4")

    def imgs(p):
        b = np.fromfile(p, dtype=np.uint8)
        n = int.from_bytes(b[4:8], "big")
        return torch.from_numpy(b[16:].reshape(n, 784).astype(np.float32) / 255.0)

    def labs(p):
        b = np.fromfile(p, dtype=np.uint8)
        return torch.from_numpy(b[8:].astype(np.int64))

    tx = imgs("data/bendtorch/mnist/train-images-idx3-ubyte")
    ty = labs("data/bendtorch/mnist/train-labels-idx1-ubyte")
    ex = imgs("data/bendtorch/mnist/t10k-images-idx3-ubyte")
    ey = labs("data/bendtorch/mnist/t10k-labels-idx1-ubyte")
    w1 = torch.tensor(raw[:128 * 784].reshape(128, 784).copy(), requires_grad=True)
    b1 = torch.tensor(raw[128 * 784:128 * 784 + 128].copy(), requires_grad=True)
    w2 = torch.tensor(raw[128 * 784 + 128:128 * 784 + 128 + 10 * 128].reshape(10, 128).copy(), requires_grad=True)
    b2 = torch.tensor(raw[128 * 784 + 128 + 10 * 128:].copy(), requires_grad=True)
    opt = torch.optim.AdamW([w1, b1, w2, b2], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    total, seen = 0.0, 0
    for bi in range(0, 60000, 64):
        idx = torch.tensor(order[bi:bi + 64])
        xb, yb = tx[idx], ty[idx]
        logits = torch.relu(xb @ w1.T + b1) @ w2.T + b2
        loss = F.cross_entropy(logits, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += float(loss.detach()) * len(idx)
        seen += len(idx)
    with torch.no_grad():
        logits = torch.relu(ex @ w1.T + b1) @ w2.T + b2
        acc = (logits.argmax(1) == ey).float().mean().item() * 100
    return total / seen, acc


def main():
    os.chdir(ROOT)
    env = dict(os.environ)
    deps = str(ROOT / ".deps/cuda/lib")
    env["LIBRARY_PATH"] = deps + ":" + env.get("LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = deps + ":" + env.get("LD_LIBRARY_PATH", "")
    env["PYTHONWARNINGS"] = "ignore"

    cpu_out = subprocess.run(
        ["blood", "run", "--release", "demos.main", "--", "--epochs", "1", "--bend-init",
         "--data", "data/bendtorch/mnist"],
        capture_output=True, text=True, check=True, env=env).stdout
    with tempfile.TemporaryDirectory() as tmp:
        binary = str(Path(tmp) / "cuda_demo")
        subprocess.run(["blood", "build", "--release", "cuda_demo.main", "-o", binary],
                       check=True, capture_output=True, text=True, env=env)
        gpu_out = subprocess.run([binary, "mnist", "1"], capture_output=True, text=True,
                                  check=True, env=env).stdout
    cpu_loss = float(re.search(r"loss (\S+)", cpu_out).group(1))
    cpu_acc = float(re.search(r"test_acc ([\d.]+)%", cpu_out).group(1))
    cpu_ms = int(re.search(r"train_ms (\d+)", cpu_out).group(1))
    gpu_loss = float(re.search(r"loss=(\S+)", gpu_out).group(1))
    gpu_acc = float(re.search(r"test_acc=([\d.]+)%", gpu_out).group(1))
    gpu_ms = int(re.search(r"train_ms=(\d+)", gpu_out).group(1))
    gpu_eval_ms = int(re.search(r"eval_ms=(\d+)", gpu_out).group(1))
    t_loss, t_acc = torch_twin()

    py_cu130 = os.environ.get("BLOODTORCH_CU130_PY", "/home/adeerkhan/github/blood/.venv-cu130/bin/python")
    gpu_row = None
    if Path(py_cu130).exists():
        try:
            gpu_out = subprocess.run([py_cu130, "scripts/torch_gpu_mnist.py", "--device", "cuda"],
                                      capture_output=True, text=True, check=True, env=env).stdout
            gpu_row = gpu_out.strip().splitlines()[-1]
        except Exception:
            gpu_row = None
    print("| engine | train ms | loss | test acc |")
    print("|---|---:|---:|---:|")
    print(f"| Blood GPU (RTX 5060, cuBLAS + NVRTC kernels) | {gpu_ms} | {gpu_loss:.7f} | {gpu_acc:.2f}% |")
    if gpu_row is not None:
        tms = float(re.search(r"train_ms=([\d.]+)", gpu_row).group(1))
        gl = float(re.search(r"loss=([\d.]+)", gpu_row).group(1))
        ga = float(re.search(r"test_acc=([\d.]+)%", gpu_row).group(1))
        print(f"| PyTorch GPU (torch 2.14.1+cu130, eager) | {tms:.0f} | {gl:.7f} | {ga:.2f}% |")
    print(f"| Blood CPU parallel (28t PoolTasks) | {cpu_ms} | {cpu_loss:.7f} | {cpu_acc:.2f}% |")
    print(f"| PyTorch CPU 1 thread | n/a | {t_loss:.7f} | {t_acc:.2f}% |")
    print(f"GPU eval ms: {gpu_eval_ms}; speedup GPU vs CPU Blood train: {cpu_ms / max(gpu_ms, 1):.1f}x")
    ok = abs(gpu_acc - cpu_acc) <= 0.1 and abs(gpu_loss - cpu_loss) <= 1e-3
    print(("cuda mnist: PASS" if ok else "cuda mnist: FAIL"))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
