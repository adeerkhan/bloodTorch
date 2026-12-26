#!/usr/bin/env python3
"""PyTorch MNIST MLP baseline matching cuda_demo's GPU run.

Uses the same BendTorch init.bin, the same std.rand SplitMix64 seeded-0 shuffle,
batch 64, AdamW lr 1e-3 wd 0.01, 1 epoch, and test batch 1000 as
cuda_demo mnist. Run with a torch build that has sm_120 kernels
(torch==2.14.1+cu130 in an isolated venv on this machine):

  /home/adeerkhan/github/blood/.venv-cu130/bin/python scripts/torch_gpu_mnist.py --device cuda
"""
import argparse
import time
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


def imgs(p):
    b = np.fromfile(p, dtype=np.uint8)
    n = int.from_bytes(b[4:8], "big")
    return torch.from_numpy(b[16:].reshape(n, 784).astype(np.float32) / 255.0)


def labs(p):
    b = np.fromfile(p, dtype=np.uint8)
    return torch.from_numpy(b[8:].astype(np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(1)
    dev = torch.device(args.device)
    data = ROOT / "data/bendtorch/mnist"
    raw = np.fromfile(data / "init.bin", dtype="<f4")
    w1 = torch.tensor(raw[:128 * 784].reshape(128, 784).copy(), device=dev, requires_grad=True)
    b1 = torch.tensor(raw[128 * 784:128 * 784 + 128].copy(), device=dev, requires_grad=True)
    w2 = torch.tensor(raw[128 * 784 + 128:128 * 784 + 128 + 10 * 128].reshape(10, 128).copy(), device=dev, requires_grad=True)
    b2 = torch.tensor(raw[128 * 784 + 128 + 10 * 128:].copy(), device=dev, requires_grad=True)
    tx = imgs(data / "train-images-idx3-ubyte").to(dev)
    ty = labs(data / "train-labels-idx1-ubyte").to(dev)
    ex = imgs(data / "t10k-images-idx3-ubyte").to(dev)
    ey = labs(data / "t10k-labels-idx1-ubyte").to(dev)
    order = list(range(60000))
    Rng().shuffle(order)
    # Warm up CUDA/cuBLAS/cuDNN handles (one forward/backward/step), then restore the
    # initial weights and optimizer so the timed epoch starts from init.bin exactly.
    opt = torch.optim.AdamW([w1, b1, w2, b2], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    w_idx = torch.tensor(order[:64], device=dev)
    w_logits = torch.relu(tx[w_idx] @ w1.T + b1) @ w2.T + b2
    w_loss = F.cross_entropy(w_logits, ty[w_idx])
    opt.zero_grad()
    w_loss.backward()
    opt.step()
    with torch.no_grad():
        w1.copy_(torch.tensor(raw[:128 * 784].reshape(128, 784)))
        b1.copy_(torch.tensor(raw[128 * 784:128 * 784 + 128]))
        w2.copy_(torch.tensor(raw[128 * 784 + 128:128 * 784 + 128 + 10 * 128].reshape(10, 128)))
        b2.copy_(torch.tensor(raw[128 * 784 + 128 + 10 * 128:]))
    w1.grad = None; b1.grad = None; w2.grad = None; b2.grad = None
    opt = torch.optim.AdamW([w1, b1, w2, b2], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    total_loss = 0.0
    for epoch in range(args.epochs):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        total_loss = torch.zeros((), device=dev)
        for bi in range(0, 60000, 64):
            idx = torch.tensor(order[bi:bi + 64], device=dev)
            xb, yb = tx[idx], ty[idx]
            logits = torch.relu(xb @ w1.T + b1) @ w2.T + b2
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss = total_loss + loss.detach() * len(idx)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        train_ms = (time.perf_counter() - t0) * 1000
        total_loss = float(total_loss.item())
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        correct = 0
        with torch.no_grad():
            for bi in range(0, 10000, 1000):
                xb = ex[bi:bi + 1000]
                yb = ey[bi:bi + 1000]
                logits = torch.relu(xb @ w1.T + b1) @ w2.T + b2
                correct += int((logits.argmax(1) == yb).sum().item())
        if dev.type == "cuda":
            torch.cuda.synchronize()
        eval_ms = (time.perf_counter() - t1) * 1000
        acc = correct * 100.0 / 10000
        print(f"device={dev} torch={torch.__version__} epoch={epoch + 1}/{args.epochs} "
              f"loss={total_loss / 60000:.7f} test_acc={acc:.2f}% train_ms={train_ms:.1f} eval_ms={eval_ms:.1f}")


if __name__ == "__main__":
    main()
