#!/usr/bin/env python3
"""PyTorch reference for the bloodTorch MNIST MLP demo.

Loads the raw IDX files, trains 784-128-10 ReLU MLP with Adam (same defaults as
demos/mnist.blood), and prints load/epoch/test-accuracy numbers.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def load_images(path: Path):
    raw = path.read_bytes()
    assert len(raw) >= 16 and int.from_bytes(raw[:4], "big") == 2051
    n = int.from_bytes(raw[4:8], "big")
    rows = int.from_bytes(raw[8:12], "big")
    cols = int.from_bytes(raw[12:16], "big")
    x = np.frombuffer(raw, dtype=np.uint8, offset=16).astype(np.float32) / 255.0
    return torch.from_numpy(x.reshape(n, rows * cols).copy()), n, rows * cols


def load_labels(path: Path):
    raw = path.read_bytes()
    assert len(raw) >= 8 and int.from_bytes(raw[:4], "big") == 2049
    n = int.from_bytes(raw[4:8], "big")
    y = np.frombuffer(raw, dtype=np.uint8, offset=8).astype(np.int64)
    return torch.from_numpy(y.copy()), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mnist")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--train-limit", type=int, default=0)
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    t0 = time.perf_counter()
    d = Path(args.data)
    train_x, train_n, dim = load_images(d / "train-images-idx3-ubyte")
    train_y, _ = load_labels(d / "train-labels-idx1-ubyte")
    test_x, test_n, _ = load_images(d / "t10k-images-idx3-ubyte")
    test_y, _ = load_labels(d / "t10k-labels-idx1-ubyte")
    if args.train_limit > 0:
        train_n = min(train_n, args.train_limit)
        train_x, train_y = train_x[:train_n], train_y[:train_n]
    train_x, train_y = train_x.to(device), train_y.to(device)
    test_x, test_y = test_x.to(device), test_y.to(device)
    load_ms = (time.perf_counter() - t0) * 1000
    print(f"loaded train={train_n} test={test_n} dim={dim} in {load_ms:.0f} ms")

    model = nn.Sequential(
        nn.Linear(dim, args.hidden),
        nn.ReLU(),
        nn.Linear(args.hidden, 10),
    )
    # Match Blood's He normal init (std = sqrt(2 / fan_in)).
    for m in model:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, (2.0 / m.in_features) ** 0.5)
            nn.init.zeros_(m.bias)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        t_epoch = time.perf_counter()
        perm = torch.randperm(train_n, device=device)
        total_loss = 0.0
        seen = 0
        for start in range(0, train_n, args.batch):
            idx = perm[start:start + args.batch]
            xb = train_x[idx]
            yb = train_y[idx]
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * idx.numel()
            seen += idx.numel()
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_ms = (time.perf_counter() - t_epoch) * 1000
        model.eval()
        correct = 0
        with torch.no_grad():
            for start in range(0, test_n, 1000):
                xb = test_x[start:start + 1000]
                yb = test_y[start:start + 1000]
                correct += (model(xb).argmax(1) == yb).sum().item()
        model.train()
        acc = correct * 100.0 / test_n
        print(
            f"epoch {epoch + 1}/{args.epochs} loss {total_loss / seen:.7g} "
            f"test_acc {acc:.2f}% train_ms {epoch_ms:.0f}"
        )


if __name__ == "__main__":
    main()
