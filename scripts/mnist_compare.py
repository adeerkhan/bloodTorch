#!/usr/bin/env python3
"""Run the MNIST MLP at several configurations in Blood and PyTorch (CPU).

Prints one markdown table. Each command runs as its own process; timings are
single representative runs on this machine (laptop noise applies).
"""
import re
import subprocess
import sys

BLOOD = ["blood", "run", "--release", "demos.main", "--"]
TORCH = [sys.executable, "scripts/mnist_torch.py"]

CONFIGS = [
    ("default", ["--epochs", "2", "--hidden", "128", "--batch", "64"]),
    ("wide h=512", ["--epochs", "1", "--hidden", "512", "--batch", "64"]),
    ("batch=256", ["--epochs", "1", "--hidden", "128", "--batch", "256"]),
]


def run_blood(extra):
    out = subprocess.run(BLOOD + extra, capture_output=True, text=True, check=True).stdout
    epochs = []
    for line in out.splitlines():
        m = re.match(r"epoch (\d+)/(\d+) loss (\S+) test_acc ([\d.]+)% train_ms (\d+)", line)
        if m:
            epochs.append((int(m.group(5)), float(m.group(4)), float(m.group(3))))
    return epochs


def run_torch(extra, threads):
    args = TORCH + extra + (["--threads", str(threads)] if threads else [])
    out = subprocess.run(args, capture_output=True, text=True, check=True).stdout
    epochs = []
    for line in out.splitlines():
        m = re.match(r"epoch (\d+)/(\d+) loss (\S+) test_acc ([\d.]+)% train_ms (\d+)", line)
        if m:
            epochs.append((int(m.group(5)), float(m.group(4)), float(m.group(3))))
    return epochs


def main():
    print("| Config | Run | Epoch ms | Test acc | Loss |")
    print("|---|---|---:|---:|---:|")
    for label, extra in CONFIGS:
        runs = [
            ("Blood parallel", lambda: run_blood(extra)),
            ("Blood sequential", lambda: run_blood(extra + ["--seq"])),
            ("PyTorch 1 thread", lambda: run_torch(extra, 1)),
            ("PyTorch default", lambda: run_torch(extra, 0)),
        ]
        for name, fn in runs:
            try:
                epochs = fn()
            except subprocess.CalledProcessError as e:
                print(f"| {label} | {name} | FAILED | | {e} |")
                continue
            ms = sum(e[0] for e in epochs) / len(epochs)
            acc = epochs[-1][1]
            loss = epochs[-1][2]
            print(f"| {label} | {name} | {ms:.0f} | {acc:.2f}% | {loss:.4f} |")


if __name__ == "__main__":
    main()
