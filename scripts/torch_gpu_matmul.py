#!/usr/bin/env python3
"""PyTorch GPU matmul baseline for the bloodTorch CUDA shapes.

Run with a torch build that has sm_120 kernels, e.g.
  /home/adeerkhan/github/blood/.venv-cu130/bin/python scripts/torch_gpu_matmul.py
"""
import statistics
import time

import torch

SHAPES = [(64, 784, 128), (784, 64, 128), (512, 512, 512), (1024, 1024, 1024)]


def main():
    print(f"torch {torch.__version__} cuda {torch.version.cuda} device {torch.cuda.get_device_name(0)} "
          f"cap {torch.cuda.get_device_capability(0)}")
    print("| shape | torch GPU single ms | GFLOP/s | batched ms | batched GFLOP/s |")
    print("|---|---:|---:|---:|---:|")
    for m, k, n in SHAPES:
        a = torch.randn(m, k, device="cuda")
        b = torch.randn(k, n, device="cuda")
        for _ in range(3):
            c = a @ b
        torch.cuda.synchronize()
        times = []
        for _ in range(9):
            t0 = time.perf_counter()
            c = a @ b
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        single = statistics.median(times)
        flops = 2 * m * k * n
        # Batched: 100 launches (20 for >=512) between two syncs
        reps = 20 if m >= 512 else 100
        for _ in range(reps):
            c = a @ b
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            c = a @ b
        torch.cuda.synchronize()
        batched = (time.perf_counter() - t0) * 1000 / reps
        print(f"| {m}x{k}x{n} | {single:.4f} | {flops / single / 1e6:.1f} | {batched:.4f} | {flops / batched / 1e6:.1f} |")


if __name__ == "__main__":
    main()
