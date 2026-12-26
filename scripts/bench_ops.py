#!/usr/bin/env python3
"""CPU matmul baselines matching torch/bench_tests.blood shapes.

Prints median ms and GFLOP/s for PyTorch (1 thread and all threads) and NumPy.
"""
import time

import numpy as np
import torch

SHAPES = [(64, 784, 128), (784, 64, 128), (512, 512, 512), (1024, 1024, 1024)]


def time_torch(m, k, n, threads, dtype=np.float32):
    if threads > 0:
        torch.set_num_threads(threads)
    a = torch.randn(m, k, dtype=torch.float32)
    b = torch.randn(k, n, dtype=torch.float32)
    for _ in range(2):
        c = a @ b
    runs = []
    for _ in range(9):
        t0 = time.perf_counter()
        c = a @ b
        runs.append((time.perf_counter() - t0) * 1000)
    ms = sorted(runs)[len(runs) // 2]
    gflops = 2 * m * k * n / (ms / 1000) / 1e9
    return ms, gflops


def time_numpy(m, k, n):
    a = np.random.randn(m, k).astype(np.float32)
    b = np.random.randn(k, n).astype(np.float32)
    for _ in range(2):
        c = a @ b
    runs = []
    for _ in range(9):
        t0 = time.perf_counter()
        c = a @ b
        runs.append((time.perf_counter() - t0) * 1000)
    ms = sorted(runs)[len(runs) // 2]
    gflops = 2 * m * k * n / (ms / 1000) / 1e9
    return ms, gflops


def main():
    print(f"torch {torch.__version__}, numpy {np.__version__}, torch default threads {torch.get_num_threads()}")
    print(f"{'shape':>16} {'torch 1t ms':>12} {'GFLOP/s':>9} {'torch all ms':>13} {'GFLOP/s':>9} {'numpy ms':>10} {'GFLOP/s':>9}")
    for m, k, n in SHAPES:
        ms1, gf1 = time_torch(m, k, n, 1)
        msa, gfa = time_torch(m, k, n, 0)
        msn, gfn = time_numpy(m, k, n)
        print(f"{m}x{k}x{n:>4} {ms1:12.3f} {gf1:9.1f} {msa:13.3f} {gfa:9.1f} {msn:10.3f} {gfn:9.1f}")


if __name__ == "__main__":
    main()
