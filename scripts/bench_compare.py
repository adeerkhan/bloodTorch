#!/usr/bin/env python3
"""Compare Blood's kernels with PyTorch and NumPy, without thread-switch noise.

Runs each PyTorch thread configuration in its own subprocess (changing
`torch.set_num_threads` inside one process leaves OpenMP pools spinning and
corrupts later measurements on this machine), runs the Blood bench suite, and
prints one markdown report.

Usage: python3 scripts/bench_compare.py
Requires `blood` on PATH and `torch`/`numpy` installed.
"""
import json
import os
import subprocess
import sys
import time

SHAPES = [(64, 784, 128), (784, 64, 128), (512, 512, 512), (1024, 1024, 1024)]
BLOOD_CHUNKS = {64: 4, 784: 16, 512: 16, 1024: 16}
BLOOD_BENCH_KEYS = {
    (64, 784, 128): "matmul_64x784x128",
    (784, 64, 128): "matmul_784x64x128",
    (512, 512, 512): "matmul_512x512x512",
    (1024, 1024, 1024): "matmul_1024x1024x1024",
}


def median_ms(fn, reps=9, warmup=2):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return sorted(times)[len(times) // 2]


def worker(threads):
    import numpy as np
    import torch

    if threads > 0:
        torch.set_num_threads(threads)
    default_threads = torch.get_num_threads()

    out = {"threads": default_threads, "matmul": {}, "add_ms": 0.0, "adam_ms": 0.0}
    for m, k, n in SHAPES:
        a = torch.randn(m, k, dtype=torch.float32)
        b = torch.randn(k, n, dtype=torch.float32)
        ms = median_ms(lambda: a @ b)
        out["matmul"][f"{m}x{k}x{n}"] = ms

    n = 1_048_576
    ta = torch.randn(n)
    tb = torch.randn(n)
    out["add_ms"] = median_ms(lambda: ta + tb)

    import torch.nn.functional as Fn
    logits = torch.sin(torch.arange(64 * 65, dtype=torch.float32) * 0.01).reshape(64, 65)
    targets = torch.arange(64) % 65
    out["ce_ms"] = median_ms(lambda: Fn.cross_entropy(logits, targets))
    out["softmax_ms"] = median_ms(lambda: logits.softmax(-1))

    p = torch.nn.Parameter(torch.zeros(100_352))
    p.grad = torch.full((100_352,), 0.01)
    opt = torch.optim.Adam([p], lr=1e-3)
    out["adam_ms"] = median_ms(lambda: opt.step(), reps=7)

    # NumPy's OpenBLAS uses its own threads; measure with no torch calls in flight.
    out["numpy"] = {}
    for m, k, n in SHAPES:
        a = np.random.randn(m, k).astype(np.float32)
        b = np.random.randn(k, n).astype(np.float32)
        out["numpy"][f"{m}x{k}x{n}"] = median_ms(lambda: a @ b)
    na = np.random.randn(1_048_576).astype(np.float32)
    nb = np.random.randn(1_048_576).astype(np.float32)
    out["numpy_add_ms"] = median_ms(lambda: na + nb)
    print(json.dumps(out))


def run_blood_bench():
    text = subprocess.run(
        ["blood", "bench", "--json", "torch/bench_tests.blood"],
        capture_output=True, text=True, check=True,
    ).stdout
    data = json.loads(text)
    return {b["name"].split("bench_")[-1]: b["stats"]["median_ns_per_iter"] / 1e6
            for b in data["benchmarks"]}


def blood_par_ms(m, k, n):
    chunk = BLOOD_CHUNKS[m]
    text = subprocess.run(
        ["blood", "run", "--release", "bench.main", "--", str(m), str(k), str(n), str(chunk)],
        capture_output=True, text=True, check=True,
    ).stdout
    for line in text.splitlines():
        if line.startswith("par "):
            return float(line.split()[1])
    raise RuntimeError(f"no par line in: {text}")


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        worker(int(sys.argv[2]))
        return

    one = json.loads(subprocess.run([sys.executable, sys.argv[0], "--worker", "1"],
                                    capture_output=True, text=True, check=True).stdout)
    default = json.loads(subprocess.run([sys.executable, sys.argv[0], "--worker", "0"],
                                        capture_output=True, text=True, check=True).stdout)
    blood = run_blood_bench()

    print("## Matmul (median ms; GFLOP/s in parentheses)\n")
    print("| Shape | Blood 1t | Blood par (28t) | PyTorch 1t | PyTorch default "
          f"({default['threads']}t) | NumPy |")
    print("|---|---:|---:|---:|---:|---:|")
    for m, k, n in SHAPES:
        key = f"{m}x{k}x{n}"
        flops = 2 * m * k * n
        b_ms = blood[BLOOD_BENCH_KEYS[(m, k, n)]]
        bp_ms = blood_par_ms(m, k, n)
        t1_ms = one["matmul"][key]
        td_ms = default["matmul"][key]
        np_ms = default["numpy"][key]
        row = [
            f"{b_ms:.3f} ({flops / b_ms / 1e6:.1f})",
            f"{bp_ms:.3f} ({flops / bp_ms / 1e6:.1f})",
            f"{t1_ms:.3f} ({flops / t1_ms / 1e6:.1f})",
            f"{td_ms:.3f} ({flops / td_ms / 1e6:.1f})",
            f"{np_ms:.3f} ({flops / np_ms / 1e6:.1f})",
        ]
        print(f"| {key} | " + " | ".join(row) + " |")

    print("\n## Elementwise add, 1M f32 (median ms)\n")
    print("| Blood | PyTorch 1t | PyTorch default | NumPy |")
    print("|---|---:|---:|---:|")
    print(f"| {blood['add_1m']:.3f} | {one['add_ms']:.3f} | {default['add_ms']:.3f} "
          f"| {default['numpy_add_ms']:.3f} |")

    print("\n## Cross-entropy and softmax, 64x65 logits (median ms)\n")
    print("| Kernel | Blood | PyTorch 1t | PyTorch default |")
    print("|---|---:|---:|---:|")
    print(f"| cross_entropy | {blood['cross_entropy_64x65']:.4f} | {one['ce_ms']:.4f} | {default['ce_ms']:.4f} |")
    print(f"| softmax | {blood['softmax_64x65']:.4f} | {one['softmax_ms']:.4f} | {default['softmax_ms']:.4f} |")

    print("\n## Adam step, 100,352 parameters (median ms)\n")
    print("| Blood (Tape + Adam) | PyTorch Adam 1t | PyTorch Adam default |")
    print("|---|---:|---:|")
    print(f"| {blood['adam_100k']:.3f} | {one['adam_ms']:.3f} | {default['adam_ms']:.3f} |")
    print(f"\nTorch default threads={default['threads']}; Python torch "
          f"measurements in fresh processes (see docstring).")


if __name__ == "__main__":
    main()
