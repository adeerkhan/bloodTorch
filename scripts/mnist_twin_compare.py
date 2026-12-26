#!/usr/bin/env python3
"""Check bloodTorch's MNIST twin against BendTorch's PyTorch twin.

Mirrors BendTorch's `reference/test_mnist.py`: 50 batches under sgd, momentum, adam
and adamw; batches of 37 under all four; one full epoch at 600 batches for sgd.
Tolerance: |blood - torch| <= 1e-6 + 1e-5*|torch| on the mean training loss, and
identical test hits.
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

RUNS = [("sgd", "0.1"), ("momentum", "0.05"), ("adam", "0.001"), ("adamw", "0.001")]
LINE = re.compile(r"epoch 1 train_loss=(\S+) test_correct=(\d+)/10000")


def run(cmd, env=None):
    return subprocess.run(cmd, capture_output=True, text=True, check=True, env=env).stdout


def parse(text):
    m = LINE.search(text)
    if not m:
        raise SystemExit(f"no epoch line in:\n{text}")
    return float(m.group(1)), int(m.group(2))


def main():
    root = Path(__file__).resolve().parent.parent
    os.chdir(root)
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        binary = str(Path(tmp) / "mnist_twin")
        run(["blood", "build", "--release", "demos.mnist_twin.main", "-o", binary], env)

        def blood(*args):
            return parse(run([binary, *args], env))

        def ref(*args):
            return parse(run([sys.executable, "reference/mnist_ref.py", *args], env))

        # 50 batches under each optimizer
        for opt, lr in RUNS:
            b = blood("--epochs", "1", "--batches", "50", "--opt", opt, "--lr", lr)
            r = ref("1", "50", opt, lr)
            err = abs(b[0] - r[0]) / (1e-6 + 1e-5 * abs(r[0]))
            ok = err <= 1.0 and b[1] == r[1]
            print(f"mnist {opt}: blood loss {b[0]:.8f} hits {b[1]} | torch loss {r[0]:.8f} hits {r[1]} "
                  f"| err {err:.3f} of tol | {'PASS' if ok else 'FAIL'}")
            if not ok:
                failures.append(f"{opt}: blood {b}, torch {r}")

        # batch size 37 under each optimizer
        for opt, lr in RUNS:
            b = blood("--epochs", "1", "--batches", "3", "--opt", opt, "--lr", lr, "--batch", "37")
            r = ref("1", "3", opt, lr, "37")
            err = abs(b[0] - r[0]) / (1e-6 + 1e-5 * abs(r[0]))
            ok = err <= 1.0 and b[1] == r[1]
            print(f"mnist batch 37 {opt}: blood loss {b[0]:.8f} hits {b[1]} | torch loss {r[0]:.8f} hits {r[1]} "
                  f"| err {err:.3f} of tol | {'PASS' if ok else 'FAIL'}")
            if not ok:
                failures.append(f"batch 37 {opt}: blood {b}, torch {r}")

        # batch size 8191 (8 batches) under sgd
        b = blood("--epochs", "1", "--batches", "8", "--opt", "sgd", "--lr", "0.01", "--batch", "8191")
        r = ref("1", "0", "sgd", "0.01", "8191")
        err = abs(b[0] - r[0]) / (1e-6 + 1e-5 * abs(r[0]))
        ok = err <= 1.0 and b[1] == r[1]
        print(f"mnist batch 8191 sgd: blood loss {b[0]:.8f} hits {b[1]} | torch loss {r[0]:.8f} hits {r[1]} "
              f"| err {err:.3f} of tol | {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"batch 8191: blood {b}, torch {r}")

        # invalid arguments must be rejected
        for args in (["--epochs", "1", "--batches", "1", "--batch", "0"],
                      ["--epochs", "1", "--batches", "1", "--batch", "60001"],
                      ["--epochs", "1", "--batches", "601", "--opt", "sgd", "--lr", "0.1"],
                      ["--epochs", "1", "--batches", "1", "--opt", "sgd", "--lr", "bad"]):
            rc = subprocess.run([binary, *args], capture_output=True, env=env).returncode
            ok = rc != 0
            print(f"mnist invalid args {args}: exit {rc} {'PASS' if ok else 'FAIL'}")
            if not ok:
                failures.append(f"invalid args accepted: {args}")

        # full one-epoch run (600 batches of 100), BendTorch's headline MNIST check
        b = blood("--epochs", "1", "--batches", "600", "--opt", "sgd", "--lr", "0.1")
        r = ref("1", "0", "sgd", "0.1")
        err = abs(b[0] - r[0]) / (1e-6 + 1e-5 * abs(r[0]))
        ok = err <= 1.0 and b[1] == r[1]
        print(f"mnist full epoch sgd: blood loss {b[0]:.8f} hits {b[1]} | torch loss {r[0]:.8f} hits {r[1]} "
              f"| err {err:.3f} of tol | {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"full epoch: blood {b}, torch {r}")

    if failures:
        print("\n".join(failures))
        sys.exit(1)
    print("mnist twin: PASS")


if __name__ == "__main__":
    main()
