#!/usr/bin/env python3
"""Compare bloodTorch's ports of Bend-lab examples with independent NumPy / scikit-learn twins.

  attention  demos/attention.blood           every output within 1e-5, checksum within 1e-4
  logistic   demos/logistic_iris.blood       four losses within 1e-5 of a float32 twin
  heart      demos/heart_naive_bayes.blood   accuracy within 1e-6 of scikit-learn's GaussianNB

Run from the repo root: python3 scripts/lab_compare.py [group ...]. Needs NumPy and scikit-learn.
The expected numbers in Bend-lab's README (commit 334d612) are checked too.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.naive_bayes import GaussianNB

DATA = Path("data/bendtorch/classical")


def blood(name):
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        binary = str(Path(tmp).resolve() / name)
        subprocess.run(["blood", "build", "--release", f"demos.{name}.main", "-o", binary], check=True, capture_output=True, text=True)
        return subprocess.run([binary], capture_output=True, text=True, check=True).stdout


def numbers(out, label):
    return [float(v) for line in re.findall(rf"^{label}[^:\n]*:(.*)$", out, re.M) for v in line.split()]


def near(what, got, want, tol):
    got, want = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    if got.shape != want.shape:
        print(f"FAIL {what}: {got.shape} numbers, expected {want.shape}")
        return False
    worst = float(np.abs(got - want).max())
    print(f"{'ok  ' if worst <= tol else 'FAIL'} {what}: {got.size} numbers, worst difference {worst:.2e} (limit {tol:g})")
    return worst <= tol


def attention():
    cell = lambda rows, fn: np.array([[np.float32(fn(i, j) * 0.1 - 0.2) for j in range(8)] for i in range(rows)], dtype=np.float32)
    x = cell(4, lambda i, j: (3 * i + 5 * j) % 7)
    q = x @ cell(8, lambda i, j: (2 * i + 3 * j) % 5)
    k = x @ cell(8, lambda i, j: (7 * i + 11 * j + 1) % 6)
    v = x @ cell(8, lambda i, j: (5 * i + 2 * j + 3) % 6)
    s = (q @ k.T) / np.float32(np.sqrt(8.0))
    e = np.exp(s - s.max(1, keepdims=True))
    want = (e / e.sum(1, keepdims=True)) @ v
    out = blood("attention")
    checksum = numbers(out, "checksum")
    return all([near("attention output", numbers(out, "row"), want.ravel(), 1e-5),
                near("attention checksum", checksum, [float(want.sum())], 1e-4),
                near("checksum against Bend-lab's 1.76295", checksum, [1.76295], 1e-4)])


def logistic():
    lines = [l.split(",") for l in (DATA / "iris.data").read_text().split("\n") if l.strip()]
    x = np.array([l[:4] for l in lines], dtype=np.float32)
    y = np.array([["Iris-setosa", "Iris-versicolor", "Iris-virginica"].index(l[4]) for l in lines])
    hot = np.eye(3, dtype=np.float32)[y]

    def losses(x, lr):
        w, b = np.zeros((4, 3), np.float32), np.zeros(3, np.float32)
        out = []
        for _ in range(4):
            z = x @ w + b
            e = np.exp(z - z.max(1, keepdims=True))
            p = e / e.sum(1, keepdims=True)
            out.append(float(-np.log(p[np.arange(len(y)), y]).mean()))
            d = (p - hot) / np.float32(len(y))
            w -= np.float32(lr) * (x.T @ d)
            b -= np.float32(lr) * d.sum(0)
        return out

    raw = losses(x, 0.01)
    scaled = losses((x - x.mean(0)) / np.sqrt(x.var(0) + np.float32(1e-8)), 0.5)
    print("     NumPy losses, raw:", " ".join(f"{v:.6f}" for v in raw), " scaled:", " ".join(f"{v:.6f}" for v in scaled))
    out = blood("logistic_iris")
    got_raw = numbers(out, "raw loss")
    return all([near("logistic losses, raw", got_raw, raw, 1e-5),
                near("logistic losses, scaled", numbers(out, "scaled loss"), scaled, 1e-5),
                near("last raw loss against Bend-lab's 1.0672", got_raw[-1:], [1.0672], 1e-4)])


def heart():
    rows = [l.split(",") for l in (DATA / "heart.csv").read_text().split("\n")[1:] if l.strip()]
    data = np.array([[{"True": 1.0, "False": 0.0}.get(c, c) for c in r] for r in rows], dtype=np.float64)
    x, y = data[:, :-1], data[:, -1]
    split = len(x) * 4 // 5
    want = float(GaussianNB().fit(x[:split], y[:split]).score(x[split:], y[split:]))
    got = numbers(blood("heart_naive_bayes"), "accuracy")
    return all([near("heart accuracy against scikit-learn", got, [want], 1e-6),
                near("heart accuracy against Bend-lab's 0.950000", got, [0.95], 1e-6)])


if __name__ == "__main__":
    groups = {"attention": attention, "logistic": logistic, "heart": heart}
    passed = [groups[g]() for g in (sys.argv[1:] or groups)]
    print("PASS" if all(passed) else "FAIL")
    sys.exit(0 if all(passed) else 1)
