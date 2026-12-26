#!/usr/bin/env python3
"""Compare the three classical bloodTorch demos against NumPy and Bend-lab records.

  demos/cancer_knn.blood  vs NumPy 3-NN, Bend-lab results/latest-numpy/cancer-knn.json
  demos/wine_pca.blood    vs NumPy covariance + power iteration, Bend-lab wine-pca.json
  demos/iris_mlp.blood    vs NumPy MLP twin, sklearn (if installed) and Bend-lab iris-mlp.json
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = Path("data/bendtorch/classical")


def build_and_run(tmp, symbol):
    binary = str(Path(tmp) / symbol.replace(".", "_"))
    subprocess.run(["blood", "build", "--release", symbol, "-o", binary],
                   check=True, capture_output=True, text=True)
    return subprocess.run([binary], capture_output=True, text=True, check=True).stdout


def knn_numpy():
    lines = [l for l in (DATA / "cancer_train.csv").read_text().split("\n") if l.strip()]
    rows = np.array([[float(c) for c in l.split(",")] for l in lines[1:]], dtype=np.float64)
    x, y = rows[:, :-1], rows[:, -1].astype(int)
    x = (x - x.mean(0)) / x.std(0)
    split = len(x) * 4 // 5
    d = ((x[split:, None, :] - x[None, :split, :]) ** 2).sum(2)
    idx = np.argsort(d, axis=1, kind="stable")[:, :3]
    votes = y[idx]
    pred = np.where((votes == 0).sum(1) > 3 - (votes == 0).sum(1), 0, 1)
    return float((pred == y[split:]).mean())


def pca_numpy():
    lines = [l for l in (DATA / "wine_train.csv").read_text().split("\n") if l.strip()]
    x = np.array([[float(c) for c in l.split(",")[:-2]] for l in lines[1:]], dtype=np.float64)
    x = (x - x.mean(0)) / x.std(0)
    cov = x.T @ x / len(x)
    v = np.arange(1, 12, dtype=np.float64)
    v /= np.linalg.norm(v)
    for _ in range(100):
        v = cov @ v
        v /= max(np.linalg.norm(v), 1e-9)
    return float((v @ cov @ v) / np.trace(cov))


def iris_numpy():
    """Bend-lab's MLP arithmetic in NumPy (same init, standardisation, SGD lr 0.5, 400 steps)."""
    lines = [l for l in (DATA / "iris.data").read_text().split("\n") if l.strip()]
    x = np.array([[float(c) for c in l.split(",")[:4]] for l in lines], dtype=np.float32)
    names = [l.split(",")[4] for l in lines]
    y = np.array([0 if n == "Iris-setosa" else (1 if n == "Iris-versicolor" else 2) for n in names])
    mu = x.mean(0)
    sd = np.sqrt(x.var(0) + 1e-8)
    x = (x - mu) / sd
    cell = lambda i, j: np.float32(((3 * i + 5 * j) % 7) * 0.1 - 0.3)
    w1 = np.array([[cell(i, j) for j in range(8)] for i in range(4)], dtype=np.float32)
    b1 = np.zeros(8, dtype=np.float32)
    w2 = np.array([[cell(i, j) for j in range(3)] for i in range(8)], dtype=np.float32)
    b2 = np.zeros(3, dtype=np.float32)

    def forward():
        z1 = x @ w1 + b1
        h = np.maximum(z1, 0)
        return z1, h, h @ w2 + b2

    def loss(logits):
        m = logits.max(1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(logits - m).sum(1))
        return float(np.mean(lse - logits[np.arange(len(x)), y]))

    z1, h, logits = forward()
    before = loss(logits)
    for _ in range(400):
        z1, h, logits = forward()
        m = logits.max(1, keepdims=True)
        p = np.exp(logits - m)
        p /= p.sum(1, keepdims=True)
        onehot = np.eye(3, dtype=np.float32)[y]
        dl = (p - onehot) / len(x)
        dw2 = h.T @ dl
        db2 = dl.sum(0)
        dh = dl @ w2.T
        dz = dh * (z1 > 0)
        dw1 = x.T @ dz
        db1 = dz.sum(0)
        w1 -= 0.5 * dw1
        b1 -= 0.5 * db1
        w2 -= 0.5 * dw2
        b2 -= 0.5 * db2
    _, _, logits = forward()
    after = loss(logits)
    acc = float((logits.argmax(1) == y).mean())
    return before, after, acc


def kmeans_numpy():
    lines = [l for l in (DATA / "wine_train.csv").read_text().split("\n") if l.strip()]
    x = np.array([[float(c) for c in l.split(",")[:-2]] for l in lines[1:]], dtype=np.float32)
    x = (x - x.mean(0)) / x.std(0)
    centres = x[:3].copy()
    for _ in range(10):
        d = ((x[:, None, :] - centres[None, :, :]) ** 2).sum(2)
        labels = d.argmin(1)
        centres = np.stack([x[labels == c].mean(0) for c in range(3)])
    labels = ((x[:, None, :] - centres[None, :, :]) ** 2).sum(2).argmin(1)
    d = ((x - centres[labels]) ** 2).sum(1)
    inertia = float(d.sum())
    sizes = [int((labels == c).sum()) for c in range(3)]
    return inertia, sizes


def nb_numpy():
    lines = [l for l in (DATA / "cancer_train.csv").read_text().split("\n") if l.strip()]
    arr = np.array([[float(c) for c in l.split(",")] for l in lines[1:]], dtype=np.float64)
    x, y = arr[:, :-1], arr[:, -1].astype(int)
    split = len(x) * 4 // 5
    xtr, ytr, xte, yte = x[:split], y[:split], x[split:], y[split:]
    means = np.stack([xtr[ytr == c].mean(0) for c in range(2)])
    vars_ = np.stack([xtr[ytr == c].var(0) for c in range(2)])
    eps = vars_.max(axis=1, keepdims=True) * 1e-9
    vars_ = vars_ + eps
    priors = np.array([np.log(max((ytr == c).mean(), 1e-12)) for c in range(2)])

    def score(c, rows):
        v = np.maximum(vars_[c], 1e-9)
        return priors[c] - 0.5 * (np.log(6.2831855 * v) + (rows - means[c]) ** 2 / v).sum(1)

    pred = (score(1, xte) > score(0, xte)).astype(int)
    return float((pred == yte).mean())


def xoshiro_folds(y, seed=42):
    M = 0xFFFFFFFF

    def rotl(x, l):
        return ((x << l) | (x >> (32 - l))) & M

    def mix(z):
        z &= M
        yy = ((z ^ (z >> 16)) * 569420461) & M
        ww = ((yy ^ (yy >> 15)) * 1935289751) & M
        return (ww ^ (ww >> 15)) & M

    def seed_of(s):
        return [mix(s + 2654435769), mix(s + 1013904242), mix(s + 3668340011), mix(s + 2027808484)]

    def nxt(st):
        a, b, c, d = st
        c1 = (c ^ a) & M
        d1 = (d ^ b) & M
        out = (rotl((b * 5) & M, 7) * 9) & M
        st[:] = [(a ^ d1) & M, (b ^ c1) & M, (c1 ^ ((b << 9) & M)) & M, rotl(d1, 11)]
        return out

    def below(st, n):
        if n < 2:
            return 0
        th = (0 - n) % n
        while True:
            xv = nxt(st)
            if xv >= th:
                return xv % n

    folds = np.zeros(len(y), dtype=np.int64)
    for c in range(3):
        st = seed_of(seed + c)
        idx = [i for i, lab in enumerate(y) if lab == c]
        for i in range(len(idx) - 1, 0, -1):
            j = below(st, i + 1)
            idx[i], idx[j] = idx[j], idx[i]
        for pos, row in enumerate(idx):
            folds[row] = pos % 5
    return folds


def crossval_numpy():
    lines = [l for l in (DATA / "iris.data").read_text().split("\n") if l.strip()]
    x = np.array([[float(c) for c in l.split(",")[:4]] for l in lines], dtype=np.float64)
    y = np.array([0 if l.split(",")[4] == "Iris-setosa" else 1 if l.split(",")[4] == "Iris-versicolor" else 2 for l in lines])
    folds = xoshiro_folds(y)
    scores = []
    for f in range(5):
        test = np.where(folds == f)[0]
        train = np.where(folds != f)[0]
        mean, sd = x[train].mean(0), x[train].std(0)
        sd = np.where(sd == 0, 1.0, sd)
        xt = (x[train] - mean) / sd
        xs = (x[test] - mean) / sd
        w = np.zeros((4, 3))
        b = np.zeros(3)
        onehot = np.eye(3)[y[train]]
        for _ in range(60):
            logits = xt @ w + b
            logits = logits - logits.max(axis=1, keepdims=True)
            pr = np.exp(logits)
            pr = pr / pr.sum(axis=1, keepdims=True)
            grad = (pr - onehot) / len(train)
            w = w - 0.5 * (xt.T @ grad)
            b = b - 0.5 * grad.sum(axis=0)
        pred = np.argmax(xs @ w + b, axis=1)
        scores.append(float((pred == y[test]).mean()))
    return folds, scores


def main():
    os.chdir(ROOT)
    failures = []
    tmp = tempfile.mkdtemp()
    rec_knn = json.load(open("results/bend_lab_cancer_knn.json"))["metrics"]["accuracy"]["bend"]
    rec_pca = json.load(open("results/bend_lab_wine_pca.json"))["metrics"]["explained_variance_ratio"]["bend"]
    rec_iris = json.load(open("results/bend_lab_iris_mlp.json"))["metrics"]["accuracy"]["bend"]

    out = build_and_run(tmp, "demos.cancer_knn.main")
    b_knn = float(re.search(r"accuracy: ([0-9.eE+-]+)", out).group(1))
    n_knn = knn_numpy()
    ok = abs(b_knn - n_knn) <= 1e-6 and abs(b_knn - rec_knn) <= 1e-6
    print(f"cancer-knn: blood {b_knn:.12f} numpy {n_knn:.12f} bend-lab {rec_knn:.12f} "
          f"{'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append("cancer-knn")
    out = build_and_run(tmp, "demos.wine_pca.main")
    b_pca = float(re.search(r"explained variance ratio: ([0-9.eE+-]+)", out).group(1))
    n_pca = pca_numpy()
    ok = abs(b_pca - n_pca) <= 1e-3 and abs(b_pca - rec_pca) <= 1e-3
    print(f"wine-pca: blood {b_pca:.12f} numpy {n_pca:.12f} bend-lab {rec_pca:.12f} "
          f"{'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append("wine-pca")
    out = build_and_run(tmp, "demos.iris_mlp.main")
    b_iris = float(re.search(r"accuracy: ([0-9.eE+-]+)", out).group(1))
    b_before = float(re.search(r"loss before: ([0-9.eE+-]+)", out).group(1))
    b_after = float(re.search(r"loss after:  ([0-9.eE+-]+)", out).group(1))
    np_before, np_after, n_iris = iris_numpy()
    sk_acc = None
    try:
        from sklearn.datasets import load_iris
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        iris = load_iris()
        model = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(8,), max_iter=2000, random_state=0))
        model.fit(iris.data, iris.target)
        sk_acc = float(model.score(iris.data, iris.target))
    except Exception:
        pass
    ok = (abs(b_iris - n_iris) <= 1e-6
          and abs(b_iris - rec_iris) <= 0.06
          and (sk_acc is None or abs(b_iris - sk_acc) <= 0.06))
    sk_text = f" sklearn {sk_acc:.12f}" if sk_acc is not None else ""
    print(f"iris-mlp: blood {b_iris:.12f} numpy {n_iris:.12f}{sk_text} bend-lab {rec_iris:.12f} "
          f"| loss {b_before:.7f} ({np_before:.7f}) -> {b_after:.7f} ({np_after:.7f}) "
          f"{'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append("iris-mlp")
    # wine-kmeans
    rec_wk = json.load(open("results/bend_lab_wine_kmeans.json"))["metrics"]
    out = build_and_run(tmp, "demos.wine_kmeans.main")
    b_iner = float(re.search(r"inertia: ([0-9.eE+-]+)", out).group(1))
    b_sizes = [int(v) for v in re.search(r"cluster sizes: ([0-9 ]+)", out).group(1).split()]
    n_iner, n_sizes = kmeans_numpy()
    ok = abs(b_iner - n_iner) <= 1.0 and b_sizes == n_sizes and b_sizes == rec_wk["cluster_sizes"]["bend"] and abs(b_iner - rec_wk["inertia"]["bend"]) <= 1e-3
    print(f"wine-kmeans: blood inertia {b_iner:.6f} sizes {b_sizes} | numpy {n_iner:.6f} {n_sizes} | bend-lab {rec_wk['inertia']['bend']:.6f} {rec_wk['cluster_sizes']['bend']} {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append("wine-kmeans")

    # cancer-naive-bayes
    rec_nb = json.load(open("results/bend_lab_cancer_naive_bayes.json"))["metrics"]
    out = build_and_run(tmp, "demos.cancer_naive_bayes.main")
    b_acc = float(re.search(r"accuracy: ([0-9.eE+-]+)", out).group(1))
    n_acc = nb_numpy()
    rec_acc = rec_nb["accuracy"]["bend"]
    ok = abs(b_acc - n_acc) <= 1e-6 and abs(b_acc - rec_acc) <= 1e-6
    print(f"cancer-naive-bayes: blood {b_acc:.12f} numpy {n_acc:.12f} bend-lab {rec_acc:.12f} {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append("cancer-naive-bayes")

    # iris-crossval (seed 42)
    rec_cv = json.load(open("results/bend_lab_iris_crossval.json"))["metrics"]
    rec_cv_run = json.load(open("results/bend_lab_iris_crossval_run.json"))["seed_runs"][0]["metrics"]
    out = build_and_run(tmp, "demos.iris_crossval.main")
    b_mean = float(re.search(r"mean accuracy: ([0-9.eE+-]+)", out).group(1))
    b_folds = [int(v) for v in re.search(r"folds: (.*)", out).group(1).split()]
    n_folds, n_scores = crossval_numpy()
    n_mean = float(np.mean(n_scores))
    ok = b_folds == n_folds.tolist() and abs(b_mean - n_mean) <= 1e-5 and abs(b_mean - rec_cv_run["mean_accuracy"]["bend"]) <= 1e-5
    print(f"iris-crossval: blood mean {b_mean:.8f} | numpy mean {n_mean:.8f} | bend seed42 {rec_cv_run['mean_accuracy']['bend']:.8f} | numpy-record {rec_cv['mean_accuracy']['bend']:.8f} {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append("iris-crossval")

    if failures:
        print("FAILED: " + ", ".join(failures))
        sys.exit(1)
    print("classical twins: PASS")


if __name__ == "__main__":
    main()
