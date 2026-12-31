"""`learn` against scikit-learn and NumPy.

The cases follow Bend-lab's `reference/test_metrics.py`, `test_preprocess.py`, `test_pipeline.py`,
`test_report.py`, `test_split.py`, `test_select.py`, `test_generative.py` and `test_ddim.py` (MIT, Copyright (c) 2026 Renan Vinicius).

`demos/learn_twin.blood` does the work on inputs written here. Numbers must agree to a relative 1e-12 (both
sides compute in `f64`); counts, folds and the report's text exactly.

Needs scikit-learn, for example from Bend-lab's environment:
  PYTHONDONTWRITEBYTECODE=1 ../../bend/bend-lab/reference/.venv/bin/python scripts/learn_compare.py [BIN]
"""
import re
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from sklearn import metrics as sk
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import MinMaxScaler, Normalizer, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/bendtorch/classical"
FAILURES = []
NUMBERS = [0]


def run(binary, *args):
    done = subprocess.run([binary, *map(str, args)], capture_output=True, text=True, cwd=ROOT)
    if done.returncode:
        sys.exit(f"learn_twin {' '.join(map(str, args))} failed: {done.stdout.strip()} {done.stderr.strip()}")
    out, lines = {}, done.stdout.split("\n")
    for i, line in enumerate(lines):
        if line == "text":
            out["text"] = "\n".join(lines[i + 1:])
            break
        if line:
            name, *bits = line.split(" ")
            out[name] = np.array([int(b) for b in bits], dtype=np.uint64).view(np.float64)
    return out


def close(name, got, want, tol=1e-12):
    got, want = np.asarray(got, dtype=np.float64).reshape(-1), np.asarray(want, dtype=np.float64).reshape(-1)
    NUMBERS[0] += want.size
    if got.shape != want.shape:
        FAILURES.append(f"{name}: {got.size} numbers, expected {want.size}")
        return
    bad = np.nonzero(~(np.abs(got - want) <= tol * np.maximum(1.0, np.abs(want))))[0]
    if bad.size:
        FAILURES.append(f"{name}: {bad.size} differ, first [{bad[0]}]: blood {got[bad[0]]!r}, scikit-learn {want[bad[0]]!r}")


def metrics_cases(binary, d):
    rng = np.random.default_rng(1)
    cases = 0
    for n, classes in ((1, 2), (7, 4), (30, 2), (200, 3), (1000, 10)):
        for seed in range(3):
            y, p = rng.standard_normal(n) * 10, rng.standard_normal(n) * 10
            if seed == 1:
                p = y.copy()
            if seed == 2:
                y = np.full(n, 3.0)
            # a class may be absent, and probabilities of exactly 0 and 1 occur
            t = rng.integers(0, max(1, classes - seed), n)
            q = rng.integers(0, classes, n)
            prob = rng.random((n, classes)) ** 4
            prob /= prob.sum(1, keepdims=True)
            prob[0] = np.eye(classes)[0]
            x = np.concatenate([y, p, t, q, prob.reshape(-1)]).astype("<f8")
            (d / "m.bin").write_bytes(x.tobytes())
            got = run(binary, "metrics", d / "m.bin", n, classes)
            tag = f"metrics {n}x{classes} #{seed}"
            labels = list(range(classes))
            close(f"{tag} mse", got["mse"], sk.mean_squared_error(y, p))
            close(f"{tag} mae", got["mae"], sk.mean_absolute_error(y, p))
            close(f"{tag} rmse", got["rmse"], np.sqrt(sk.mean_squared_error(y, p)))
            if n > 1:
                close(f"{tag} r2", got["r2"], sk.r2_score(y, p))
            close(f"{tag} accuracy", got["accuracy"], sk.accuracy_score(t, q))
            close(f"{tag} log_loss", got["log_loss"], sk.log_loss(t, prob, labels=labels))
            close(f"{tag} confusion", got["confusion"], sk.confusion_matrix(t, q, labels=labels))
            report = sk.classification_report(t, q, labels=labels, zero_division=0, output_dict=True)
            keys = ("precision", "recall", "f1-score", "support")
            for c in labels:
                close(f"{tag} class {c}", got[f"class{c}"], [report[str(c)][k] for k in keys])
            for ours, theirs in (("macro", "macro avg"), ("weighted", "weighted avg")):
                close(f"{tag} {ours}", got[ours], [report[theirs][k] for k in keys])
            if set(t) | set(q) <= set(labels) and set(labels) >= set(t) | set(q):
                text = sk.classification_report(t, q, labels=labels, zero_division=0)
                if not (t == q).any():
                    # with not one label right, scikit-learn counts in floats and prints `7.0` for 7
                    text = re.sub(r" *(\d+)\.0$", lambda m: m[1].rjust(len(m[0])), text, flags=re.M)
                if "accuracy" in text and got["text"] != text:
                    FAILURES.append(f"{tag}: the report's text differs:\n{got['text']}\n---\n{text}")
            cases += 1
    print(f"metrics: {cases} cases, regression, labels, log loss, confusion matrix and report")


def prep_cases(binary, d):
    rng = np.random.default_rng(2)
    offset = np.array([8388612.0] * 14 + [8388611.0, 8388613.0])[:, None]
    cancel = np.array([[33554432.0, 8388613.0], [3.0, 8388613.0], [-33554432.0, 8388613.0]])
    cases = [(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]]), np.array([[0.0, 0.0], [10.0, 10.0]])),
             (offset, offset[:2]), (offset - 8388612, offset[:2]), (cancel, cancel[:1]),
             (np.full((3, 1), 8388613.0), np.full((2, 1), 1.0))]
    for rows, cols in ((2, 1), (10, 4), (100, 11), (683, 9)):
        a = rng.standard_normal((rows, cols)) * rng.uniform(1e-3, 1e3, cols) + rng.uniform(-1e4, 1e4, cols)
        a[0] = 0.0
        if cols > 2:
            a[:, 1] = 5.5
        cases.append((a, rng.standard_normal((5, cols)) * 100))
    for i, (a, b) in enumerate(cases):
        (d / "p.bin").write_bytes(np.concatenate([a.reshape(-1), b.reshape(-1)]).astype("<f8").tobytes())
        got = run(binary, "prep", d / "p.bin", len(a), len(b), a.shape[1])
        tag = f"prep #{i}"
        s, m = StandardScaler().fit(a), MinMaxScaler().fit(a)
        close(f"{tag} mean", got["mean"], s.mean_)
        close(f"{tag} scale", got["scale"], s.scale_)
        close(f"{tag} standard", got["standard_train"], s.transform(a), 1e-9)
        close(f"{tag} standard held", got["standard_test"], s.transform(b), 1e-9)
        close(f"{tag} min_max", got["minmax_train"], m.transform(a), 1e-9)
        close(f"{tag} min_max held", got["minmax_test"], m.transform(b), 1e-9)
        close(f"{tag} l1", got["l1"], Normalizer(norm="l1").fit_transform(a))
        close(f"{tag} l2", got["l2"], Normalizer(norm="l2").fit_transform(a))
    print(f"prep: {len(cases)} matrices, the offset and cancellation cases among them")


def test_folds(splitter, y):
    out = np.empty(len(y))
    for f, (_, held) in enumerate(splitter.split(np.zeros(len(y)), y)):
        out[held] = f
    return out


def fold_cases(binary, d):
    sys.path.insert(0, str(ROOT / "scripts"))
    from classical_compare import xoshiro_folds
    rng = np.random.default_rng(3)
    cases = [np.repeat([0, 1, 2], 50), np.repeat([2, 0, 1], (7, 11, 5))]
    cases += [rng.integers(0, 3, n) for n in (12, 31, 100, 501)]
    count = 0
    for i, y in enumerate(cases):
        for k in (2, 3, 5):
            if np.bincount(y).max() < k:
                continue
            (d / "f.bin").write_bytes(y.astype("<f8").tobytes())
            got = run(binary, "folds", d / "f.bin", 3, k)
            close(f"kfold #{i} {k}", got["kfold"], test_folds(KFold(k), y), 0)
            close(f"stratified #{i} {k}", got["stratified"], test_folds(StratifiedKFold(k), y), 0)
            if k == 5:
                close(f"shuffled #{i}", got["shuffled"], xoshiro_folds(y), 0)
            count += 1
    print(f"folds: {count} label sets: KFold and StratifiedKFold row for row; the seeded shuffle as Bend-lab's")


def grid_cases(binary, d):
    from sklearn.datasets import make_classification
    values = [1e-12, 1e-9, 1e-3, 0.1, 1.0, 10.0]
    iris = [line.split(",") for line in (DATA / "iris.data").read_text().split("\n") if line]
    ix = np.array([[float(c) for c in r[:4]] for r in iris])
    iy = np.array([["Iris-setosa", "Iris-versicolor", "Iris-virginica"].index(r[4]) for r in iris])
    mx, my = make_classification(120, 6, n_informative=4, n_classes=3, random_state=4)
    for name, x, y, classes, k in (("iris", ix, iy, 3, 5), ("made", mx, my, 3, 4)):
        (d / "g.bin").write_bytes(np.concatenate([x.reshape(-1), y]).astype("<f8").tobytes())
        got = run(binary, "grid", d / "g.bin", len(x), x.shape[1], classes, k, *values)
        search = GridSearchCV(GaussianNB(), {"var_smoothing": values}, cv=StratifiedKFold(k)).fit(x, y)
        r = search.cv_results_
        for c in range(len(values)):
            close(f"grid {name} {c} scores", got[f"scores{c}"], [r[f"split{f}_test_score"][c] for f in range(k)])
            close(f"grid {name} {c} mean, std, rank", got[f"summary{c}"],
                  [r["mean_test_score"][c], r["std_test_score"][c], r["rank_test_score"][c]])
        close(f"grid {name} best", got["best"], [search.best_index_], 0)
    print(f"grid: 2 searches of {len(values)} values against GridSearchCV over GaussianNB")


def data_cases(binary, _d):
    got = run(binary, "data", DATA)
    files = {"iris": ("iris.data", 0, 1), "wine": ("wine_train.csv", 1, 2), "cancer": ("cancer_train.csv", 1, 1),
             "heart": ("heart.csv", 1, 1), "optdigits": ("optdigits.data", 0, 1)}
    words = {"True": 1, "False": 0, "Iris-setosa": 0, "Iris-versicolor": 1, "Iris-virginica": 2}
    for name, (file, header, after) in files.items():
        lines = [l for l in (DATA / file).read_text().split("\n")[header:] if l.strip()]
        rows = np.array([[words.get(c.strip(), c) for c in l.split(",")] for l in lines], dtype=np.float64)
        cols = rows.shape[1] - after
        close(f"data {name} shape", got[f"{name}.shape"], [len(rows), cols], 0)
        close(f"data {name} features", got[f"{name}.features"], rows[:, :cols], 0)
        close(f"data {name} labels", got[f"{name}.labels"], rows[:, cols], 0)
    print(f"data: {len(files)} pinned files read with the numbers NumPy reads")


def ddim_cases(binary, d):
    """The cosine schedule and the DDIM step, in `f32` with NumPy, `run` collecting repeated `step` lines."""
    F = np.float32
    rng = np.random.default_rng(6)
    for steps in (1, 8, 64, 1000):
        x, eps, z = (rng.standard_normal(5).astype(F) for _ in range(3))
        (d / "s.bin").write_bytes(np.concatenate([x, eps, z]).astype("<f8").tobytes())
        done = subprocess.run([binary, "ddim", d / "s.bin", str(steps), "5"], capture_output=True, text=True, check=True)
        got = [(l.split()[0], np.array([int(b) for b in l.split()[1:]], dtype=np.uint64).view(np.float64))
               for l in done.stdout.splitlines()]
        f = lambda t: np.square(np.cos(F(1.5707964) * ((F(t) / F(steps) + F(0.008)) / F(1.008))), dtype=F)
        alphas = [f(t) / f(0) for t in range(steps + 1)]
        close(f"ddim {steps} alphas", got[0][1], alphas[1:], 1e-6)
        close(f"ddim {steps} betas", got[1][1], [min(F(1) - alphas[t] / alphas[t - 1], F(0.99)) for t in range(1, steps + 1)], 1e-6)
        rows = iter(got[2:])
        for eta in (F(0), F(1)):
            for t in range(1, steps + 1):
                a, p = F(alphas[t]), F(1) if t == 1 else F(alphas[t - 1])
                sig = eta * (np.sqrt(max(F(0), F(1) - p) / (F(1) - a)) * np.sqrt(max(F(0), F(1) - a / p)))
                x0 = (x - np.sqrt(max(F(0), F(1) - a)) * eps) * (F(1) / np.sqrt(a))
                want = x0 * np.sqrt(max(F(0), p)) + np.sqrt(max(F(0), F(1) - (p + sig * sig))) * eps + sig * z
                # the top rungs divide by a tiny sqrt(abar), so the tolerance is relative there
                close(f"ddim {steps} eta {eta} t {t}", next(rows)[1], want, 2e-5)
    print("ddim: the cosine schedule and every step of 4 schedules, eta 0 and 1")


GROUPS = {"metrics": metrics_cases, "prep": prep_cases, "folds": fold_cases, "grid": grid_cases, "data": data_cases, "ddim": ddim_cases}


def main():
    warnings.filterwarnings("ignore")
    args = sys.argv[1:]
    binary = args.pop(0) if args and args[0] not in GROUPS else None
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        if not binary:
            binary = f"{tmp}/learn_twin"
            subprocess.run(["blood", "build", "--release", "demos.learn_twin.main", "-o", binary], cwd=ROOT, check=True,
                           stdout=subprocess.DEVNULL)
        binary = str(Path(binary).resolve())
        for name in args or GROUPS:
            GROUPS[name](binary, d)
    for f in FAILURES[:20]:
        print("  " + f)
    print(f"{NUMBERS[0]} numbers compared")
    print("learn twin: " + ("FAIL" if FAILURES else "PASS"))
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
