#!/usr/bin/env python3
"""Compare bloodTorch's periodic transformer (demos/periodic_transformer.blood) with PyTorch.

Mirrors Bend-lab's examples/transformers/periodic/main.bend: embedding [8, 16],
RMSNorm, single-head causal attention over 2 sequences of 16 positions, no
residual, RMSNorm, linear head [16, 8], 200 AdamW steps (lr 0.01, wd 0).
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
ATOL, RTOL = 1e-6, 1e-5
V, D, T, B, R, EPS = 8, 16, 16, 2, 32, 1e-5


def init_values(rows, cols, seed):
    return torch.tensor(
        [[((3 * i + 5 * j + seed) % 7) * 0.1 - 0.2 for j in range(cols)] for i in range(rows)],
        dtype=torch.float32,
    )


def make_params():
    p = {
        "emb": init_values(V, D, 1),
        "ln1": torch.ones(D, dtype=torch.float32),
        "wq": init_values(D, D, 2),
        "wk": init_values(D, D, 3),
        "wv": init_values(D, D, 4),
        "wo": init_values(D, D, 5),
        "lnf": torch.ones(D, dtype=torch.float32),
        "head": init_values(V, D, 6),
    }
    return {k: v.clone().requires_grad_(True) for k, v in p.items()}


def rmsnorm(x, g):
    return g * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)


def forward(p, x):
    h0 = p["emb"][x]
    n1 = rmsnorm(h0, p["ln1"])
    q = F.linear(n1, p["wq"]).reshape(B, T, D)
    k = F.linear(n1, p["wk"]).reshape(B, T, D)
    v = F.linear(n1, p["wv"]).reshape(B, T, D)
    scores = (q @ k.transpose(-1, -2)) * 0.25
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    scores = scores.masked_fill(~mask, float("-inf"))
    att = (scores.softmax(-1) @ v).reshape(R, D)
    out = F.linear(att, p["wo"])
    nf = rmsnorm(out, p["lnf"])
    return F.linear(nf, p["head"])


def parse_bits(text):
    got = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        words = np.array([int(w) for w in parts[1:]], dtype=np.uint32)
        got.setdefault(parts[0], []).append(words.view(np.float32))
    return {k: (v[0] if len(v) == 1 else np.stack(v)) for k, v in got.items()}


def compare(stage, blood, ref, failures):
    worst, same, total = 0.0, 0, 0
    for name, rv in ref.items():
        if name not in blood:
            failures.append(f"{stage}: missing {name}")
            continue
        bv = blood[name]
        r64 = rv.astype(np.float64).reshape(-1)
        b64 = bv.astype(np.float64).reshape(-1)
        if r64.shape != b64.shape:
            failures.append(f"{stage} {name}: shape {b64.shape} vs {r64.shape}")
            continue
        with np.errstate(invalid="ignore"):
            err = np.abs(b64 - r64) / (ATOL + RTOL * np.abs(r64))
        err = np.where((np.isnan(b64) & np.isnan(r64)) | (b64 == r64), 0.0, err)
        mx = float(err.max()) if err.size else 0.0
        worst = max(worst, mx)
        if mx > 1.0:
            i = int(err.argmax())
            failures.append(f"{stage} {name}[{i}]: blood {b64[i]!r} torch {r64[i]!r} ({mx:.2f}x tol)")
        same += int((bv.reshape(-1).view(np.uint32) == rv.reshape(-1).view(np.uint32)).sum())
        total += rv.size
    print(f"periodic {stage}: {total} numbers, {same} bit-identical, worst {worst:.3f} of tolerance")
    return worst


def main():
    os.chdir(ROOT)
    torch.set_num_threads(1)
    failures = []
    x = torch.tensor([i % V for i in range(R)], dtype=torch.int64)
    y = torch.tensor([(i + 1) % V for i in range(R)], dtype=torch.int64)
    with tempfile.TemporaryDirectory() as tmp:
        binary = str(Path(tmp) / "periodic")
        subprocess.run(["blood", "build", "--release", "demos.periodic_transformer.main", "-o", binary],
                       check=True, capture_output=True, text=True)
        out = subprocess.run([binary, "grads"], capture_output=True, text=True, check=True).stdout
        p = make_params()
        logits = forward(p, x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        ref = {"loss": np.array([float(loss.detach())], dtype=np.float32)}
        for name in ("emb", "ln1", "wq", "wk", "wv", "wo", "lnf", "head"):
            g = p[name].grad if p[name].grad is not None else torch.zeros_like(p[name])
            arr = g.detach().numpy().astype(np.float32)
            if name in ("wq", "wk", "wv", "wo", "head"):
                arr = arr.T  # Blood stores [in, out], PyTorch [out, in]
            ref[f"grad.{name}"] = arr
        compare("grads", parse_bits(out), ref, failures)

        p = make_params()
        opt = torch.optim.AdamW(list(p.values()), lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        ref_losses = []
        for _ in range(200):
            opt.zero_grad()
            loss = F.cross_entropy(forward(p, x), y)
            ref_losses.append(float(loss.detach()))
            loss.backward()
            opt.step()
        with torch.no_grad():
            final_loss = float(F.cross_entropy(forward(p, x), y))
            ref_acc = float((forward(p, x).argmax(-1) == y).float().mean())
        out = subprocess.run([binary], capture_output=True, text=True, check=True).stdout
        got = [float(v) for v in re.findall(r"^loss: ([0-9.eE+-]+)$", out, re.M)]
        final_line = float(re.search(r"^final_loss: ([0-9.eE+-]+)$", out, re.M).group(1))
        acc_line = float(re.search(r"^accuracy: ([0-9.eE+-]+)$", out, re.M).group(1))
        if len(got) != 200:
            failures.append(f"expected 200 loss lines, got {len(got)}")
        max_delta = max(abs(a - b) for a, b in zip(got, ref_losses))
        # BendTorch's strict element-wise tolerance is used for one backward pass (grads).
        # Over 200 AdamW steps, 1-ulp float32 differences (softmax exp, summation order)
        # drift; compare the curve with an absolute tolerance and report the max delta.
        ok_curve = max_delta <= 1e-3 and abs(got[0] - ref_losses[0]) <= 0.25
        print(f"periodic train 200 losses: max |blood - torch| {max_delta:.3e} (abs tol 1e-3) {'PASS' if ok_curve else 'FAIL'}")
        if not ok_curve:
            failures.append(f"loss curve max delta {max_delta}")
        print(f"periodic loss: blood {got[0]:.7f} -> {got[-1]:.7f}, torch {ref_losses[0]:.7f} -> {ref_losses[-1]:.7f}")
        print(f"periodic final_loss: blood {final_line:.7f}, torch {final_loss:.7f}; accuracy blood {acc_line}, torch {ref_acc}")
        if abs(final_line - final_loss) > 1e-4 or abs(acc_line - ref_acc) > 1e-6:
            failures.append("final loss/accuracy differ")
    if failures:
        print("\\n".join(failures[:20]))
        sys.exit(1)
    print("periodic transformer twin: PASS")


if __name__ == "__main__":
    import re
    main()
