#!/usr/bin/env python3
"""Check bloodTorch's flow-2d twin against PyTorch and Bend-lab's record.

Runs `demos.flow2d` (3 -> 128 -> 128 -> 2 SiLU MLP, full batch 128, AdamW
lr 3e-3 wd 0.1, 6000 steps) and the same network in PyTorch with Bend-lab's
exact initial weights, data order, U32 Weyl levels and per-step Box-Muller
noise, then compares with each other and `results/bend_lab_flow2d_run.json`.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
F = np.float32


def mix32(z):
    z = np.uint32(z)
    a = np.uint32(z ^ (z >> np.uint32(16)))
    b = np.uint32(a * np.uint32(2246822519))
    c = np.uint32(b ^ (b >> np.uint32(13)))
    e = np.uint32(c * np.uint32(3266489917))
    return np.uint32(e ^ (e >> np.uint32(16)))


def uniforms(s, i):
    k = np.uint32(np.uint32(s) * np.uint32(2654435769))
    h = mix32(np.uint32(k + np.uint32(np.uint32(i) + np.uint32(305419898))))
    m = np.uint32((h & np.uint32(16777215)) + np.uint32(1))
    return (m.astype(F) / F(16777216.0)).astype(F)


def noise_of(s, m):
    j = np.arange(m)
    pair = j - j % 2
    u = uniforms(s, np.arange(m + 1))
    r = np.sqrt(F(0.0) - F(2.0 * np.log(u[pair]).astype(F))).astype(F)
    ang = (F(6.2831855) * u[pair + 1]).astype(F)
    z = np.where(j % 2 == 0, (r * np.cos(ang)).astype(F), (r * np.sin(ang)).astype(F))
    return z.astype(F)


def moons_norm():
    n = 64
    k = np.arange(n, dtype=np.float64) + 0.5
    th = np.pi * k / 64.0
    upper = np.stack([np.cos(th), np.sin(th)], 1)
    lower = np.stack([1.0 - np.cos(th), 0.5 - np.sin(th)], 1)
    x = np.stack([upper, lower], 1).reshape(2 * n, 2).astype(np.float32)
    x[:, 0] = (2.0 * x[:, 0] - 1.0) / 3.0
    x[:, 1] = (2.0 * x[:, 1] - 0.5) / 1.5
    return x


def weights_torch(h):
    import torch
    def mat(rows, cols, seed):
        r = torch.arange(rows).reshape(-1, 1).float()
        c = torch.arange(cols).reshape(1, -1).float()
        scale = (1.0 / torch.sqrt(torch.arange(cols, 0, -1).float())).reshape(1, -1)
        v = (((3 * r + 5 * c + seed) % 7) * 0.1 - 0.2) * scale
        return v.to(torch.float32)
    return [mat(h, 3, 1), torch.zeros(1, h), mat(h, h, 2), torch.zeros(1, h), mat(2, h, 3), torch.zeros(1, 2)]


def levels_torch(s, n):
    import torch
    a, c = 2654435761, 2246822519
    j = torch.arange(n, dtype=torch.int64)
    mixed = (s * a + j * c) & 0xFFFFFFFF
    return (mixed.double() / 2.0 ** 32).to(torch.float32)


def run_torch(steps, hidden=128):
    import torch
    import torch.nn.functional as Fn
    torch.set_num_threads(1)
    data = torch.tensor(moons_norm().reshape(-1, 2), dtype=torch.float32)
    n = data.shape[0]
    p = [t.clone().requires_grad_(True) for t in weights_torch(hidden)]
    opt = torch.optim.AdamW(p, lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    losses = []
    t0 = time.perf_counter()
    for s in range(steps):
        nzs = torch.tensor(noise_of(s, 2 * n).reshape(n, 2), dtype=torch.float32)
        t = levels_torch(s, n).reshape(-1, 1)
        xt = nzs * (1 - t) + data * t
        inp = torch.cat([xt, t], 1)
        h1 = Fn.silu(inp @ p[0].T + p[1])
        h2 = Fn.silu(h1 @ p[2].T + p[3])
        out = h2 @ p[4].T + p[5]
        loss = ((out - (data - nzs)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss.detach()))
    secs = time.perf_counter() - t0
    x = torch.tensor(noise_of(2000000, 2 * n).reshape(n, 2), dtype=torch.float32)
    with torch.no_grad():
        for i in range(32):
            t = torch.full((n, 1), i / 32, dtype=torch.float32)
            inp = torch.cat([x, t], 1)
            h1 = Fn.silu(inp @ p[0].T + p[1])
            h2 = Fn.silu(h1 @ p[2].T + p[3])
            x = x + (1.0 / 32) * (h2 @ p[4].T + p[5])
    pts = x.numpy()
    return {
        "losses": losses,
        "secs": secs,
        "sample_mean": [float(pts[:, 0].mean()), float(pts[:, 1].mean())],
        "sample_std": [float(pts[:, 0].std()), float(pts[:, 1].std())],
        "inside": int(((pts >= -1).all(1) & (pts <= 1).all(1)).sum()),
    }


def parse_blood(text):
    losses = [float(v) for v in re.findall(r"^loss: ([0-9.eE+-]+)$", text, re.M)]
    final = float(re.search(r"^final_loss: ([0-9.eE+-]+)$", text, re.M).group(1))
    def pair(key):
        m = re.search(rf"^{key}:\s*(.+)$", text, re.M)
        return [float(v) for v in m.group(1).split()]
    samples = np.array([float(v) for v in re.search(r"^samples: (.*)$", text, re.M).group(1).split()], dtype=np.float32).reshape(-1, 2)
    return {
        "losses": losses,
        "final": final,
        "sample_mean": pair("sample_mean"),
        "sample_std": pair("sample_std"),
        "inside": int(((samples >= -1).all(1) & (samples <= 1).all(1)).sum()),
    }


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    os.chdir(ROOT)
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    with tempfile.TemporaryDirectory() as tmp:
        binary = str(Path(tmp) / "flow2d")
        subprocess.run(["blood", "build", "--release", "demos.flow2d.main", "-o", binary], check=True,
                       capture_output=True, text=True, env=env)
        t0 = time.perf_counter()
        out = subprocess.run([binary, str(steps)], capture_output=True, text=True, check=True, env=env).stdout
        blood_secs = time.perf_counter() - t0
    b = parse_blood(out)
    t = run_torch(steps)

    rec = json.load(open("results/bend_lab_flow2d_run.json"))
    print(f"flow-2d, steps={steps}")
    print(f"blood wall {blood_secs:.2f}s; torch train {t['secs']:.2f}s")
    rows = [
        ("first loss", b["losses"][0], t["losses"][0], 1e-3),
        ("final loss", b["losses"][-1], t["losses"][-1], 0.02),
        ("last100 mean", float(np.mean(b["losses"][-100:])), float(np.mean(t["losses"][-100:])), 0.02),
        ("sample mean x", b["sample_mean"][0], t["sample_mean"][0], 0.05),
        ("sample mean y", b["sample_mean"][1], t["sample_mean"][1], 0.05),
        ("sample std x", b["sample_std"][0], t["sample_std"][0], 0.05),
        ("sample std y", b["sample_std"][1], t["sample_std"][1], 0.05),
    ]
    ok = True
    for name, bv, tv, tol in rows:
        dt = abs(bv - tv); good = dt <= tol; ok = ok and good
        print(f"{'ok  ' if good else 'FAIL'} {name:14s} blood {bv: .6f}  torch {tv: .6f}  delta {dt:.2e}  tol {tol:g}")
    print(f"inside box: blood {b['inside']} torch {t['inside']} bend-lab record {rec['inside_box']}")
    if steps == rec["steps"]:
        rec_rows = [
            ("first loss", b["losses"][0], rec["first_loss"], 1e-3),
            ("final loss", b["losses"][-1], rec["final_loss"], 0.02),
            ("last100 mean", float(np.mean(b["losses"][-100:])), rec["last100"], 0.02),
            ("sample mean x", b["sample_mean"][0], rec["sample_mean"][0], 0.05),
            ("sample mean y", b["sample_mean"][1], rec["sample_mean"][1], 0.05),
            ("sample std x", b["sample_std"][0], rec["sample_std"][0], 0.05),
            ("sample std y", b["sample_std"][1], rec["sample_std"][1], 0.05),
        ]
        for name, bv, rv, tol in rec_rows:
            dr = abs(bv - rv); good = dr <= tol; ok = ok and good
            print(f"{'ok  ' if good else 'FAIL'} vs bend-lab {name:14s} blood {bv: .6f}  bend-lab {rv: .6f}  delta {dr:.2e}  tol {tol:g}")

    if steps == 6000:
        # compare the full loss curve against the Bend-lab record
        curve = np.array(rec["curve"], dtype=np.float64)
        bc = np.array(b["losses"], dtype=np.float64)
        if len(bc) == len(curve):
            delta = np.abs(bc - curve)
            print(f"curve vs bend-lab: max |delta| {delta.max():.4f}, mean {delta.mean():.4f} (over {len(curve)} steps)")
    if not ok:
        sys.exit(1)
    print("flow-2d twin: PASS")


if __name__ == "__main__":
    main()
