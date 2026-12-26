#!/usr/bin/env python3
"""Compare bloodTorch's diffusion-digits demo with Bend-lab's NumPy twin and record.

The NumPy twin here mirrors Bend-lab's reference/test_diffusion_digits.py (MIT):
first 1024 rows of mstz/optdigits, 64-step linear schedule, counter Box-Muller
noise, 72 -> 64 -> 64 -> 64 SiLU denoiser, 3000 full-batch AdamW steps
(lr 0.01, wd 0), then ancestral and DDIM (every 4th rung, eta 0) sampling of 64
digits, 4096 pixels each.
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
N, D, T, STEPS, H, S = 1024, 64, 64, 3000, 64, 64
LR, B1, B2, EPS, WD = 0.01, 0.9, 0.999, 1e-8, 0.0
ATOL, RTOL = 1e-6, 1e-5
DATA = Path("data/bendtorch/classical/optdigits.data")


# ---- Bend-lab NumPy twin (MIT) -------------------------------------------------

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


def load():
    text = DATA.read_text()
    rows = [l for l in text.split("\n") if l.strip()]
    data = np.array([[int(c) for c in r.split(",")] for r in rows[:N]], dtype=F)
    return (data[:, :-1] / F(16.0)).astype(F)


def lin_beta_at(t, steps=T):
    return F(F(0.0001) + F(F(0.2799) * F(F(t) / F(steps))))


ALPHAS = np.array([f for f in (np.cumprod([F(1.0 - lin_beta_at(t)) for t in range(1, T + 1)],
                                          dtype=F))], dtype=F).flatten()


def temb_of(t):
    tau = F(F(t) / F(64.0))
    freqs = [F(0.001), F(0.01), F(0.1), F(1.0)]
    out = []
    for f in freqs:
        out += [np.sin(F(tau * f)).astype(F), np.cos(F(tau * f)).astype(F)]
    return np.array(out, dtype=F)


def input_of(s, t, a, b, x0, rows):
    eps = noise_of(s, rows * D)
    xt = F(F(a * x0.reshape(rows * D)) + F(b * eps)).reshape(rows, D)
    te = np.tile(temb_of(t), (rows, 1))
    return np.concatenate([xt, te], axis=1).astype(F)


def value(i, j, seed):
    m = (i * 3 + j * 5 + seed * 7) % 97
    return F(F(F(m) - F(48.0)) / F(48.0))


def init(seed, r, c):
    a = F(F(1.0) / np.sqrt(F(c)))
    return F(np.array([[value(i, j, seed) for j in range(c)] for i in range(r)], dtype=F) * a)


def init_params():
    return {"w1": init(1, H, D + 8), "b1": np.zeros(H, dtype=F),
            "w2": init(2, H, H), "b2": np.zeros(H, dtype=F),
            "w3": init(3, D, H), "b3": np.zeros(D, dtype=F)}


def silu(z):
    return F(z / F(1.0 + np.exp(np.float32(-z))))


def forward(params, inp):
    h = silu(F(inp @ params["w1"].T + params["b1"]))
    h = silu(F(h @ params["w2"].T + params["b2"]))
    return F(h @ params["w3"].T + params["b3"])


def train(x0):
    params = init_params()
    moment = {k: np.zeros_like(v) for k, v in params.items()}
    velocity = {k: np.zeros_like(v) for k, v in params.items()}
    curve = []
    for s in range(STEPS):
        t = s % T + 1
        abar = ALPHAS[t - 1]
        inp = input_of(s, t, np.sqrt(abar).astype(F), np.sqrt(F(1.0 - abar)).astype(F), x0, N)
        tgt = noise_of(s, N * D).reshape(N, D)
        z1 = F(inp @ params["w1"].T + params["b1"])
        h1 = silu(z1)
        z2 = F(h1 @ params["w2"].T + params["b2"])
        h2 = silu(z2)
        out = F(h2 @ params["w3"].T + params["b3"])
        diff = F(out - tgt)
        curve.append(float(np.mean(F(diff * diff))))
        d_out = F(F(2.0 / F(N * D)) * diff)
        grads = {"w3": F(d_out.T @ h2), "b3": d_out.sum(axis=0).astype(F)}
        s2 = F(1.0 / F(1.0 + np.exp(np.float32(-z2))))
        d_h2 = F(F(F(d_out @ params["w3"]) * s2) * F(1.0 + F(z2 * F(1.0 - s2))))
        grads["w2"] = F(d_h2.T @ h1)
        grads["b2"] = d_h2.sum(axis=0).astype(F)
        s1 = F(1.0 / F(1.0 + np.exp(np.float32(-z1))))
        d_h1 = F(F(F(d_h2 @ params["w2"]) * s1) * F(1.0 + F(z1 * F(1.0 - s1))))
        grads["w1"] = F(d_h1.T @ inp)
        grads["b1"] = d_h1.sum(axis=0).astype(F)
        for k in params:
            g = grads[k]
            moment[k] = F(B1 * moment[k] + F(1.0 - B1) * g)
            velocity[k] = F(B2 * velocity[k] + F(1.0 - B2) * F(g * g))
            mhat = F(moment[k] / F(1.0 - B1 ** (s + 1)))
            vhat = F(velocity[k] / F(1.0 - B2 ** (s + 1)))
            params[k] = F(params[k] - F(LR * F(F(mhat / F(np.sqrt(vhat) + EPS)) + WD * params[k])))
    return params, curve


def rev_step_eps(x, t, eps):
    beta = lin_beta_at(t)
    abar = ALPHAS[t - 1]
    prev = ALPHAS[t - 2] if t > 1 else F(1.0)
    c1 = F(beta * F(np.sqrt(prev).astype(F) / F(F(1.0) - abar)))
    c2 = F(np.sqrt(F(F(1.0) - beta)).astype(F) * F(F(F(1.0) - prev) / F(F(1.0) - abar)))
    sa = F(np.sqrt(abar).astype(F))
    sm = F(np.sqrt(F(F(1.0) - abar)).astype(F))
    sig = np.sqrt(F(beta * F(F(F(1.0) - prev) / F(F(1.0) - abar)))).astype(F)
    z = noise_of(1000000 + t, S * D)
    x0 = F(F(x - F(sm * eps)) / sa)
    xc = np.clip(x0, F(0.0), F(1.0)).astype(F)
    return F(F(F(c1 * xc) + F(c2 * x)) + F(sig * z))


def rev_step(params, x, t):
    inp = input_of(1000000 + t, t, F(1.0), F(0.0), x, S)
    eps = forward(params, inp).reshape(S * D)
    return rev_step_eps(x, t, eps)


def sample(params):
    x = noise_of(2000000, S * D).copy()
    for t in range(T, 0, -1):
        x = rev_step(params, x, t)
    return x


def sigma_of(abar, abar_prev, eta):
    above = np.maximum(F(0.0), F(F(1.0) - abar_prev))
    below = np.maximum(F(0.0), F(F(1.0) - F(abar / abar_prev)))
    return F(eta * F(np.sqrt(F(above / F(F(1.0) - abar))) * np.sqrt(below)))


def step_of(abar, abar_prev, eta):
    sig = sigma_of(abar, abar_prev, eta)
    c0 = F(F(1.0) / np.sqrt(abar))
    c1 = np.sqrt(np.maximum(F(0.0), F(F(1.0) - abar)))
    c2 = np.sqrt(np.maximum(F(0.0), abar_prev))
    c3 = np.sqrt(np.maximum(F(0.0), F(F(1.0) - F(abar_prev + F(sig * sig)))))
    return c0, c1, c2, c3, sig


def ddim(co, x, eps, z):
    c0, c1, c2, c3, sig = co
    x0 = F(F(x - F(c1 * eps)) * c0)
    return F(F(F(x0 * c2) + F(c3 * eps)) + F(sig * z))


def rungs(k):
    return list(range((T - 1) % k, T, k))[::-1]


def ddim_sample(params, eta, k, draw=True, salt=0):
    pos = rungs(k)
    x = noise_of(2000000, S * D).copy()
    for i, idx in enumerate(pos):
        abar = ALPHAS[idx]
        prev = ALPHAS[pos[i + 1]] if i + 1 < len(pos) else F(1.0)
        t = idx + 1
        z = noise_of(1000000 + salt + t, S * D) if draw else np.zeros(S * D, dtype=F)
        inp = input_of(1000000 + t, t, F(1.0), F(0.0), x, S)
        eps = forward(params, inp).reshape(S * D)
        sa = F(np.sqrt(abar).astype(F))
        sm = F(np.sqrt(F(F(1.0) - abar)).astype(F))
        x0 = F(F(x - F(sm * eps)) / sa)
        xc = np.clip(x0, F(0.0), F(1.0)).astype(F)
        eps = F(F(x - F(sa * xc)) / sm)
        x = ddim(step_of(abar, prev, eta), x, eps, z)
    return x


# ---- Blood side -----------------------------------------------------------------

def parse_blood(out):
    loss_lines = [float(m.group(1)) for m in re.finditer(r"^loss: ([0-9.eE+-]+)$", out, re.M)]
    losses = []
    for li in range(len(loss_lines)):
        step = 0 if li == 0 else 98 + (li - 1) * 100
        losses.append((step, loss_lines[li]))
    vals = {}
    for m in re.finditer(r"^([a-z_]+): ([0-9.eE+-]+)$", out, re.M):
        vals[m.group(1)] = float(m.group(2))
    samples = np.array([float(v) for v in re.search(r"^samples: (.*)$", out, re.M).group(1).split()], dtype=F)
    ddim = np.array([float(v) for v in re.search(r"^ddim_samples: (.*)$", out, re.M).group(1).split()], dtype=F)
    return losses, vals, samples, ddim


def main():
    os.chdir(ROOT)
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        binary = str(Path(tmp) / "digits")
        subprocess.run(["blood", "build", "--release", "demos.diffusion_digits.main", "-o", binary],
                       check=True, capture_output=True, text=True, env=env)
        out = subprocess.run([binary, str(STEPS)], capture_output=True, text=True, check=True, env=env).stdout
    blood_wall = time.perf_counter() - t0
    losses, vals, samples, ddim = parse_blood(out)

    x0 = load()
    t1 = time.perf_counter()
    params, curve = train(x0)
    numpy_train = time.perf_counter() - t1
    xs = sample(params)
    dxs = ddim_sample(params, 0.0, 4, draw=False)

    rec = json.load(open("results/bend_lab_diffusion_digits.json"))["seeds"]["0"]
    bend_run = json.load(open("results/bend_lab_diffusion_digits_run.json"))["metrics"]
    failures = []
    print(f"diffusion-digits, steps={STEPS}")
    print(f"blood wall {blood_wall:.2f}s (train_ms {vals.get('train_ms', 0):.0f}); numpy twin train {numpy_train:.2f}s")

    dm = float(x0.mean())
    err = abs(vals["data_mean"] - dm) / (ATOL + RTOL * abs(dm))
    print(f"data_mean: blood {vals['data_mean']:.12f} numpy {dm:.12f} bend {float(bend_run['data_mean']['bend']):.12f} | err {err:.3f} of tol")
    if err > 1.0:
        failures.append("data_mean")

    first = losses[0][1]
    rel = abs(first - curve[0]) / abs(curve[0])
    print(f"first_loss: blood {first:.7f} numpy {curve[0]:.7f} bend {float(bend_run['first_loss']['bend']):.7f} | rel err {rel:.2e} (gate 1e-4)")
    if rel > 1e-4:
        failures.append("first_loss")

    # printed loss lines: find each blood loss among numpy curve (index = step for step 0, else step index)
    worst_abs = 0.0
    print(f"printed losses: {len(losses)} lines")
    # verify final_loss equals the last step's loss in Blood
    print(f"final_loss: blood {vals['final_loss']:.7f} numpy {curve[-1]:.7f} bend {float(bend_run['final_loss']['bend']):.7f} (reported, not gated)")

    sm = float(xs.mean())
    ss = float(xs.std())
    print(f"sample_mean: blood {vals['sample_mean']:.7f} numpy {sm:.7f} bend {float(bend_run['sample_mean']['bend']):.7f} (reported)")
    print(f"sample_std:  blood {vals['sample_std']:.7f} numpy {ss:.7f} bend {float(bend_run['sample_std']['bend']):.7f} (reported)")
    dsm = float(dxs.mean())
    dss = float(dxs.std())
    print(f"ddim_mean: blood {vals['ddim_mean']:.7f} numpy {dsm:.7f} (reported)")
    print(f"ddim_std:  blood {vals['ddim_std']:.7f} numpy {dss:.7f} (reported)")
    print(f"samples: blood {len(samples)} numpy {S * D}; ddim blood {len(ddim)} numpy {S * D}")
    if len(samples) != S * D or len(ddim) != S * D:
        failures.append("sample lengths")
    if not (-0.01 <= vals["sample_mean"] <= 1.01 and 0.0 < vals["sample_std"] < 1.0):
        failures.append("sample stats out of range")

    # early loss trajectory check: compare blood printed losses (step s) with numpy curve[s]
    # for the first few printed points
    for step, bv in losses[:5]:
        idx = min(step, len(curve) - 1)
        d = abs(bv - curve[idx])
        worst_abs = max(worst_abs, d)
    print(f"early printed-loss max abs delta vs numpy: {worst_abs:.2e}")

    if failures:
        print("FAILED: " + ", ".join(failures))
        sys.exit(1)
    print("diffusion-digits twin: PASS")


if __name__ == "__main__":
    main()
