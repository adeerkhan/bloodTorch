#!/usr/bin/env python3
"""Compare bloodTorch's diffusion2d demo with Bend-lab's NumPy twin and record.

The NumPy twin mirrors Bend-lab's reference/test_diffusion.py (MIT): two moons
(128 points, unnormalised), 10 inputs (2 noised coords + 8 temb), 3 linear layers
with SiLU (10 -> 64 -> 64 -> 64? no: 10 -> 64 -> SiLU -> 64 -> SiLU -> 2), 64-step
linear schedule, 4000 AdamW steps (lr 0.01, wd 0), ancestral DDPM and DDIM
(every 4th rung, eta 0) sampling of 128 points.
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
F = np.float32
N, T, STEPS, H = 128, 64, 4000, 64
LR, B1, B2, EPS, WD = 0.01, 0.9, 0.999, 1e-8, 0.0


def mix32(z):
    z = np.uint32(z)
    a = np.uint32(z ^ (z >> np.uint32(16)))
    b = np.uint32(a * np.uint32(2246822519))
    c = np.uint32(b ^ (b >> np.uint32(13)))
    e = np.uint32(c * np.uint32(3266489917))
    return np.uint32(e ^ (e >> np.uint32(16)))


def hash_of(s, i):
    k = np.uint32(np.uint32(s) * np.uint32(2654435769))
    return np.uint32(k + np.uint32(np.uint32(i) + np.uint32(305419898)))


def uniform(s, i):
    h = mix32(hash_of(s, i))
    m = np.uint32((h & np.uint32(16777215)) + np.uint32(1))
    return F(F(m) / F(16777216.0))


def gauss_at(s, j):
    pair = j - (j % 2)
    ua = uniform(s, pair)
    ub = uniform(s, pair + 1)
    r = np.sqrt(F(0.0) - F(2.0 * np.log(ua)))
    ang = F(6.2831855 * ub)
    return F(r * np.cos(ang)) if j % 2 == 0 else F(r * np.sin(ang))


def noise_of(s):
    return np.array([gauss_at(s, j) for j in range(2 * N)], dtype=F)


def moons():
    out = []
    for k in range(64):
        th = F(F(F(3.1415927) * F(F(k) + F(0.5))) / F(64.0))
        out += [np.cos(th).astype(F), np.sin(th).astype(F)]
        out += [F(1.0 - np.cos(th)), F(0.5 - np.sin(th))]
    return np.array(out, dtype=F)


def lin_beta_at(t, steps=T):
    return F(F(0.0001) + F(F(0.2799) * F(F(t) / F(steps))))


def lin_alphas(steps=T):
    acc, out = F(1.0), []
    for t in range(1, steps + 1):
        acc = F(acc * F(1.0 - lin_beta_at(t, steps)))
        out.append(acc)
    return np.array(out, dtype=F)


ALPHAS = lin_alphas()


def temb_of(t):
    tau = F(F(t) / F(64.0))
    freqs = [F(0.001), F(0.01), F(0.1), F(1.0)]
    out = []
    for f in freqs:
        out += [np.sin(F(tau * f)).astype(F), np.cos(F(tau * f)).astype(F)]
    return np.array(out, dtype=F)


def value(i, j, seed):
    m = (i * 3 + j * 5 + seed) % 7
    return F(F(F(m) * F(0.1)) - F(0.2))


def init(seed, rows, cols):
    return np.array([[value(i, j, seed) for j in range(cols)] for i in range(rows)], dtype=F)


def silu(z):
    return F(z / F(1.0 + np.exp(np.float32(-z))))


def forward(params, inp):
    h = silu(F(inp @ params["w1"].T + params["b1"]))
    h = silu(F(h @ params["w2"].T + params["b2"]))
    return F(h @ params["w3"].T + params["b3"])


def input_of(s, t, a, b, x0):
    eps = noise_of(s)
    xt = F(F(a * x0) + F(b * eps))
    xt = xt.reshape(N, 2)
    te = np.tile(temb_of(t), (N, 1))
    return np.concatenate([xt, te], axis=1).astype(F)


def init_params():
    return {
        "w1": init(1, H, 10), "b1": np.zeros(H, dtype=F),
        "w2": init(2, H, H), "b2": np.zeros(H, dtype=F),
        "w3": init(3, 2, H), "b3": np.zeros(2, dtype=F),
    }


def train(x0):
    params = init_params()
    moment = {k: np.zeros_like(v) for k, v in params.items()}
    velocity = {k: np.zeros_like(v) for k, v in params.items()}
    curve = []
    for s in range(STEPS):
        t = s % T + 1
        abar = ALPHAS[t - 1]
        inp = input_of(s, t, np.sqrt(abar).astype(F), np.sqrt(F(1.0 - abar)).astype(F), x0)
        tgt = noise_of(s).reshape(N, 2)
        z1 = F(inp @ params["w1"].T + params["b1"])
        h1 = silu(z1)
        z2 = F(h1 @ params["w2"].T + params["b2"])
        h2 = silu(z2)
        out = F(h2 @ params["w3"].T + params["b3"])
        diff = F(out - tgt)
        loss = F(np.mean(F(diff * diff)))
        curve.append(float(loss))
        d_out = F(F(2.0 / F(2 * N)) * diff)
        grads = {"w3": F(d_out.T @ h2), "b3": d_out.sum(axis=0).astype(F)}
        s2 = F(1.0 / F(1.0 + np.exp(np.float32(-z2))))
        d_pre2 = F(d_out @ params["w3"])
        d_h2 = F(F(d_pre2 * s2) * F(1.0 + F(z2 * F(1.0 - s2))))
        grads["w2"] = F(d_h2.T @ h1)
        grads["b2"] = d_h2.sum(axis=0).astype(F)
        s1 = F(1.0 / F(1.0 + np.exp(np.float32(-z1))))
        d_pre1 = F(d_h2 @ params["w2"])
        d_h1 = F(F(d_pre1 * s1) * F(1.0 + F(z1 * F(1.0 - s1))))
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


def sample(params):
    x = noise_of(2000000).copy()
    for t in range(T, 0, -1):
        beta = lin_beta_at(t)
        abar = ALPHAS[t - 1]
        prev = ALPHAS[t - 2] if t > 1 else F(1.0)
        coef = F(beta / np.sqrt(F(1.0 - abar)).astype(F))
        scale = F(1.0 / np.sqrt(F(1.0 - beta)).astype(F))
        sig = np.sqrt(F(beta * F(F(F(1.0) - prev) / F(F(1.0) - abar)))).astype(F)
        inp = input_of(1000000 + t, t, F(1.0), F(0.0), x)
        eps = forward(params, inp).reshape(2 * N)
        z = noise_of(1000000 + t)
        x = F(F(scale * F(x - F(coef * eps))) + F(sig * z))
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
    x = noise_of(2000000).copy()
    for i, idx in enumerate(pos):
        abar = ALPHAS[idx]
        prev = ALPHAS[pos[i + 1]] if i + 1 < len(pos) else F(1.0)
        t = idx + 1
        z = noise_of(1000000 + salt + t) if draw else np.zeros(2 * N, dtype=F)
        inp = input_of(1000000 + t, t, F(1.0), F(0.0), x)
        eps = forward(params, inp).reshape(2 * N)
        x = ddim(step_of(abar, prev, eta), x, eps, z)
    return x


def stats(x):
    pts = x.reshape(N, 2)
    return (float(pts[:, 0].mean()), float(pts[:, 1].mean()),
            float(np.sqrt(pts[:, 0].var())), float(np.sqrt(pts[:, 1].var())))


def main():
    os.chdir(ROOT)
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    with tempfile.TemporaryDirectory() as tmp:
        binary = str(Path(tmp) / "diffusion2d")
        subprocess.run(["blood", "build", "--release", "demos.diffusion2d.main", "-o", binary],
                       check=True, capture_output=True, text=True, env=env)
        t0 = __import__("time").perf_counter()
        out = subprocess.run([binary], capture_output=True, text=True, check=True, env=env).stdout
        wall = __import__("time").perf_counter() - t0
    losses = [float(v) for v in re.findall(r"^loss: ([0-9.eE+-]+)$", out, re.M)]
    final = float(re.search(r"^final_loss: ([0-9.eE+-]+)$", out, re.M).group(1))
    def pair(k):
        m = re.search(rf"^{k}: ([0-9.eE+-]+) ([0-9.eE+-]+)$", out, re.M)
        return [float(m.group(1)), float(m.group(2))]
    samples = np.array([float(v) for v in re.search(r"^samples: (.+)$", out, re.M).group(1).split()], dtype=F)
    ddim_s = np.array([float(v) for v in re.search(r"^ddim_samples: (.+)$", out, re.M).group(1).split()], dtype=F)

    x0 = moons()
    params, curve = train(x0)
    xs = sample(params)
    xd = ddim_sample(params, 0.0, 4, draw=False)
    dm = stats(x0)
    sm = stats(xs)
    sd = stats(xd)

    rec = json.load(open("results/bend_lab_diffusion2d_run.json"))["metrics"]
    failures = []
    print(f"diffusion-2d, 4000 steps; blood wall {wall:.2f}s (train_ms from program: {re.search(r'^train_ms: (\d+)', out, re.M).group(1)})")
    ok = all(abs(a - b) < 1e-5 for a, b in zip(pair("data_mean") + pair("data_std"), dm))
    print(f"data stats: blood {pair('data_mean')} {pair('data_std')} numpy {[round(v, 6) for v in dm]} {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append("data stats")
    print(f"first_loss: blood {losses[0]:.7f} numpy {curve[0]:.7f} bend {float(rec['first_loss']['bend']):.7f} | delta {abs(losses[0] - curve[0]):.2e} (gate 1e-3)")
    if abs(losses[0] - curve[0]) > 1e-3:
        failures.append("first loss")
    idx = sorted(set([k - 1 for k in range(1, STEPS + 1) if k == 1 or (k + 1) % 40 == 0 or k + 1 == STEPS]))
    max_curve_delta = max(abs(losses[i] - curve[idx[i]]) for i in range(min(len(losses), len(idx))))
    print(f"printed losses: {len(losses)} lines; max |delta| vs numpy at printed steps {max_curve_delta:.3e}")
    print(f"final_loss: blood {final:.7f} numpy {curve[-1]:.7f} bend {float(rec['final_loss']['bend']):.7f} (reported)")
    print(f"sample_mean x/y: blood {pair('sample_mean')} numpy {[round(sm[0], 7), round(sm[1], 7)]} bend x {float(rec['sample_mean']['bend']):.7f} (reported)")
    print(f"sample_std  x/y: blood {pair('sample_std')} numpy {[round(sm[2], 7), round(sm[3], 7)]} bend x {float(rec['sample_std']['bend']):.7f} (reported)")
    print(f"ddim_mean x/y:   blood {pair('ddim_mean')} numpy {[round(v, 7) for v in sd[:2]]} (reported)")
    print(f"ddim_std x/y:    blood {pair('ddim_std')} numpy {[round(v, 7) for v in sd[2:]]} (reported)")
    if len(samples) != 256 or len(ddim_s) != 256:
        failures.append("sample lengths")
    if failures:
        print("FAILED: " + ", ".join(failures))
        sys.exit(1)
    print("diffusion-2d twin: PASS")


if __name__ == "__main__":
    main()
