#!/usr/bin/env python3
"""Compare bloodTorch's looped transformer (demos/looped_transformer.blood) with a PyTorch twin.

The twin builds the exact same parameters in the same flat order and layout as
the Blood demo (BendTorch's Layer.dump order, initialized with BendTorch's
rand_f32 and seed 12345) and runs:
  1. one forward+backward on batch 0: the loss and all 40 parameter gradients
  2. 20 AdamW steps: the loss of every step
against the Blood binary, using BendTorch's tolerance |x - torch| <= 1e-6 + 1e-5*|torch|.

With --full it also runs 2000 steps in Blood for passes=1 and passes=4, evaluates on
Bend-lab's eval-all.bin (12 hops x 16 steps x 8 puzzles) and prints the same
metrics as Bend-lab's results/looped-transformer/REPORT.md. Blood and PyTorch train at
the same time, one thread each on its own core, so other programs slow both alike.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent.parent
ATOL, RTOL = 1e-6, 1e-5
D, H, HD, FF, V, SL, B, R, EPS, BASE, SEED = 32, 4, 8, 64, 39, 66, 8, 528, 1e-5, 10000.0, 12345
TOTAL = 43_776
LR, BETA1, BETA2, ADAM_EPS, WD = 3e-4, 0.9, 0.95, 1e-8, 0.1


def bend_mix32(x: int) -> int:
    x &= 0xFFFFFFFF
    a = x ^ (x >> 16)
    b = (a * 2146121005) & 0xFFFFFFFF
    c = b ^ (b >> 15)
    d = (c * 2221713035) & 0xFFFFFFFF
    return (d ^ (d >> 16)) & 0xFFFFFFFF


def rand_f32(i: int, seed: int) -> float:
    inner = bend_mix32(i)
    h = bend_mix32(seed ^ inner)
    return np.float32(np.float32(h) / np.float32(4294967296.0)) - np.float32(0.5)


def spec():
    """(name, shape in Bend/Torch [out, in] or norm shape, flat shape) in flat order."""
    out = [("emb", (V, D), "emb")]
    for prefix in ("prelude", "mid0", "mid1"):
        out += block_spec(prefix)
    out.append(("loop_norm", (D,), "norm"))
    out += block_spec("coda")
    out.append(("lnf", (D,), "norm"))
    out.append(("head", (V, D), "weight"))
    return out


def block_spec(prefix):
    return [
        (f"{prefix}.ln1", (D,), "norm"),
        (f"{prefix}.wq", (D, D), "weight"),
        (f"{prefix}.wk", (D, D), "weight"),
        (f"{prefix}.wv", (D, D), "weight"),
        (f"{prefix}.wo", (D, D), "weight"),
        (f"{prefix}.ln2", (D,), "norm"),
        (f"{prefix}.wg", (FF, D), "weight"),
        (f"{prefix}.wu", (FF, D), "weight"),
        (f"{prefix}.wd", (D, FF), "weight"),
    ]


def make_params():
    flat = np.array([rand_f32(i, SEED) for i in range(TOTAL)], dtype=np.float32)
    params = {}
    off = 0
    for name, shape, kind in spec():
        n = int(np.prod(shape))
        params[name] = torch.tensor(flat[off:off + n].reshape(shape).copy(), requires_grad=True)
        off += n
    assert off == TOTAL
    return params


def rmsnorm(x, g):
    return g * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS))


def rope(x, heads):
    inv = 1.0 / (BASE ** (torch.arange(0, HD, 2, dtype=torch.int64).float() / HD))
    pos = (torch.arange(x.shape[0]) % SL).float()
    freqs = (inv[:, None] @ pos[None, :]).T
    emb = torch.cat((freqs, freqs), dim=-1)
    xh = x.reshape(x.shape[0], heads, HD)
    return (xh * emb.cos()[:, None, :] + rotate_half(xh) * emb.sin()[:, None, :]).reshape(x.shape)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def attention(q, k, v):
    # q, k, v: [B*SL, D]
    qh = q.reshape(B, SL, H, HD).transpose(1, 2)
    kh = k.reshape(B, SL, H, HD).transpose(1, 2)
    vh = v.reshape(B, SL, H, HD).transpose(1, 2)
    s = (qh @ kh.transpose(-1, -2)) * (1.0 / (HD ** 0.5))
    mask = torch.tril(torch.ones(SL, SL, dtype=torch.bool))
    s = s.masked_fill(~mask, float("-inf"))
    o = s.softmax(-1) @ vh
    return o.transpose(1, 2).reshape(B * SL, D)


def block(h, p, prefix):
    n1 = rmsnorm(h, p[f"{prefix}.ln1"])
    q = rope(F.linear(n1, p[f"{prefix}.wq"]), H)
    k = rope(F.linear(n1, p[f"{prefix}.wk"]), H)
    v = F.linear(n1, p[f"{prefix}.wv"])
    att = attention(q, k, v)
    proj = F.linear(att, p[f"{prefix}.wo"])
    h1 = h + proj
    n2 = rmsnorm(h1, p[f"{prefix}.ln2"])
    gate = F.silu(F.linear(n2, p[f"{prefix}.wg"]))
    up = F.linear(n2, p[f"{prefix}.wu"])
    down = F.linear(gate * up, p[f"{prefix}.wd"])
    return h1 + down


def forward(p, passes, x, y=None, need_loss=True):
    h = p["emb"][x]
    start = block(h, p, "prelude")
    cur = start if passes == 0 else block(block(start, p, "mid0"), p, "mid1")
    for _ in range(1, passes):
        msg = rmsnorm(cur, p["loop_norm"])
        cur = block(block(start + msg, p, "mid0"), p, "mid1")
    cur = block(cur, p, "coda")
    nf = rmsnorm(cur, p["lnf"])
    logits = F.linear(nf, p["head"])
    if not need_loss:
        return logits
    rows = [b * SL + (SL - 1) for b in range(B)]
    return F.cross_entropy(logits[rows], y[rows])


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
    worst = 0.0
    same = total = 0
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
    print(f"looped {stage}: {total} numbers, {same} bit-identical, worst {worst:.3f} of tolerance")
    return worst


def parse_train_losses(text):
    losses = []
    for line in text.splitlines():
        if line.startswith(("loss ", "final_loss ")):
            losses.append(float(line.split()[1]))
    # first printed loss is the initial 0.0
    return losses[1:]


def pin(which):
    """Keep this thread on one core. Neighbouring CPU numbers often share a core, so skip one."""
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpus[min(2 * which + 2, len(cpus) - 1)]})


def run_full(binary, passes, steps, tmp):
    params_path = str(Path(tmp) / f"params_p{passes}.bin")
    env = dict(os.environ, LOOP_SAVE=params_path, LOOP_LOAD="")
    t0 = time.perf_counter()
    out = subprocess.run([binary, "train", str(steps), str(passes)], capture_output=True,
                          text=True, check=True, env=env, preexec_fn=lambda: pin(0)).stdout
    train_secs = time.perf_counter() - t0
    losses = parse_train_losses(out)
    env_eval = dict(os.environ, LOOP_LOAD=params_path, LOOP_SAVE="")
    t1 = time.perf_counter()
    ev = subprocess.run([binary, "eval", str(passes), "data/bendtorch/looped/eval-all.bin"],
                         capture_output=True, text=True, check=True, env=env_eval).stdout
    eval_secs = time.perf_counter() - t1
    accs = [float(l.split()[1]) for l in ev.splitlines() if l.startswith("accuracy ")]
    assert len(accs) == 12 * 16, len(accs)
    hop_means = [sum(accs[i * 16:(i + 1) * 16]) / 16 for i in range(12)]
    return {
        "final_loss": losses[-1],
        "seen": sum(hop_means[:8]) / 8,
        "unseen": sum(hop_means[8:]) / 4,
        "hop1": hop_means[0],
        "train_secs": train_secs,
        "eval_secs": eval_secs,
    }


def torch_full(passes, steps):
    p = make_params()
    opt = torch.optim.AdamW(list(p.values()), lr=LR, betas=(BETA1, BETA2), eps=ADAM_EPS, weight_decay=WD)
    train = np.fromfile("data/bendtorch/looped/train.bin", dtype=np.uint8)
    t0 = time.perf_counter()
    loss = None
    for step in range(steps):
        raw = train[step * 1056:(step + 1) * 1056]
        x = torch.tensor(raw[:528].astype(np.int64))
        y = torch.tensor(raw[528:].astype(np.int64))
        opt.zero_grad()
        loss = forward(p, passes, x, y)
        loss.backward()
        opt.step()
    train_secs = time.perf_counter() - t0
    ev = np.fromfile("data/bendtorch/looped/eval-all.bin", dtype=np.uint8)
    accs = []
    with torch.no_grad():
        for step in range(len(ev) // 1056):
            raw = ev[step * 1056:(step + 1) * 1056]
            x = torch.tensor(raw[:528].astype(np.int64))
            y = torch.tensor(raw[528:].astype(np.int64))
            logits = forward(p, passes, x, need_loss=False)
            rows = torch.tensor([b * SL + (SL - 1) for b in range(B)])
            accs.append(float((logits[rows].argmax(-1) == y[rows]).float().mean()))
    hop_means = [sum(accs[i * 16:(i + 1) * 16]) / 16 for i in range(12)]
    return {
        "final_loss": float(loss.detach()),
        "seen": sum(hop_means[:8]) / 8,
        "unseen": sum(hop_means[8:]) / 4,
        "hop1": hop_means[0],
        "train_secs": train_secs,
        "eval_secs": 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also run 2000 steps plain and looped + eval")
    ap.add_argument("--steps", type=int, default=2000)
    args = ap.parse_args()
    os.chdir(ROOT)
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        binary = str(Path(tmp) / "looped")
        subprocess.run(["blood", "build", "--release", "demos.looped_transformer.main", "-o", binary],
                       check=True, capture_output=True, text=True)

        # 1. grads on batch 0 (passes=1)
        p = make_params()
        raw = np.fromfile("data/bendtorch/looped/train.bin", dtype=np.uint8, count=1056)
        x = torch.tensor(raw[:528].astype(np.int64))
        y = torch.tensor(raw[528:].astype(np.int64))
        loss = forward(p, 1, x, y)
        loss.backward()
        ref = {"loss": np.array([float(loss.detach())], dtype=np.float32)}
        for name, shape, kind in spec():
            g = p[name].grad if p[name].grad is not None else torch.zeros(shape)
            arr = g.detach().numpy().astype(np.float32)
            if kind == "weight":
                # Blood stores linear weights as [in, out]; PyTorch stores [out, in].
                arr = arr.T
            ref[f"grad.{name}"] = arr
        out = subprocess.run([binary, "grads", "1"], capture_output=True, text=True, check=True).stdout
        compare("grads (passes=1)", parse_bits(out), ref, failures)

        # 2. 20 AdamW steps, passes=1
        p = make_params()
        opt = torch.optim.AdamW(list(p.values()), lr=LR, betas=(BETA1, BETA2), eps=ADAM_EPS, weight_decay=WD)
        ref_losses = []
        for step in range(20):
            raw = np.fromfile("data/bendtorch/looped/train.bin", dtype=np.uint8, count=1056, offset=step * 1056)
            x = torch.tensor(raw[:528].astype(np.int64))
            y = torch.tensor(raw[528:].astype(np.int64))
            opt.zero_grad()
            loss = forward(p, 1, x, y)
            ref_losses.append(float(loss.detach()))
            loss.backward()
            opt.step()
        out = subprocess.run([binary, "train", "20", "1"], capture_output=True, text=True, check=True).stdout
        got_losses = parse_train_losses(out)
        ref_arr = np.array(ref_losses, dtype=np.float32)
        got_arr = np.array(got_losses, dtype=np.float32)
        compare("train 20 losses (passes=1)", {"loss": got_arr}, {"loss": ref_arr}, failures)
        print(f"looped loss: blood {got_losses[0]:.7f} -> {got_losses[-1]:.7f}, torch {ref_losses[0]:.7f} -> {ref_losses[-1]:.7f}")

        if args.full:
            print(f"full run: {args.steps} steps, eval-all.bin (128 puzzles/hop)")
            print("| engine | arm | passes | train s | eval s | final loss | seen 1-8 | unseen 9-12 | hop 1 |")
            print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
            for label, passes in (("plain", 1), ("looped", 4)):
                with ThreadPoolExecutor(2) as pool:
                    blood = pool.submit(run_full, binary, passes, args.steps, tmp)
                    twin = pool.submit(lambda: (pin(1), torch_full(passes, args.steps))[1])
                    r, tr = blood.result(), twin.result()
                print(f"| Blood | {label} | {passes} | {r['train_secs']:.2f} | {r['eval_secs']:.2f} | "
                      f"{r['final_loss']:.7f} | {r['seen'] * 100:.2f}% | {r['unseen'] * 100:.2f}% | "
                      f"{r['hop1'] * 100:.2f}% |")
                print(f"| PyTorch 1t | {label} | {passes} | {tr['train_secs']:.2f} | 0.00 | "
                      f"{tr['final_loss']:.7f} | {tr['seen'] * 100:.2f}% | {tr['unseen'] * 100:.2f}% | "
                      f"{tr['hop1'] * 100:.2f}% |")

    if failures:
        print("\n".join(failures[:20]))
        sys.exit(1)
    print("looped transformer twin: PASS")


if __name__ == "__main__":
    main()
