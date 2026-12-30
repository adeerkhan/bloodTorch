#!/usr/bin/env python3
"""Compare bloodTorch's generic char transformer (demos/char_lm.blood) with a PyTorch twin.

Both load the same init.bin and batches.bin (scripts/make_char_lm_data.py) and run:
  1. one forward+backward on batch 0: loss and all 41 parameter gradients
  2. 20 AdamW steps: the loss before each update
Tolerance (the BendTorch policy): |blood - torch| <= 1e-6 + 1e-5*|torch|.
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
sys.path.insert(0, str(ROOT / "scripts"))
from make_char_lm_data import B, D, FF, H, LAYERS, T, V, shapes

ATOL, RTOL = 1e-6, 1e-5
LR, WD = 1e-3, 0.01
EPS = 1e-5


def load_init(path):
    raw = np.fromfile(path, dtype="<f4")
    out = {}
    off = 0
    for name, shape in shapes():
        n = int(np.prod(shape))
        out[name] = raw[off:off + n].reshape(shape).copy()
        off += n
    assert off == raw.size
    return out


def load_batch(path, step):
    raw = np.fromfile(path, dtype=np.uint8, count=B * (T + 1), offset=step * B * (T + 1))
    raw = raw.reshape(B, T + 1)
    return raw[:, :T].reshape(-1), raw[:, 1:].reshape(-1)


def forward(p, x, y):
    h = p["emb"][x]  # [R, D]
    for l in range(LAYERS):
        lp = {k[len(f"b{l}."):]: v for k, v in p.items() if k.startswith(f"b{l}.")}
        n1 = F.layer_norm(h, (D,), lp["ln1_g"], lp["ln1_b"], EPS)
        q = n1 @ lp["wq"] + lp["bq"]
        k = n1 @ lp["wk"] + lp["bk"]
        v = n1 @ lp["wv"] + lp["bv"]
        head = lambda t: t.reshape(B, T, H, D // H).transpose(1, 2)  # [B, H, T, hd]
        att = (head(q) @ head(k).transpose(-1, -2)) / ((D // H) ** 0.5)
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
        att = att.masked_fill(~mask, float("-inf")).softmax(-1) @ head(v)
        att = att.transpose(1, 2).reshape(B * T, D)
        h = h + (att @ lp["wo"] + lp["bo"])
        n2 = F.layer_norm(h, (D,), lp["ln2_g"], lp["ln2_b"], EPS)
        g = n2 @ lp["wg"] + lp["bg"]
        u = n2 @ lp["wu"] + lp["bu"]
        h = h + (F.gelu(g) * u @ lp["wd"] + lp["bd"])
    nf = F.layer_norm(h, (D,), p["lnf_g"], p["lnf_b"], EPS)
    logits = nf @ p["head_w"] + p["head_b"]
    return F.cross_entropy(logits, y)


def parse_bits(out):
    got = {}
    for line in out.splitlines():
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
    print(f"char_lm {stage}: {total} numbers, {same} bit-identical, worst {worst:.3f} of tolerance")
    return worst


def main():
    os.chdir(ROOT)
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    if not (Path("data/bendtorch/char_lm/init.bin")).exists():
        subprocess.run([sys.executable, "scripts/make_char_lm_data.py"], check=True, env=env)
    torch.set_num_threads(1)
    base = load_init("data/bendtorch/char_lm/init.bin")
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        binary = str(Path(tmp) / "char_lm")
        subprocess.run(["blood", "build", "--release", "demos.char_lm.main", "-o", binary],
                       check=True, capture_output=True, text=True, env=env)

        # 1. grads on batch 0
        p = {k: torch.tensor(v, requires_grad=True) for k, v in base.items()}
        x, y = load_batch("data/bendtorch/char_lm/batches.bin", 0)
        loss = forward(p, torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64)))
        loss.backward()
        ref = {"loss": np.array([float(loss.detach())], dtype=np.float32)}
        for name, _ in shapes():
            ref[f"grad.{name}"] = p[name].grad.detach().numpy().astype(np.float32)
        out = subprocess.run([binary, "grads"], capture_output=True, text=True, check=True, env=env).stdout
        compare("grads", parse_bits(out), ref, failures)

        # 2. 20 AdamW steps
        p = {k: torch.tensor(v, requires_grad=True) for k, v in base.items()}
        opt = torch.optim.AdamW(list(p.values()), lr=LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=WD)
        ref_losses = []
        for step in range(20):
            x, y = load_batch("data/bendtorch/char_lm/batches.bin", step)
            opt.zero_grad()
            loss = forward(p, torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64)))
            ref_losses.append(float(loss.detach()))
            loss.backward()
            opt.step()
        out = subprocess.run([binary, "train", "20"], capture_output=True, text=True, check=True, env=env).stdout
        got_losses = parse_bits(out)["loss"].reshape(-1)
        compare("train 20 losses", {"loss": got_losses}, {"loss": np.array(ref_losses, dtype=np.float32)}, failures)
        print(f"char_lm loss: blood {got_losses[0]:.6f} -> {got_losses[-1]:.6f}, torch {ref_losses[0]:.6f} -> {ref_losses[-1]:.6f}")

        # 3. a checkpoint after 30 steps, read by a new process, against 50 steps straight
        def steps(*args):
            return subprocess.run([binary, *args], capture_output=True, text=True, check=True, env=env).stdout
        straight = steps("train", "50", f"{tmp}/straight.ck")
        first = steps("train", "30", f"{tmp}/thirty.ck")
        rest = steps("resume", f"{tmp}/thirty.ck", "20", f"{tmp}/resumed.ck")
        if first + rest != straight or Path(f"{tmp}/resumed.ck").read_bytes() != Path(f"{tmp}/straight.ck").read_bytes():
            failures.append("resume: 30 steps, a checkpoint and 20 more differ from 50 steps straight")
        else:
            print("char_lm resume: 30 steps, a new process and 20 more give the bits of 50 straight")

    if failures:
        print("\n".join(failures[:20]))
        sys.exit(1)
    print("char_lm twin: PASS")


if __name__ == "__main__":
    main()
