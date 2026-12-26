#!/usr/bin/env python3
"""Write the char-LM twin data: initial weights and batches for a 2-layer causal
transformer on Tiny Shakespeare (vocab 65, d=32, 2 heads, T=16, B=4, FF=64).

Files written under data/bendtorch/char_lm/:
  init.bin     all weights as little-endian f32 in the order used by demos/char_lm.blood
  batches.bin  STEPS x B x (T+1) uint8 token ids
  meta.txt      shape constants and parameter names
"""
import argparse
from pathlib import Path

import numpy as np
import torch

V, D, H, T, B, FF, LAYERS = 65, 32, 2, 16, 4, 64, 2
STEPS = 200
SRC = Path("data/bendtorch/tiny")


def shapes():
    out = [("emb", (V, D))]
    for layer in range(LAYERS):
        out += [
            (f"b{layer}.ln1_g", (D,)), (f"b{layer}.ln1_b", (D,)),
            (f"b{layer}.wq", (D, D)), (f"b{layer}.bq", (D,)),
            (f"b{layer}.wk", (D, D)), (f"b{layer}.bk", (D,)),
            (f"b{layer}.wv", (D, D)), (f"b{layer}.bv", (D,)),
            (f"b{layer}.wo", (D, D)), (f"b{layer}.bo", (D,)),
            (f"b{layer}.ln2_g", (D,)), (f"b{layer}.ln2_b", (D,)),
            (f"b{layer}.wg", (D, FF)), (f"b{layer}.bg", (FF,)),
            (f"b{layer}.wu", (D, FF)), (f"b{layer}.bu", (FF,)),
            (f"b{layer}.wd", (FF, D)), (f"b{layer}.bd", (D,)),
        ]
    out += [
        ("lnf_g", (D,)), ("lnf_b", (D,)),
        ("head_w", (D, V)), ("head_b", (V,)),
    ]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/bendtorch/char_lm")
    ap.add_argument("--steps", type=int, default=STEPS)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vocab = (SRC / "vocab.txt").read_text()
    text = (SRC / "input.txt").read_text()
    assert len(vocab) == V
    ids = np.array([vocab.index(c) for c in text], dtype=np.uint8)
    g = torch.Generator().manual_seed(0)
    entries = []
    for name, shape in shapes():
        if name.endswith(("ln1_g", "ln2_g", "lnf_g")):
            t = torch.ones(shape)
        elif name.endswith(("_b", "_g")) or name.endswith("lnf_b") or name in ("bq", "bk", "bv", "bo", "bg", "bu", "bd", "head_b") or ".b" in name:
            t = torch.zeros(shape)
        else:
            t = torch.randn(*shape, generator=g) * 0.02
        entries.append((name, t))
    blob = b"".join(t.numpy().astype("<f4").tobytes() for _, t in entries)
    (out / "init.bin").write_bytes(blob)
    offs = torch.randint(0, len(ids) - T - 1, (args.steps, B), generator=g).numpy()
    batches = np.stack([np.stack([ids[o:o + T + 1] for o in row]) for row in offs])
    (out / "batches.bin").write_bytes(batches.astype(np.uint8).tobytes())
    meta = [
        f"V={V} D={D} H={H} T={T} B={B} FF={FF} LAYERS={LAYERS} STEPS={args.steps}",
        "params=" + ",".join(f"{n}:{'x'.join(map(str, sh))}" for n, sh in shapes()),
    ]
    (out / "meta.txt").write_text("\n".join(meta) + "\n")
    n_floats = sum(t.numel() for _, t in entries)
    print(f"wrote {out}/init.bin ({n_floats} floats), batches.bin ({batches.size} bytes)")


if __name__ == "__main__":
    main()
