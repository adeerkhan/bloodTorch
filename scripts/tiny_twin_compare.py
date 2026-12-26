#!/usr/bin/env python3
"""Check bloodTorch's two-layer Llama twin against BendTorch's PyTorch twin
(grads on batch 0, and 20 AdamW steps against float32 and float64 references)."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def parse_bits(out: str):
    got = {}
    for line in out.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0].startswith("final.") or p[0].startswith("grad."):
            w = np.array([int(x) for x in p[1:]], dtype=np.uint32).view(np.float32)
        else:
            w = np.array([int(x) for x in p[1:]], dtype=np.uint32).view(np.float32)
        got.setdefault(p[0], []).append(w)
    return {k: (v[0] if len(v) == 1 else np.stack(v)) for k, v in got.items()}


def parse64(out: str):
    got = {}
    for line in out.splitlines():
        p = line.split()
        if not p:
            continue
        got.setdefault(p[0], []).extend(float(x) for x in p[1:])
    return {k: np.array(v, dtype=np.float64) for k, v in got.items()}


def compare(stage, b, ref, failures):
    worst = 0.0
    same = total = 0
    for name, rv in ref.items():
        bv = b.get(name)
        if bv is None:
            failures.append(f"{stage}: no {name}")
            continue
        r64 = rv.astype(np.float64).reshape(-1)
        b64 = bv.astype(np.float64).reshape(-1)
        if r64.shape != b64.shape:
            failures.append(f"{stage} {name}: shape {b64.shape} vs {r64.shape}")
            continue
        with np.errstate(invalid="ignore"):
            err = np.abs(b64 - r64) / (1e-6 + 1e-5 * np.abs(r64))
        err = np.where((np.isnan(b64) & np.isnan(r64)) | (b64 == r64), 0.0, err)
        err = np.where(np.isnan(err), np.inf, err)
        mx = float(err.max()) if err.size else 0.0
        worst = max(worst, mx)
        if mx > 1.0:
            i = int(err.argmax())
            failures.append(f"{stage} {name}[{i}]: blood {b64[i]!r} torch {r64[i]!r} ({mx:.2f}x)")
        same += int((bv.view(np.uint32) == rv.view(np.uint32)).sum())
        total += rv.size
    print(f"tiny {stage}: {total} numbers, {same} bit-identical, worst {worst:.3f} of tolerance")
    return worst


def check64(stage, b, t, r64, failures):
    worst = 0.0
    for name, r in r64.items():
        bv = b[name].astype(np.float64).reshape(-1)
        tv = t[name].astype(np.float64).reshape(-1)
        err = np.abs(bv - r) / (1e-6 + 1e-5 * np.abs(r))
        mx = float(err.max())
        worst = max(worst, mx)
        if mx > 1.0:
            eb = np.sqrt(np.mean((bv - r) ** 2))
            et = np.sqrt(np.mean((tv - r) ** 2))
            if not eb <= 2.0 * et:
                failures.append(f"{stage} {name}: {mx:.2f}x from float64, blood rms {eb:.2e}, torch {et:.2e}")
    print(f"tiny {stage} vs float64: worst element {worst:.3f} of tolerance")


def main():
    os.chdir(ROOT)
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        binary = str(Path(tmp) / "tiny_llama")
        subprocess.run(["blood", "build", "--release", "demos.tiny_llama.main", "-o", binary], check=True,
                       capture_output=True, text=True, env=env)
        def ref(*args):
            return subprocess.run([sys.executable, "reference/tiny_ref.py", *args], capture_output=True,
                                  text=True, check=True, env=env).stdout
        bg = parse_bits(subprocess.run([binary, "grads"], capture_output=True, text=True, check=True, env=env).stdout)
        tg = parse_bits(ref("grads"))
        compare("grads", bg, tg, failures)

        bt = parse_bits(subprocess.run([binary, "train", "20"], capture_output=True, text=True, check=True, env=env).stdout)
        tt = parse_bits(ref("train", "20"))
        # drop the first loss? both print 20 loss lines before updates; shapes match directly
        compare("train 20", bt, tt, failures)
        r64 = parse64(ref("train64", "20"))
        check64("train 20", bt, tt, r64, failures)

        # Generation: 100 steps, then 64 chars greedily from the prompt; PyTorch,
        # given Blood's trained weights, must produce the same ids.
        prompt = "ROMEO:\nBut soft, wh"
        out = subprocess.run([binary, "sample", "100", "64", prompt], capture_output=True,
                              text=True, check=True, env=env).stdout
        ids_line = next(line for line in out.splitlines() if line.startswith("ids"))
        blood_ids = ids_line.split()[1:]
        ref_ids = subprocess.run([sys.executable, "reference/tiny_ref.py", "generate", prompt, "64"],
                                  input=out, capture_output=True, text=True, check=True,
                                  env=env).stdout.split()[1:]
        same = sum(1 for a, b in zip(blood_ids, ref_ids) if a == b)
        print(f"tiny generation: 64 characters, {same}/64 the same as PyTorch's from the same weights")
        if blood_ids != ref_ids:
            failures.append("generation mismatch between Blood and PyTorch")

        # Checkpoints: save after 30 steps, resume for 20; the final weights must be
        # the same bits as 50 uninterrupted steps.
        ck = Path(tmp) / "ck.bin"
        subprocess.run([binary, "save", "30", str(ck)], capture_output=True, text=True,
                       check=True, env=env)
        saved_size = ck.stat().st_size
        resumed_out = subprocess.run([binary, "resume", str(ck), "30", "20"], capture_output=True,
                                      text=True, check=True, env=env).stdout
        whole_out = subprocess.run([binary, "train", "50"], capture_output=True, text=True,
                                    check=True, env=env).stdout
        finals_resumed = [line for line in resumed_out.splitlines() if line.startswith("final.")]
        finals_whole = [line for line in whole_out.splitlines() if line.startswith("final.")]
        same_bits = bool(finals_resumed) and finals_resumed == finals_whole
        print(f"tiny checkpoint: save after 30 steps ({saved_size} bytes), resume for 20: "
              f"the final weights {'are' if same_bits else 'are NOT'} the same bits as 50 steps without a stop")
        if not same_bits:
            failures.append("checkpoint resume differs from uninterrupted training")
        expected_size = (3 * 22752 + 2) * 4
        if saved_size != expected_size:
            failures.append(f"checkpoint is {saved_size} bytes, expected BendTorch layout {expected_size}")
    if failures:
        print("\n".join(failures[:20]))
        sys.exit(1)
    print("tiny twin: PASS")


if __name__ == "__main__":
    main()
