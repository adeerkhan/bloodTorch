"""Number formats, long sums, int8 weights and safetensors files, against PyTorch.

`demos/formats_twin.blood` does the work on inputs written here. The `f32` samples, the int8 cases
and the safetensors files follow BendTorch's `reference/test_dtype.py` and `reference/test_safetensors.py`
(MIT, Copyright (c) 2026 Renan Vinicius, commit afbe09d).

  half    `f32` to BF16 and F16 for about 1.4 million numbers of every kind, all 65,536 patterns of each
          format to `f32`, and back; bit for bit
  sums    a sum and a dot product of up to a million terms against the exact answer (`math.fsum`), within the
          error bound of adding up in `f64`
  int8    8-bit weights by row, their scales and the way back, bit for bit; the product within the tolerance
  files   safetensors files written here and read by Blood, and written by Blood and read here, bit for bit, in
          `f32`, F16 and BF16; damaged files must be refused. The header is read by PyTorch's own reader, and the
          whole file by the `safetensors` package too if that is installed

Usage: scripts/formats_compare.py [path of a built demos.formats_twin.main] [group ..]
"""
import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent


def run(binary, *args):
    done = subprocess.run([binary, *map(str, args)], capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"formats_twin {' '.join(map(str, args))} failed: {done.stdout.strip()} {done.stderr.strip()}")
    return done.stdout


def sample():
    """Every top half with the low halves that decide BF16's rounding, every F16 exponent with the bits that
    decide F16's, ties among F16's subnormals, random words and named edges."""
    rng = np.random.default_rng(20261018)
    hi = np.arange(65536, dtype=np.uint32) << 16
    parts = [hi | np.uint32(lo) for lo in (0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF)]
    parts.append(hi | rng.integers(0, 65536, 65536, dtype=np.uint32))
    m10 = np.arange(1024, dtype=np.uint32) << 13
    for sign in (0, 0x80000000):
        for e in range(101, 144):
            base = np.uint32(sign | (e << 23)) | m10
            parts += [base | np.uint32(lo) for lo in (0, 1, 0xFFF, 0x1000, 0x1001, 0x1FFF)]
            parts.append(base | rng.integers(0, 0x2000, 1024, dtype=np.uint32))
        for e in range(102, 113):  # subnormal in F16: units of 2^-24, ties at half a unit
            sh = 126 - e
            q = np.arange((1 << 23) >> sh, max(1, (1 << 24) >> sh), dtype=np.uint32)
            for d in (-1, 0, 1):
                mant = (q << sh) | np.uint32((1 << (sh - 1)) + d)
                parts.append(np.uint32(sign | (e << 23)) | (mant & 0x7FFFFF))
    parts.append(rng.integers(0, 2**32, 1 << 18, dtype=np.uint64).astype(np.uint32))
    parts.append(np.array([0x7F800001, 0xFF800001, 0x7FBFFFFF, 0x7FFFFFFF, 0xFFFFFFFF, 0x7FA00000, 0x7F802000,
                           0x00000001, 0x80000001, 0x007FFFFF, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F7F8000, 0x7F7F7FFF,
                           0x477FE000, 0x477FEFFF, 0x477FF000, 0x477FF001, 0x33000000, 0x33000001, 0xB3000000,
                           0x387FC000, 0x387FE000, 0x3F808000, 0x3F818000], dtype=np.uint32))
    return np.concatenate(parts)


def bits16(t):
    return t.contiguous().view(torch.int16).numpy().view(np.uint16)


def same_bits(name, got, want, failures):
    got, want = np.asarray(got).reshape(-1), np.asarray(want).reshape(-1)
    if got.shape != want.shape:
        failures.append(f"{name}: {got.size} numbers, expected {want.size}")
        return
    bad = np.nonzero(got != want)[0]
    print(f"half: {name}: {want.size - bad.size} of {want.size} with PyTorch's bits")
    if bad.size:
        failures.append(f"{name}: {bad.size} differ, first [{bad[0]}]: blood {got[bad[0]]:#x}, torch {want[bad[0]]:#x}")


def half(binary, d):
    failures, x = [], sample()
    Path(d, "in.bin").write_bytes(x.astype("<u4").tobytes())
    run(binary, "half", f"{d}/in.bin", f"{d}/out.bin")
    raw, at = Path(d, "out.bin").read_bytes(), 0

    def take(kind, n):
        nonlocal at
        out = np.frombuffer(raw, kind, n, at)
        at += out.nbytes
        return out

    t = torch.from_numpy(x.view(np.float32).copy())
    for name, dt in (("BF16", torch.bfloat16), ("F16", torch.float16)):
        same_bits(f"f32 to {name}", take("<u2", x.size), bits16(t.to(dt)), failures)
    every = torch.from_numpy(np.arange(65536, dtype=np.uint16).view(np.int16).copy())
    for name, dt in (("BF16", torch.bfloat16), ("F16", torch.float16)):
        up = every.view(dt).to(torch.float32)
        same_bits(f"{name} to f32", take("<u4", 65536), up.numpy().view(np.uint32), failures)
        same_bits(f"{name} to f32 and back", take("<u2", 65536), bits16(up.to(dt)), failures)
    assert at == len(raw)
    return failures


def ulps(x, exact):
    return abs(float(x) - exact) / float(np.spacing(np.float32(abs(exact))))


def sums(binary, d):
    failures, rng = [], np.random.default_rng(5)
    cases = {
        "1,000,000 normal numbers": rng.standard_normal((2, 1_000_000)),
        "1,000,000 times 0.1": np.full((2, 1_000_000), 0.1),
        "49,152 probabilities": np.exp(rng.standard_normal((2, 49152)) * 4 - 12),
        "terms that cancel": np.concatenate([(a := rng.standard_normal((2, 5000)) * 1e6) * [[1], [1]], -a * [[1], [-1]],
                                             rng.standard_normal((2, 1))], axis=1),
        "31 numbers": rng.standard_normal((2, 31)), "one number": np.array([[3.0], [0.1]]),
    }
    for name, x in cases.items():
        x = x.astype("<f4")
        Path(d, "in.bin").write_bytes(x.tobytes())
        run(binary, "sums", f"{d}/in.bin", f"{d}/out.bin")
        s64, s32, d64, d32, r32 = np.frombuffer(Path(d, "out.bin").read_bytes(),
                                                np.dtype("<f8,<f4,<f8,<f4,<f4"))[0].tolist()
        a, b = x.astype(np.float64)
        # A product of two f32 is exact in f64, so only the additions round: n terms are off by at most
        # n * 2^-53 times the sum of their sizes, and turning the total into f32 adds half a step.
        cases64 = (("sum", s64, s32, a), ("dot", d64, d32, a * b))
        ta, tb = torch.from_numpy(x[0].copy()), torch.from_numpy(x[1].copy())
        for (what, got64, got32, terms), theirs in zip(cases64, (ta.sum(), ta @ tb)):
            want, bound = math.fsum(terms), len(terms) * 2.0**-53 * math.fsum(np.abs(terms))
            if abs(got64 - want) > bound or np.float32(got64) != np.float32(got32):
                failures.append(f"{name}: {what} {got64!r}, exact {want!r}, off by more than {bound!r}")
            print(f"sums: {name}: {what} {ulps(got32, want):.2f} f32 steps from exact, PyTorch {ulps(theirs, want):.2f}"
                  + (f", running f32 {ulps(r32, want):.2f}" if what == "dot" else ""))
    return failures


def int8(binary, d):
    failures, g, worst, total = [], torch.Generator().manual_seed(11), 0.0, 0
    cases = []
    w = torch.randn(65, 32, generator=g) * 0.02
    w[0] = 0.0                                                         # a row of zeros: scale 0
    w[1] = torch.tensor([127.0] + [k + 0.5 for k in range(-15, 16)])  # scale 1: every other entry a tie
    w[2, 5] = -1.0                                                     # the largest is negative
    w[3] = torch.arange(32) * 6 * 1.4e-45                             # subnormal: a weight passes 127 steps
    cases.append((w, torch.randn(16, 32, generator=g)))
    for rows, cols, n in ((1, 1, 1), (3, 31, 2), (7, 33, 5), (40, 576, 9), (100, 1000, 1)):
        cases.append((torch.randn(rows, cols, generator=g) * 0.1, torch.randn(n, cols, generator=g)))
    for w, x in cases:
        rows, cols, n = *w.shape, x.shape[0]
        Path(d, "w.bin").write_bytes(w.numpy().tobytes())
        Path(d, "x.bin").write_bytes(x.numpy().tobytes())
        run(binary, "int8", rows, cols, f"{d}/w.bin", f"{d}/x.bin", f"{d}/out.bin")
        raw, at = Path(d, "out.bin").read_bytes(), 0
        s = w.abs().amax(dim=1) / 127.0
        q = torch.where(s[:, None] == 0, torch.zeros_like(w), torch.round(w / s[:, None])).clamp(-127, 127).to(torch.int8)
        for name, want in (("numbers", q), ("scales", s), ("weights", q.float() * s[:, None])):
            b = want.contiguous().numpy().tobytes()
            if raw[at:at + len(b)] != b:
                failures.append(f"int8 {rows}x{cols}: the {name} are not PyTorch's")
            at += len(b)
        y, want = np.frombuffer(raw, "<f4", offset=at).astype(np.float64), ((x @ q.float().T) * s).double().numpy().reshape(-1)
        err = float((np.abs(y - want) / (1e-6 + 1e-5 * np.abs(want))).max())
        worst, total = max(worst, err), total + rows * cols
        if y.size != n * rows or not err <= 1:
            failures.append(f"int8 {rows}x{cols}: product {err:.3f} of the tolerance")
    print(f"int8: {len(cases)} matrices, {total} weights: numbers, scales and weights with PyTorch's bits; "
          f"products within {worst:.3f} of the tolerance")
    return failures


DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}


def raw_bytes(t):
    return t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""


def write_safetensors(path, tensors, order=None, meta="first", indent=None, pad=0):
    """`tensors`: name to tensor; `order`: the names in the order of their bytes. By the format's description, and
    apart from Blood's writer."""
    names, spans, at = {v: k for k, v in DTYPES.items()}, {}, 0
    for name in order or tensors:
        size = tensors[name].numel() * tensors[name].element_size()
        spans[name], at = [at, at + size], at + size
    items = [(n, {"dtype": names[t.dtype], "shape": list(t.shape), "data_offsets": spans[n]}) for n, t in tensors.items()]
    if meta:
        items.insert(0 if meta == "first" else len(items), ("__metadata__", {"format": "pt", "note": 'a "b": \\ {'}))
    text = json.dumps(dict(items), indent=indent).encode() + b" " * pad
    Path(path).write_bytes(struct.pack("<Q", len(text)) + text + b"".join(raw_bytes(tensors[n]) for n in order or tensors))


def read_safetensors(path):
    from torch.distributed.checkpoint._hf_utils import _get_safetensors_file_metadata
    with open(path, "rb") as f:
        head, at = _get_safetensors_file_metadata(f)
        data = bytearray(f.read())
    out, end = {}, 0
    assert at % 8 == 0 and head.pop("__metadata__") == {"format": "pt"}
    for name, e in head.items():
        a, b = e["data_offsets"]
        assert a == end, "a gap or an overlap"
        out[name], end = torch.frombuffer(data[a:b] or bytearray(8), dtype=DTYPES[e["dtype"]])[:(b - a)].reshape(e["shape"]) \
            if b > a else torch.empty(e["shape"], dtype=DTYPES[e["dtype"]]), b
    assert end == len(data)
    return out


def files(binary, d):
    failures, numbers, g = [], 0, torch.Generator().manual_seed(1021)
    try:
        from safetensors.torch import load_file
    except ImportError:
        load_file = None
    every = torch.from_numpy(np.arange(65536, dtype=np.uint16).view(np.int16).copy())
    t = {"model.a.weight": torch.randn(3, 5, generator=g), "model.b.weight": (torch.randn(7, 2, generator=g) * 3).bfloat16(),
         "model.c": torch.randn((), generator=g), 'odd "name" with \\ : { and \u00e9': (torch.randn(9, generator=g)).half(),
         "none": torch.empty(0, 4), "every bf16": every.view(torch.bfloat16), "every f16": every.view(torch.float16).reshape(256, 256),
         "large": torch.randn(1000, 1000, generator=g)}
    order, count = sorted(t, key=lambda n: (len(n), n)), 0
    for meta in ("first", "last", None):
        for indent in (None, 2):
            for pad in (0, 1, 3, 6):
                write_safetensors(f"{d}/in.safetensors", t, order, meta, indent, pad)
                kind = ("f32", "f16", "bf16")[count % 3]
                run(binary, "files", f"{d}/in.safetensors", f"{d}/out.safetensors", kind)
                got = read_safetensors(f"{d}/out.safetensors")
                if list(got) != order:
                    failures.append(f"files: {list(got)} instead of {order}")
                if load_file and any(raw_bytes(load_file(f"{d}/out.safetensors")[n]) != raw_bytes(got[n]) for n in order):
                    failures.append("files: the safetensors package reads other numbers")
                for name, x in t.items():
                    want = x.to(torch.float32).to(DTYPES[kind.upper()])
                    a, b = raw_bytes(got[name]), raw_bytes(want)
                    if got[name].shape != x.shape or a != b:
                        failures.append(f"files: {name} in {kind} differs from PyTorch")
                    numbers += x.numel()
                count += 1
    print(f"files: {count} files read and written again, {numbers} numbers with PyTorch's bits; "
          + ("the safetensors package reads them too" if load_file else "the safetensors package is not installed"))

    # Files that must be refused: the bytes, and what Blood says
    write_safetensors(f"{d}/good", {k: t[k] for k in ("model.a.weight", "model.c")})
    good = Path(d, "good").read_bytes()
    n = struct.unpack("<Q", good[:8])[0]

    def with_header(change):
        head = json.loads(good[8:8 + n])
        change(head)
        text = json.dumps(head).encode()
        return struct.pack("<Q", len(text)) + text + good[8 + n:]

    def entry(**kw):
        return with_header(lambda h: h["model.a.weight"].update(kw))

    bad = {"empty": b"", "three bytes": b"\x05\0\0", "header cut": good[:40], "no numbers": good[:8 + n], "one byte short": good[:-1],
           "one byte long": good + b"\0", "a header longer than the file": struct.pack("<Q", 1000) + b"{}",
           "a header of 2^63 bytes": struct.pack("<Q", 1 << 63) + good[8:], "a broken header": good[:8] + b"{" * n + good[8 + n:],
           "wrong shape": entry(shape=[3, 6]), "negative shape": entry(shape=[-3, -5]), "an end past the file": entry(data_offsets=[0, 6000]),
           "an end before the start": entry(data_offsets=[60, 0]), "a gap": with_header(lambda h: h.pop("model.a.weight")),
           "overlap": with_header(lambda h: h["model.c"].update(data_offsets=[56, 60])),
           "a shape past 2^64": entry(shape=[1 << 40, 1 << 40]), "an unknown format": entry(dtype="F31"),
           "whole numbers": entry(dtype="I32")}
    for name, raw in bad.items():
        Path(d, "bad").write_bytes(raw)
        Path(d, "none").unlink(missing_ok=True)
        done = subprocess.run([binary, "files", f"{d}/bad", f"{d}/none", "f32"], capture_output=True, text=True)
        want = "BadDtype" if name in ("an unknown format", "whole numbers") else "BadFile"
        if done.returncode != 2 or want not in done.stdout + done.stderr or Path(d, "none").exists():
            failures.append(f"files: {name}: exit {done.returncode}, {done.stderr.strip()[:80]!r}, expected {want}")
    print(f"files: {len(bad)} damaged files, all refused" if not failures else "files: FAILED")
    return failures


GROUPS = {"half": half, "sums": sums, "int8": int8, "files": files}


def main():
    args = sys.argv[1:]
    binary = args.pop(0) if args and args[0] not in GROUPS else None
    unknown = [a for a in args if a not in GROUPS]
    if unknown:
        sys.exit(f"unknown group {unknown[0]}; the groups are {' '.join(GROUPS)}")
    with tempfile.TemporaryDirectory(dir=ROOT / ".local" if (ROOT / ".local").is_dir() else None) as d:
        if not binary:
            binary = f"{d}/formats_twin"
            subprocess.run(["blood", "build", "--release", "demos.formats_twin.main", "-o", binary], cwd=ROOT, check=True,
                           stdout=subprocess.DEVNULL)
        failures = []
        for name in args or GROUPS:
            failures += GROUPS[name](binary, d)
    for f in failures[:20]:
        print("  " + f)
    print("formats twin: " + ("FAIL" if failures else "PASS"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
