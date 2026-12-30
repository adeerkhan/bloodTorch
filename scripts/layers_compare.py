"""Every Tape layer on its own, forward and backward, against PyTorch.

This writes the inputs of every case to one file, `demos/layers_twin.blood` runs them all and writes each
layer's output and the gradient of each of its inputs, and PyTorch does the same from the same numbers.
The cases follow BendTorch's `reference/test_ops.py`, its `*_check.py` files, `test_fullattn.py` and
`test_tensor.py` (MIT, Copyright (c) 2026 Renan Vinicius, commit afbe09d); BatchNorm, reshape, the older
layers' edge cases, the random convolution shapes and the larger tensors are extra.

  act     activations, softmax, dropout and losses
  shape   broadcasting, repeated rows, tied embeddings, residual, linear layers with and without dx
  norm    LayerNorm, RMSNorm, GroupNorm, InstanceNorm, BatchNorm
  conv    Conv1d, Conv2d, ConvTranspose1d, max pooling
  attn    causal and full attention, shared key/value heads, 1D and 2D rotary positions
  ada     adaLN and AdaIN blocks built from the layers above
  tensor  add, subtract, multiply and divide with broadcasting, sums and means, reshape, flatten, permute,
          swapped axes, narrow, concatenate and batched matmul, on random shapes of rank 0 to 4 with sizes
          of 1 and 0

Each group runs 10 seeds of random inputs. Activations, row-wise layers, losses, GroupNorm and attention
also meet NaN, both infinities, both zeros, subnormal numbers and values that overflow.

The tolerance is BendTorch's: |blood - torch| <= 1e-6 + 1e-5 |torch|, NaN only for NaN and an infinity only
for the same one. Copies and one-step results must have PyTorch's bits.
Usage: scripts/layers_compare.py [path of a built demos.layers_twin.main] [group ..]
"""
import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
EPS, SEEDS = 1e-5, 10
NAN, INF = float("nan"), float("inf")
EDGE = [NAN, INF, -INF, 0.0, -0.0, 1e-40, -1e-40, 1.5e-45, 89.0, -89.0, 104.0, -104.0, 1e6, -1e6, 20.0, -20.0,
        1e-7, -1e-7, 0.5, -0.5, 1.0, -1.0, 3.0, -3.0, 7.0, -7.0, 0.1, -0.1, 2.0, -2.0]
# "A" holds the non-finite rows, "B" the finite extremes.
ROW_EDGE = {
    "A": [[NAN, 1.0, 2.0, 3.0, 4.0, 5.0], [INF, 1.0, -1.0, 0.0, 2.0, -2.0], [-INF, 0.5, -INF, 2.0, -INF, -1.0],
          [-INF] * 6, [INF, INF, 0.0, 1.0, 2.0, 3.0]],
    "B": [[3e38, -3e38, 1e38, 2e38, -1e38, 1.0], [1e-40, -1e-40, 1.5e-45, 0.0, -0.0, 1e-39], [-0.0] * 6,
          [89.0, -89.0, 104.0, -104.0, 1e6, -1e6], [1e-7, -1e-7, 20.0, -20.0, 0.5, -0.5]],
}


class Cases:
    def __init__(self):
        self.blob, self.want = [], []

    def add(self, name, op, inputs, fn, ints=(), nums=(), ids=(), loss=False, exact=False, zeros=False, fix=None,
            const=(), g=None, dy=None):
        """`fn` maps `inputs` to the output. Both use Blood's layout, so the gradients come back in it too.
        `const` lists inputs that get no gradient; `zeros` also compares the sign of every zero; `fix`
        changes the expected tensors where a difference is accepted, with the reason at the call; `dy` is
        the gradient of the output, random unless given."""
        leaves = [t.detach().clone().requires_grad_(i not in const) for i, t in enumerate(inputs)]
        y = fn(*leaves)
        y, more = y if isinstance(y, tuple) else (y, [])
        sent = [t.detach() for t in inputs]
        if loss:
            y.backward()
        else:
            dy = torch.randn(y.shape, generator=g) if dy is None else dy
            y.backward(dy)
            sent.append(dy)
        want = [y.detach().reshape(-1)] + [t.grad.reshape(-1) for t in leaves if t.requires_grad]
        want += [m.detach().reshape(-1) for m in more]
        if fix:
            fix(want)
        self.want.append((name, [w.numpy() for w in want], exact, zeros))
        b = op.encode()
        out = [struct.pack("<I", len(b)), b]
        for vals, kind in ((ints, "I"), (nums, "f"), (ids, "I")):
            out.append(struct.pack(f"<I{len(vals)}{kind}", len(vals), *vals))
        out.append(struct.pack("<I", len(sent)))
        for t in sent:
            out.append(struct.pack(f"<{t.dim() + 1}I", t.dim(), *t.shape))
            out.append(t.contiguous().numpy().astype("<f4").tobytes())
        self.blob.append(b"".join(out))

    def run(self, binary, d):
        """Runs every case in one process. Returns the failures and a summary."""
        Path(d, "cases.bin").write_bytes(struct.pack("<I", len(self.blob)) + b"".join(self.blob))
        done = subprocess.run([binary, f"{d}/cases.bin", f"{d}/out.bin"], capture_output=True, text=True)
        if done.returncode:
            sys.exit(f"layers_twin failed: {done.stdout.strip()} {done.stderr.strip()}")
        raw, at = Path(d, "out.bin").read_bytes(), 0
        failures, total, same, worst = [], 0, 0, 0.0
        for name, want, exact, zeros in self.want:
            count = struct.unpack_from("<I", raw, at)[0]
            at += 4
            if count != len(want):
                sys.exit(f"{name}: {count} tensors, expected {len(want)}")
            for k, w in enumerate(want):
                n = struct.unpack_from("<I", raw, at)[0]
                b = np.frombuffer(raw, "<f4", n, at + 4)
                at += 4 + 4 * n
                part = f"{name} {'y' if k == 0 else f'out {k}'}"
                if n != w.size:
                    failures.append(f"{part}: {n} numbers, expected {w.size}")
                    continue
                if n == 0:
                    continue
                bits = (b.view(np.uint32) == w.view(np.uint32)) | (np.isnan(b) & np.isnan(w))
                bd, wd = b.astype(np.float64), w.astype(np.float64)
                with np.errstate(invalid="ignore"):
                    err = np.where(bits | (bd == wd), 0.0, np.abs(bd - wd) / (1e-6 + 1e-5 * np.abs(wd)))
                err = np.where(np.isnan(err), INF, err)
                if exact:
                    err = np.where(bits, 0.0, INF)
                if zeros:
                    err = np.where((bd == 0) & (wd == 0) & ~bits, INF, err)
                total, same, worst = total + n, same + int(bits.sum()), max(worst, float(err.max()))
                if err.max() > 1:
                    i = int(err.argmax())
                    failures.append(f"{part}[{i}]: blood {b[i]!r}, torch {w[i]!r} ({int((err > 1).sum())} of {n} differ)")
        if at != len(raw):
            failures.append(f"{len(raw) - at} bytes of output left over")
        return failures, f"{len(self.want)} cases, {total} numbers, {same} with PyTorch's bits, worst {worst:.3f} of the tolerance"


def spiced(g, *shape):
    """Normal values, with both zeros and two saturating values in fixed places."""
    x = torch.randn(*shape, generator=g)
    x.view(-1)[:4] = torch.tensor([0.0, -0.0, 12.0, -12.0])
    return x


def mix32(x):
    x = np.asarray(x, dtype=np.uint32).copy()
    x ^= x >> np.uint32(16)
    x *= np.uint32(2146121005)
    x ^= x >> np.uint32(15)
    x *= np.uint32(2221713035)
    return x ^ (x >> np.uint32(16))


def dropout_mask(n, seed, step, p):
    """BendTorch's mask: number i is kept, times 1 / (1 - p), when (mix32(key + i) >> 8) / 2^24 >= p."""
    with np.errstate(over="ignore", divide="ignore"):
        key = mix32(np.uint32(seed) ^ mix32(np.uint32(step)))
        u = (mix32(key + np.arange(n, dtype=np.uint32)) >> np.uint32(8)).astype(np.float32) / np.float32(2 ** 24)
        scale = np.float32(1.0) / (np.float32(1.0) - np.float32(p))
    return torch.from_numpy(np.where(u < np.float32(p), np.float32(0.0), scale).astype(np.float32))


ACTS = {"relu": torch.relu, "tanh": torch.tanh, "silu": F.silu, "gelu": F.gelu, "sigmoid": torch.sigmoid,
        "gelu_tanh": lambda x: F.gelu(x, approximate="tanh")}
ROWS = {"softmax": lambda x: F.softmax(x, -1), "log_softmax": lambda x: F.log_softmax(x, -1)}
LOSSES = {"nll": F.nll_loss, "cross_entropy": F.cross_entropy}


def act(c):
    def gelu_inf(want):
        # PyTorch's own exact GELU at +inf is +inf or NaN depending on the CPU; the limit is +inf.
        want[0][1] = INF

    for seed in range(SEEDS):
        g = torch.Generator().manual_seed(seed)
        for shape in ((5, 6), (3, 17), (1, 1)):
            for name, fn in ACTS.items():
                x = spiced(g, *shape) if shape != (1, 1) else torch.randn(1, 1, generator=g)
                c.add(f"{name} {seed} {shape}", name, [x], fn, g=g, exact=name == "relu", zeros=True)
            for name, fn in ROWS.items():
                x = spiced(g, *shape) if shape != (1, 1) else torch.randn(1, 1, generator=g)
                c.add(f"{name} {seed} {shape}", name, [x], fn, g=g)
            labels = torch.randint(0, shape[1], (shape[0],), generator=g)
            for name, fn in LOSSES.items():
                x = torch.randn(*shape, generator=g) * 3
                c.add(f"{name} {seed} {shape}", name, [x], lambda x, fn=fn: fn(x, labels), ids=labels.tolist(), loss=True)
            t = torch.randn(*shape, generator=g)
            c.add(f"mse {seed} {shape}", "mse", [torch.randn(*shape, generator=g)], lambda x: F.mse_loss(x, t),
                  nums=t.reshape(-1).tolist(), loss=True)
            for p, step in ((0.25, 0), (0.25, 3), (0.5, 4), (0.0, 1), (1.0, 2)):
                k = dropout_mask(shape[0] * shape[1], 7 + seed, step, p).reshape(shape)
                c.add(f"dropout {seed} {shape} {p} {step}", "dropout", [torch.randn(*shape, generator=g)],
                      lambda x: x * k, ints=[7 + seed, step], nums=[p], g=g, exact=True)
        for name, fn in ACTS.items():
            c.add(f"{name} {seed} edges", name, [torch.tensor(EDGE).reshape(5, 6)], fn, g=g, zeros=True,
                  exact=name == "relu", fix=gelu_inf if name == "gelu" else None)
        for kind, rows in ROW_EDGE.items():
            for name, fn in ROWS.items():
                c.add(f"{name} {seed} edges {kind}", name, [torch.tensor(rows)], fn, g=g)
            labels = torch.arange(5)
            for name, fn in LOSSES.items():
                c.add(f"{name} {seed} edges {kind}", name, [torch.tensor(rows)], lambda x, fn=fn: fn(x, labels),
                      ids=labels.tolist(), loss=True)


def rms_norm(x, gain):
    return gain * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS))


def shape(c):
    pairs = [((3, 4), (3, 4)), ((3, 4), (4,)), ((4,), (3, 4)), ((3, 4), (3, 1)), ((1, 4), (3, 1)), ((2, 1, 3), (4, 1)),
             ((2, 3, 5), (1,)), ((1, 1), (2, 1, 7)), ((2, 3, 4, 5), (2, 1, 1, 5)), ((17, 19), (19,)), ((1,), (1,))]
    for seed in range(SEEDS):
        g = torch.Generator().manual_seed(100 + seed)
        for a, b in pairs:
            for op, fn in (("add", torch.add), ("mul", torch.mul)):
                c.add(f"{op} {seed} {a} {b}", op, [torch.randn(*a, generator=g), torch.randn(*b, generator=g)], fn, g=g)
        for rows, cols, times in ((2, 4, 3), (1, 1, 5), (7, 3, 1)):
            c.add(f"repeat_rows {seed} {rows} {cols} {times}", "repeat_rows", [torch.randn(rows, cols, generator=g)],
                  lambda x: x.repeat_interleave(times, 0), ints=[times], g=g)
        c.add(f"reshape {seed}", "reshape", [torch.randn(2, 3, 4, generator=g)], lambda x: x.reshape(6, 4),
              ints=[6, 4], g=g, exact=True)
        for rows, cols in ((3, 5), (1, 4), (17, 9)):
            c.add(f"transpose {seed} {rows} {cols}", "transpose", [torch.randn(rows, cols, generator=g)], lambda x: x.T, g=g, exact=True)
        ids = [3, 0, 3, 6, 3]  # repeated rows: their gradients add up
        c.add(f"embedding {seed}", "embedding", [torch.randn(7, 4, generator=g)],
              lambda e: F.embedding(torch.tensor(ids), e), ids=ids, g=g)
        c.add(f"tied {seed}", "tied", [torch.randn(7, 4, generator=g), torch.randn(4, 4, generator=g)],
              lambda e, w: F.linear(F.linear(F.embedding(torch.tensor(ids), e), w.T), e), ids=ids, g=g)
        c.add(f"residual {seed}", "residual", [spiced(g, 5, 6), torch.randn(6, generator=g)],
              lambda x, gain: x + rms_norm(x, gain), nums=[EPS], g=g)
        for n, i, o in ((5, 6, 4), (1, 3, 1), (9, 17, 33)):
            x, w, b = torch.randn(n, i, generator=g), torch.randn(i, o, generator=g) * 0.5, torch.randn(o, generator=g)
            for const in ((), (0,)):  # with a constant input, as a model's first layer has, there is no dx
                c.add(f"linear {seed} {n} {i} {o} const {const}", "linear", [x, w, b],
                      lambda x, w, b: F.linear(x, w.T, b), ints=const, g=g, const=const)
                c.add(f"linear_nb {seed} {n} {i} {o} const {const}", "linear_nb", [x, w],
                      lambda x, w: F.linear(x, w.T), ints=const, g=g, const=const)


def first(x):
    """Channels last, [n, .., c], to PyTorch's [n, c, ..]."""
    return x.movedim(-1, 1)


def last(x):
    return x.movedim(1, -1)


# Six (image, group) blocks of 4 pixels x 2 channels, one edge class each.
GN_EDGE = {
    "A": [[NAN, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], [INF, 1.0, -1.0, 0.0, 2.0, -2.0, 0.5, 3.0],
          [-INF, 0.5, -INF, 2.0, -INF, -1.0, 1.0, 1.0], [-INF] * 8, [INF, INF, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
          [0.5, -0.5, 1.0, -1.0, 3.0, -3.0, 7.0, -7.0]],
    "B": [[3e18, -3e18, 1e18, 2e18, -1e18, 1.0, 0.5, -0.5], [1e-40, -1e-40, 1.5e-45, 0.0, -0.0, 1e-39, 1e-40, -1.5e-45],
          [-0.0] * 8, [89.0, -89.0, 104.0, -104.0, 1e6, -1e6, 20.0, -20.0], [1e-7, -1e-7, 20.0, -20.0, 0.5, -0.5, 0.1, -0.1],
          [0.5, -0.5, 1.0, -1.0, 3.0, -3.0, 7.0, -7.0]],
}


def norm(c):
    def group(groups):
        return lambda x, g, b: last(F.group_norm(first(x), groups, g, b, EPS))

    # Fewer than about 5 numbers in a mean leave a gradient that nearly cancels, where float32 PyTorch is itself
    # further than the tolerance from float64 (up to 99 times at 2 numbers, Blood 51).
    for seed in range(SEEDS):
        g = torch.Generator().manual_seed(200 + seed)

        def gain_bias(n):
            return [torch.randn(n, generator=g), torch.randn(n, generator=g)]

        for shp in ((5, 6), (1, 7), (3, 17)):
            x = spiced(g, *shp)
            c.add(f"layer_norm {seed} {shp}", "layer_norm", [x, *gain_bias(shp[1])],
                  lambda x, g, b: F.layer_norm(x, (shp[1],), g, b, EPS), nums=[EPS], g=g)
            c.add(f"rms_norm {seed} {shp}", "rms_norm", [x, torch.randn(shp[1], generator=g)], rms_norm, nums=[EPS], g=g)
        for shp, groups in (((2, 4, 6), 3), ((2, 5, 3), 3), ((2, 5, 3), 1), ((3, 5, 3, 8), 2), ((4, 6), 2), ((1, 7, 1), 1),
                            ((2, 9, 17), 17)):
            c.add(f"group_norm {seed} {shp} {groups}", "group_norm", [torch.randn(*shp, generator=g) * 2 + 1, *gain_bias(shp[-1])],
                  group(groups), ints=[groups], nums=[EPS], g=g)
        x = torch.randn(2, 5, 3, generator=g)
        c.add(f"instance_norm {seed}", "group_norm", [x, *gain_bias(3)],
              lambda x, g, b: last(F.instance_norm(first(x), weight=g, bias=b, eps=EPS)), ints=[3], nums=[EPS], g=g)
        for shp in ((5, 6), (2, 4, 3), (3, 2, 5, 17), (6, 1)):
            ch, momentum = shp[-1], (0.1, 0.01, 1.0)[seed % 3]
            mean, var = torch.randn(ch, generator=g), torch.rand(ch, generator=g) + 0.5
            for train in (1, 0):
                rm, rv = mean.clone(), var.clone()
                c.add(f"batch_norm {seed} {shp} train {train}", "batch_norm", [torch.randn(*shp, generator=g) * 2 + 1, *gain_bias(ch)],
                      lambda x, g, b: (last(F.batch_norm(first(x), rm, rv, g, b, bool(train), momentum, EPS)), [rm, rv]),
                      ints=[train], nums=[EPS, momentum, *mean.tolist(), *var.tolist()], g=g)
        for kind in "AB":
            x = torch.zeros(2, 4, 6)
            for at, vals in enumerate(GN_EDGE[kind]):
                x[at // 3, :, at % 3 * 2:at % 3 * 2 + 2] = torch.tensor(vals).reshape(4, 2)
            c.add(f"group_norm {seed} edges {kind}", "group_norm", [x, *gain_bias(6)], group(3), ints=[3], nums=[EPS], g=g)
            rows = torch.tensor(ROW_EDGE[kind])
            if kind == "B":
                rows[0] /= 1e20  # squares of 3e38 overflow; 3e18 is the largest class PyTorch keeps finite
            c.add(f"layer_norm {seed} edges {kind}", "layer_norm", [rows, *gain_bias(6)],
                  lambda x, g, b: F.layer_norm(x, (6,), g, b, EPS), nums=[EPS], g=g)
            c.add(f"rms_norm {seed} edges {kind}", "rms_norm", [rows, torch.randn(6, generator=g)], rms_norm, nums=[EPS], g=g)


def conv(c):
    # n, t, groups, in and out channels per group, kernel, pad, stride, dilation
    fixed1 = [(2, 5, 1, 2, 3, 3, 1, 1, 1), (1, 6, 1, 2, 3, 3, 1, 2, 1), (1, 7, 1, 2, 3, 3, 2, 1, 2),
              (2, 8, 2, 2, 3, 3, 1, 2, 2), (1, 9, 4, 1, 1, 7, 3, 1, 1), (1, 1, 1, 1, 1, 1, 0, 1, 1)]
    # n, t, groups, in and out channels per group, kernel, pad, stride, dilation, output padding
    fixed_t = [(2, 4, 1, 2, 3, 3, 0, 1, 1, 0), (2, 3, 2, 2, 3, 4, 2, 2, 1, 1), (1, 4, 3, 1, 1, 3, 1, 2, 1, 1),
               (1, 3, 1, 2, 1, 3, 1, 1, 3, 2), (1, 1, 1, 1, 2, 3, 1, 1, 1, 0), (2, 3, 2, 1, 2, 2, 1, 4, 2, 3),
               (1, 4, 1, 3, 2, 1, 0, 1, 1, 0)]
    # n, h, w, groups, in and out channels per group, kernel h and w, pad, stride, dilation
    fixed2 = [(1, 4, 4, 1, 2, 3, 3, 3, 1, 1, 1), (1, 7, 5, 1, 2, 3, 3, 3, 1, 2, 1), (1, 7, 6, 1, 2, 3, 3, 3, 1, 2, 1),
              (3, 9, 11, 1, 5, 17, 3, 3, 1, 1, 1), (2, 5, 5, 1, 1, 1, 5, 5, 0, 1, 1), (2, 3, 4, 1, 3, 2, 1, 1, 0, 1, 1)]
    for seed in range(SEEDS):
        g = torch.Generator().manual_seed(300 + seed)
        rng = np.random.default_rng(300 + seed)

        def pick(low, high):
            return int(rng.integers(low, high + 1))

        cases1, cases_t, cases2 = list(fixed1), list(fixed_t), list(fixed2)
        for _ in range(4):
            k, s, d, p = pick(1, 5), pick(1, 3), pick(1, 3), pick(0, 3)
            cases1.append((pick(1, 3), pick(max(1, d * (k - 1) + 1 - 2 * p), 14), pick(1, 3), pick(1, 3), pick(1, 3), k, p, s, d))
            p = min(p, d * (k - 1) // 2)
            cases_t.append((pick(1, 3), pick(1, 7), pick(1, 3), pick(1, 3), pick(1, 3), k, p, s, d, pick(0, max(s, d) - 1)))
            kh, kw, d, p = pick(1, 4), pick(1, 4), pick(1, 2), pick(0, 2)
            cases2.append((pick(1, 3), pick(max(1, d * (kh - 1) + 1 - 2 * p), 9), pick(max(1, d * (kw - 1) + 1 - 2 * p), 9),
                           pick(1, 2), pick(1, 3), pick(1, 3), kh, kw, p, pick(1, 3), d))
        for bias in (True, False):
            # Weights keep outputs near 1, as initialisation does. With larger ones the sums cancel so much that
            # float32 PyTorch is up to 5.7 tolerances from float64, and Blood is as far.
            def params(*shape):
                w = torch.randn(*shape, generator=g) / np.prod(shape[:-1]) ** 0.5
                return [w, torch.randn(shape[-1], generator=g)] if bias else [w]

            for n, t, gr, ci, co, k, p, s, d in cases1:
                c.add(f"conv1d {seed} n{n} t{t} g{gr} {ci}>{co} k{k} p{p} s{s} d{d} bias {bias}", "conv1d",
                      [torch.randn(n, t, gr * ci, generator=g), *params(k, ci, gr * co)],
                      lambda x, w, b=None: last(F.conv1d(first(x).contiguous(), w.permute(2, 1, 0).contiguous(), b, s, p, d, gr)), ints=[s, p, d, gr], g=g)
            for n, t, gr, ci, co, k, p, s, d, op in cases_t:
                x, w = torch.randn(n, t, gr * ci, generator=g), torch.randn(k, co, gr * ci, generator=g) / (k * ci) ** 0.5
                c.add(f"conv_transpose1d {seed} n{n} t{t} g{gr} {ci}>{co} k{k} p{p} s{s} d{d} o{op} bias {bias}", "conv_transpose1d",
                      [x, w, torch.randn(gr * co, generator=g)] if bias else [x, w],
                      lambda x, w, b=None: last(F.conv_transpose1d(first(x).contiguous(), w.permute(2, 1, 0).contiguous(), b, s, p, op, gr, d)),
                      ints=[s, p, d, gr, op], g=g)
            for n, h, w_, gr, ci, co, kh, kw, p, s, d in cases2:
                c.add(f"conv2d {seed} n{n} {h}x{w_} g{gr} {ci}>{co} k{kh}x{kw} p{p} s{s} d{d} bias {bias}", "conv2d",
                      [torch.randn(n, h, w_, gr * ci, generator=g), *params(kh, kw, ci, gr * co)],
                      lambda x, w, b=None: last(F.conv2d(first(x).contiguous(), w.permute(3, 2, 0, 1).contiguous(), b, s, p, d, gr)), ints=[s, p, d, gr], g=g)

        # The window matrix itself, against PyTorch's own unfold and fold: x's windows times w, and back.
        for n, h, w_, ci, co, k, p, s in ((2, 5, 4, 3, 2, 3, 1, 1), (1, 7, 6, 2, 5, 2, 0, 2)):
            def by_unfold(x, w):
                cells = F.unfold(first(x), k, padding=p, stride=s).reshape(n, ci, k, k, -1).permute(0, 4, 2, 3, 1)
                return (cells.reshape(n, -1, k * k * ci) @ w.reshape(-1, co)).reshape(n, (h + 2 * p - k) // s + 1, -1, co)

            c.add(f"conv2d {seed} by unfold k{k} p{p} s{s}", "conv2d", [torch.randn(n, h, w_, ci, generator=g), torch.randn(k, k, ci, co, generator=g) / k / ci ** 0.5],
                  by_unfold, ints=[s, p, 1, 1], g=g)

        def by_fold(x, w):
            cells = (x @ w.reshape(-1, 3).T).reshape(2, 4, 3, 1, 2).permute(0, 4, 2, 3, 1).reshape(2, 6, 4)
            return F.fold(cells, (7, 1), (3, 1), padding=(1, 0), stride=(2, 1))[..., 0].movedim(1, -1)

        c.add(f"conv_transpose1d {seed} by fold", "conv_transpose1d", [torch.randn(2, 4, 3, generator=g), torch.randn(3, 2, 3, generator=g)],
              by_fold, ints=[2, 1, 1, 1, 0], g=g)

        def pool(k, s):
            return lambda x: last(F.max_pool2d(first(x).contiguous(), k, s))

        for n, h, w_, ch, k, s in ((1, 4, 4, 2, 2, 2), (1, 5, 5, 2, 3, 2), (2, 4, 3, 1, 3, 1), (3, 7, 9, 5, 2, 3), (1, 1, 1, 1, 1, 1)):
            c.add(f"max_pool2d {seed} n{n} {h}x{w_}x{ch} k{k} s{s}", "max_pool2d", [torch.randn(n, h, w_, ch, generator=g)],
                  pool(k, s), ints=[k, s], g=g)
            # few distinct values: ties go to the first cell in reading order
            c.add(f"max_pool2d {seed} n{n} {h}x{w_}x{ch} k{k} s{s} ties", "max_pool2d",
                  [torch.randint(-1, 2, (n, h, w_, ch), generator=g).float()], pool(k, s), ints=[k, s], g=g)
        c.add(f"max_pool2d {seed} low", "max_pool2d", [torch.full((1, 2, 3, 1), -2e38)], pool(2, 1), ints=[2, 1], g=g)
        c.add(f"max_pool2d {seed} edges", "max_pool2d", [torch.tensor(EDGE).reshape(1, 5, 6, 1)], pool(2, 1), ints=[2, 1], g=g)
        c.add(f"max_pool2d {seed} -inf", "max_pool2d", [torch.full((1, 3, 3, 2), -INF)], pool(2, 1), ints=[2, 1], g=g)


def attention(q, k, v, b, t, h, kv, causal):
    hd = q.shape[-1] // h
    q = q.reshape(b, t, h, hd).transpose(1, 2)
    k = k.reshape(b, t, kv, hd).transpose(1, 2).repeat_interleave(h // kv, dim=1)
    v = v.reshape(b, t, kv, hd).transpose(1, 2).repeat_interleave(h // kv, dim=1)
    s = (q @ k.transpose(-1, -2)) * hd ** -0.5
    if causal:
        s = s.masked_fill(~torch.ones(t, t, dtype=torch.bool).tril(), -INF)
    return (s.softmax(-1) @ v).transpose(1, 2).reshape(b * t, h * hd)


def turn(x, pos, base):
    """Rotary positions on the last axis: pair (j, j + half) turns by pos * base^(-j / half)."""
    half = x.shape[-1] // 2
    ang = pos[:, None, None].float() * (1.0 / base ** (torch.arange(half).float() / half))
    a, b = x[..., :half], x[..., half:]
    return torch.cat((a * ang.cos() - b * ang.sin(), a * ang.sin() + b * ang.cos()), -1)


def attn(c):
    for seed in range(SEEDS):
        g = torch.Generator().manual_seed(400 + seed)
        for b, t, h, kv, hd in ((2, 4, 4, 2, 4), (1, 1, 1, 1, 1), (2, 7, 3, 3, 5), (1, 9, 6, 2, 3), (3, 5, 4, 1, 2)):
            for causal in (1, 0):
                c.add(f"attention {seed} b{b} t{t} h{h} kv{kv} hd{hd} causal {causal}", "attention",
                      [torch.randn(b * t, h * hd, generator=g), torch.randn(b * t, kv * hd, generator=g), torch.randn(b * t, kv * hd, generator=g)],
                      lambda q, k, v: attention(q, k, v, b, t, h, kv, causal), ints=[b, t, h, kv, causal], g=g)
        # very large scores: a one-hot softmax, and products that overflow
        q, k, v = torch.randn(8, 16, generator=g), torch.randn(8, 8, generator=g), torch.randn(8, 8, generator=g)
        q[1], v[4], q[6], k[6] = 1e20, 1e-40, -0.0, 0.0
        for causal in (1, 0):
            c.add(f"attention {seed} large, causal {causal}", "attention", [q, k, v],
                  lambda q, k, v: attention(q, k, v, 2, 4, 4, 2, causal), ints=[2, 4, 4, 2, causal], g=g)
        for b, t, h, hd in ((2, 4, 2, 4), (1, 9, 1, 2), (3, 5, 3, 6)):
            c.add(f"rope {seed} b{b} t{t} h{h} hd{hd}", "rope", [torch.randn(b * t, h * hd, generator=g)],
                  lambda x: turn(x.reshape(-1, h, hd), torch.arange(b * t) % t, 10000.0).reshape(b * t, h * hd),
                  ints=[b, t, h], nums=[10000.0], g=g)
        for b, th, tw, h, ys, xs in ((1, 2, 2, 1, 2, 2), (2, 3, 5, 2, 4, 4), (2, 4, 3, 3, 2, 6), (1, 3, 2, 1, 0, 4), (2, 5, 1, 2, 6, 0)):
            n = b * th * tw

            def grid(x):
                x, at = x.reshape(n, h, ys + xs), torch.arange(n) % (th * tw)
                return torch.cat((turn(x[..., :ys], at // tw, 100.0), turn(x[..., ys:], at % tw, 100.0)), -1).reshape(n, -1)

            c.add(f"rope_2d {seed} b{b} {th}x{tw} h{h} y{ys} x{xs}", "rope_2d", [torch.randn(n, h * (ys + xs), generator=g)],
                  grid, ints=[th, tw, h, ys], nums=[100.0], g=g)


def ada(c):
    for seed in range(SEEDS):
        g = torch.Generator().manual_seed(500 + seed)

        def rand(*shape):
            return torch.randn(*shape, generator=g)

        def lin(i, o):
            return [rand(i, o) * 0.5, rand(o)]

        # y = h + gate(c) * f(LayerNorm(h) * m(c) + shift(c)), c = silu(cond), one row of c per 3 tokens
        def block(cond, h, wg, bg, wm, bm, ws, bs, lg, lb, wf, bf):
            s = F.silu(cond)
            gate, m, sh = (F.linear(s, w.T, b).repeat_interleave(3, 0) for w, b in ((wg, bg), (wm, bm), (ws, bs)))
            return h + gate * F.linear(F.layer_norm(h, (4,), lg, lb, EPS) * m + sh, wf.T, bf)

        c.add(f"adaln {seed}", "adaln", [rand(2, 3), rand(6, 4), *lin(3, 4), *lin(3, 4), *lin(3, 4), rand(4), rand(4), *lin(4, 4)],
              block, ints=[3], nums=[EPS], g=g)

        def adain(style, x, wm, bm, ws, bs):
            m, sh = F.linear(style, wm.T, bm)[:, None], F.linear(style, ws.T, bs)[:, None]
            return last(F.instance_norm(first(x), eps=EPS)) * m + sh

        c.add(f"adain {seed}", "adain", [rand(2, 3), rand(2, 5, 4), *lin(3, 4), *lin(3, 4)], adain, nums=[EPS], g=g)

        # StyleTTS2's AdaIN1d as written: one Linear cut in two, (1 + gamma) * norm(x) + beta
        def adain1d(style, x, wm, bm, ws, bs):
            fc = F.linear(style, torch.cat((wm.T, ws.T)), torch.cat((bm - 1, bs)))
            gamma, beta = torch.chunk(fc.view(2, 8, 1), 2, dim=1)
            return last((1 + gamma) * torch.nn.InstanceNorm1d(4, affine=False)(first(x)) + beta)

        c.add(f"adain1d {seed}", "adain", [rand(2, 3), rand(2, 5, 4), *lin(3, 4), *lin(3, 4)], adain1d, nums=[EPS], g=g)


BINARY = {"add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div}


def tensor(c):
    for seed in range(SEEDS):
        g, r = torch.Generator().manual_seed(600 + seed), random.Random(seed)

        def rand(shape, away=False):
            t = torch.randn(tuple(shape), generator=g)
            return t.sign() * (t.abs() + 0.5) if away else t

        # BendTorch's sizes: 0 in one of 20 axes, 1 in one of 5, else 2 to 5
        def size(empty=True):
            u = r.random()
            return 0 if empty and u < 0.05 else 1 if u < 0.25 else r.randint(2, 5)

        def sizes(rank, empty=True):
            return [size(empty) for _ in range(rank)]

        def broadcastable(wide):
            a, b = ([1 if r.random() < 0.35 else n for n in wide[r.randint(0, len(wide)):]] for _ in "ab")
            return (a, b) if len(a) == len(wide) or len(b) == len(wide) else (wide[:len(wide) - len(a)] + a, b)

        def binary(a, b):
            for op, fn in BINARY.items():
                c.add(f"{op} {seed} {a} {b}", op, [rand(a), rand(b, away=op == "div")], fn, g=g)

        def reduce(s, k):
            for op in ("sum", "mean"):
                for keep in (0, 1):
                    c.add(f"{op} {seed} {s} axis {k} keep {keep}", f"{op}_axis", [rand(s)],
                          lambda x: getattr(x, op)(dim=k, keepdim=bool(keep)), ints=[k, keep], g=g)
                c.add(f"{op} {seed} {s}", op, [rand(s)], lambda x: getattr(x, op)(), g=g)

        def move(s, order):
            c.add(f"permute {seed} {s} {order}", "permute", [rand(s)], lambda x: x.permute(*order), ints=order, g=g, exact=True)

        def narrow(s, k, start, n):
            c.add(f"narrow {seed} {s} axis {k} from {start} take {n}", "narrow", [rand(s)], lambda x: x.narrow(k, start, n),
                  ints=[k, start, n], g=g, exact=True)

        def cat(shapes, k):
            c.add(f"cat {seed} {shapes} axis {k}", "cat", [rand(s) for s in shapes], lambda *x: torch.cat(x, k), ints=[k], g=g, exact=True)

        def matmul(a, b):
            c.add(f"matmul {seed} {a} {b}", "matmul", [rand(a), rand(b)], torch.matmul, g=g)

        for _ in range(6):
            binary(*broadcastable(sizes(r.randint(0, 4))))
            s = sizes(r.randint(1, 4))
            reduce(s, r.randrange(len(s)))
            s = sizes(r.randint(0, 4), empty=False)
            n = int(np.prod(s))
            d = r.choice([d for d in range(1, n + 1) if n % d == 0])
            for to in ([d, n // d], [n, 1, 1], [n]) + (([],) if n == 1 else ()):
                c.add(f"reshape {seed} {s} {to}", "reshape", [rand(s)], lambda x: x.reshape(to), ints=to, g=g, exact=True)
            s = sizes(r.randint(0, 4))
            c.add(f"flatten {seed} {s}", "flatten", [rand(s)], lambda x: x.reshape(-1), g=g, exact=True)
            s = sizes(r.randint(1, 4))
            move(s, r.sample(range(len(s)), len(s)))
            i, j = r.randrange(len(s)), r.randrange(len(s))
            c.add(f"swap_axes {seed} {s} {i} {j}", "swap_axes", [rand(s)], lambda x: x.transpose(i, j), ints=[i, j], g=g, exact=True)
            k = r.randrange(len(s))
            start = r.randint(0, s[k])
            narrow(s, k, start, r.randint(0, s[k] - start))
            cat([s[:k] + [size()] + s[k + 1:] for _ in range(r.randint(1, 4))], k)
            batch, n, k, m = sizes(r.randint(0, 2)), size(), size(), size()
            matmul(batch + [n, k], batch + [k, m])
        # wide enough for whole vector registers, blocks and leftovers
        for a, b in (([3, 19, 17], [19, 1]), ([33, 9], [9]), ([5, 1, 18], [7, 1]), ([], [3, 21]), ([40], [40]), ([2, 1, 9, 1], [3, 1, 11]), ([2, 2600], [2600]),
                     ([1500, 1], [2])):
            binary(a, b)
        for s, k in (([3, 19, 17], 0), ([3, 19, 17], 1), ([3, 19, 17], 2), ([1000], 0)):
            reduce(s, k)
        for s, order in (([19, 17], [1, 0]), ([3, 19, 17], [2, 0, 1]), ([9, 2, 11, 10], [0, 2, 1, 3]), ([9, 2, 11, 10], [3, 1, 2, 0]),
                         ([9, 2, 11, 10], [2, 3, 0, 1]), ([8, 16, 8], [2, 1, 0])):
            move(s, order)
        narrow([5, 19, 3], 1, 4, 13)
        cat([[2, 9, 3], [2, 17, 3], [2, 1, 3]], 1)
        for a, b in (([3, 17, 9], [3, 9, 33]), ([2, 3, 12, 20], [2, 3, 20, 5]), ([2, 1, 40], [2, 40, 1])):
            matmul(a, b)
    g = torch.Generator().manual_seed(700)
    # a long sum, and one number spread over a long tensor: a running float32 total is 1% off here
    x = torch.full((1000000,), 0.1)
    c.add("sum of a million", "sum", [x], torch.sum)
    c.add("one number over a million", "mul", [torch.tensor(1.0), x], torch.mul, dy=torch.full((1000000,), 0.1))
    # special values: every pair of them, and in sums
    e = torch.tensor(EDGE)
    for op, fn in BINARY.items():
        c.add(f"{op} edges", op, [e[:, None], e], fn, g=g)
        c.add(f"{op} edges, equal shapes", op, [e, e.flip(0)], fn, g=g, zeros=True)
        c.add(f"{op} signed zeros", op, [torch.tensor([[-0.0], [0.0]]), torch.tensor([1.0, -1.0, 2.0])], fn, g=g, zeros=op != "div")
    for op in ("sum", "mean"):
        c.add(f"{op} edges", f"{op}_axis", [torch.tensor(ROW_EDGE["A"])], lambda x: getattr(x, op)(1), ints=[1, 0], g=g)


GROUPS = {f.__name__: f for f in (act, shape, norm, conv, attn, ada, tensor)}


def main():
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False  # PyTorch 2.14.1's oneDNN path crashes on a padded kernel of 1
    args = sys.argv[1:]
    names = [a for a in args if a in GROUPS] or list(GROUPS)
    paths = [a for a in args if a not in GROUPS]
    failures = []
    with tempfile.TemporaryDirectory() as d:
        if paths:
            binary = os.path.abspath(paths[0])
        else:
            binary = f"{d}/layers_twin"
            subprocess.run(["blood", "build", "--release", "demos.layers_twin.main", "-o", binary], cwd=ROOT,
                           check=True, capture_output=True, text=True)
        for name in names:
            cases = Cases()
            GROUPS[name](cases)
            bad, summary = cases.run(binary, d)
            failures += bad
            print(f"{name}: {summary}")
    if failures:
        print(f"{len(failures)} failures")
        print("\n".join(failures[:40]))
        sys.exit(1)
    print("layers twin: PASS")


if __name__ == "__main__":
    main()
