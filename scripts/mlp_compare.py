"""Every training feature on two small models, against PyTorch.

`demos/mlp_twin.blood` runs BendTorch's 7-6-3 ReLU classifier and its Linear(4 -> 2) regression from
weights and batches written here; PyTorch does the same from the same numbers. The cases follow
BendTorch's `reference/test_mlp.py`, `test_accum.py` and `test_cfg.py` (MIT, Copyright (c) 2026 Renan
Vinicius, commit afbe09d); clipping and the cosine schedule are extra.

  mlp      12 seeds: logits, loss, gradients (once and over two passes), then 3 steps of seven optimizers
  accum    8 seeds: 4 batches of 5 rows per step, 3 steps, seven optimizers; one batch must give the
           bits of a whole step, and four must match one step on all 20 rows
  clip     8 seeds: `clip_grad_norm_` with a limit that bites and one that does not
  config   learning-rate sweep, warm-up and a change in mid-run
  rates    warm-up and cosine against PyTorch's own schedulers
  resume   a checkpoint read by a new process gives the bits of an unbroken run, every optimizer

The tolerance is BendTorch's: |blood - torch| <= 1e-6 + 1e-5 |torch|, for every number.
Usage: scripts/mlp_compare.py [path of a built demos.mlp_twin.main]
"""
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["w1", "b1", "w2", "b2"]
WD = 0.1
# A moment within this many `f32` steps of the middle between two BF16 numbers is a tie: a gradient summed in
# another order can round it the other way, and that weight then goes its own way. BendTorch leaves the weights
# that ever met one out of the comparison, and so does this.
NEAR_TIE = 64


class AdamW16(torch.optim.Optimizer):
    """BendTorch's reference (`reference/test_mlp.py`): `AdamW`'s single-tensor step with each moment rounded to
    BF16 right after its update and read back rounded; the second one only with `both`."""

    def __init__(self, params, lr, both):
        super().__init__(params, dict(lr=lr))
        self.both = both

    def bf16(self, st, t):
        st["tie"] |= ((t.view(torch.int32) & 0xFFFF) - 0x8000).abs() < NEAR_TIE
        return t.to(torch.bfloat16).to(t.dtype)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                st, lr, g = self.state[p], group["lr"], p.grad
                if not st:
                    st.update(t=0, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p),
                              tie=torch.zeros_like(p, dtype=torch.bool))
                st["t"] += 1
                p.mul_(1 - lr * WD)
                st["exp_avg"] = self.bf16(st, st["exp_avg"].lerp(g, 1 - 0.9))
                v = st["exp_avg_sq"].mul(0.999).addcmul(g, g, value=1 - 0.999)
                st["exp_avg_sq"] = self.bf16(st, v) if self.both else v
                denom = st["exp_avg_sq"].sqrt().div((1 - 0.999 ** st["t"]) ** 0.5).add(1e-8)
                p.addcdiv_(st["exp_avg"], denom, value=-lr / (1 - 0.9 ** st["t"]))


OPTS = {
    "sgd": (0.1, lambda ps, lr: torch.optim.SGD(ps, lr=lr)),
    "momentum": (0.1, lambda ps, lr: torch.optim.SGD(ps, lr=lr, momentum=0.9)),
    "adam": (0.01, lambda ps, lr: torch.optim.Adam(ps, lr=lr)),
    "adam_l2": (0.01, lambda ps, lr: torch.optim.Adam(ps, lr=lr, weight_decay=WD)),
    "adamw": (0.01, lambda ps, lr: torch.optim.AdamW(ps, lr=lr, weight_decay=WD)),
    "adamw16m": (0.01, lambda ps, lr: AdamW16(ps, lr, False)),
    "adamw16mv": (0.01, lambda ps, lr: AdamW16(ps, lr, True)),
}


class Checker:
    def __init__(self):
        self.failures, self.worst, self.same, self.total, self.ties = [], 0.0, 0, 0, 0

    def close(self, name, got, want):
        g = np.asarray(got, dtype=np.float32).reshape(-1)
        w = np.asarray(want, dtype=np.float64).reshape(-1)
        if g.shape != w.shape:
            self.failures.append(f"{name}: {g.size} numbers, expected {w.size}")
            return
        err = np.abs(g.astype(np.float64) - w) / (1e-6 + 1e-5 * np.abs(w))
        worst = float(err.max())  # NaN when either side is, and NaN fails below
        if not worst <= 1.0:
            i = int(np.argmax(np.where(np.isnan(err), np.inf, err)))
            self.failures.append(f"{name}[{i}]: blood {g[i]!r}, torch {w[i]!r}")
            return
        self.worst = max(self.worst, worst)
        self.same += int((g.view(np.uint32) == w.astype(np.float32).view(np.uint32)).sum())
        self.total += g.size

    def bits(self, name, a, b):
        if bytes(a) != bytes(b):
            self.failures.append(f"{name}: not the same bits")

    def report(self, name, what):
        print(f"{name}: {what}: {self.total} numbers, {self.same} with PyTorch's bits, "
              f"worst {self.worst:.3f} of the tolerance")
        if self.ties:
            print(f"       {self.ties} weights left out: a moment of theirs was a tie between two BF16 numbers")
        self.worst, self.same, self.total, self.ties = 0.0, 0, 0, 0


def run(binary, *args):
    done = subprocess.run([binary, *map(str, args)], capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"mlp_twin {' '.join(map(str, args))} failed: {done.stderr.strip()}")
    got = {}
    for line in done.stdout.splitlines():
        name, *words = line.split()
        got.setdefault(name, []).extend(int(w) for w in words)
    return {k: np.array(v, dtype=np.uint32).view(np.float32) for k, v in got.items()}


def write(d, **arrays):
    """Weights are stored as Blood holds them, [in, out]; PyTorch's Linear is [out, in]."""
    for name, a in arrays.items():
        a = np.asarray(a)
        if name in ("w1", "w2"):
            a = a.T
        np.ascontiguousarray(a).astype(np.uint8 if name == "y" else "<f4").tofile(Path(d) / f"{name}.bin")


class Checkpoint:
    """Reads the layout described at `Trainer.to_bytes`, apart from Blood's own reader."""

    def __init__(self, path, opt_name=""):
        self.raw = raw = Path(path).read_bytes()
        assert raw[:4] == b"BTCK" and struct.unpack_from("<I", raw, 4)[0] == 1
        at, shapes = 16, []
        for _ in range(struct.unpack_from("<Q", raw, 8)[0]):
            rank = struct.unpack_from("<I", raw, at)[0]
            shapes.append(struct.unpack_from(f"<{rank}Q", raw, at + 4))
            at += 4 + 8 * rank
        self.steps = struct.unpack_from("<Q", raw, at)[0]
        at += 8
        n = sum(int(np.prod(s)) for s in shapes)
        # the weights, then each kind of moment
        kinds = {"adamw16m": ["<f4", "<u2", "<f4"], "adamw16mv": ["<f4", "<u2", "<u2"]}.get(
            opt_name, ["<f4"] * ((len(raw) - 4 - at) // (4 * n)))
        groups = []
        for kind in kinds:
            group = []
            for s in shapes:
                a = np.frombuffer(raw, kind, int(np.prod(s)), at).reshape(s)
                at += a.nbytes
                if kind == "<u2":  # BF16 is the top half of an f32
                    a = (a.astype(np.uint32) << 16).view(np.float32)
                group.append(a.T if a.ndim == 2 else a)
            groups.append(group)
        self.params, self.moments = groups[0], groups[1:]
        self.powers = struct.unpack_from("<2d", raw, at) if len(raw) - 4 - at == 16 else ()


def flat(ts):
    return torch.cat([t.detach().reshape(-1) for t in ts]).numpy()


def mlp(init):
    m = torch.nn.Sequential(torch.nn.Linear(7, 6), torch.nn.ReLU(), torch.nn.Linear(6, 3))
    with torch.no_grad():
        for p, v in zip(m.parameters(), init):
            p.copy_(v)
    return m


def random_case(d, seed, rows):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, 7, generator=g)
    y = torch.randint(0, 3, (rows,), generator=g)
    init = [torch.randn(6, 7, generator=g) * 0.5, torch.randn(6, generator=g) * 0.1,
            torch.randn(3, 6, generator=g) * 0.5, torch.randn(3, generator=g) * 0.1]
    if seed % 3 == 0:  # a row of zeros and one of negative inputs: ReLU's dead units and its corner
        x[0] = 0.0
        x[1] = -x[1].abs()
    write(d, x=x, y=y, **dict(zip(NAMES, init)))
    return x, y, init


def torch_steps(init, opt_name, batches, steps, clip=None):
    """`steps` optimizer steps, each on the mean of the batches' losses. Returns model, optimizer, losses, norms."""
    lr, make = OPTS[opt_name]
    m = mlp(init)
    opt = make(m.parameters(), lr)
    losses, norms = [], []
    for _ in range(steps):
        opt.zero_grad()
        for x, y in batches:
            loss = F.cross_entropy(m(x), y)
            (loss / len(batches)).backward()
            losses.append(loss.item())
        if clip is not None:
            norms.append(float(torch.nn.utils.clip_grad_norm_(m.parameters(), clip)))
        opt.step()
    return m, opt, losses, norms


def check_state(c, name, ck, m, opt):
    ps = list(m.parameters())
    keep = np.ones(sum(p.numel() for p in ps), dtype=bool)
    if isinstance(opt, AdamW16):
        keep = ~flat([opt.state[p]["tie"] for p in ps])
        c.ties += int((~keep).sum())
    c.close(f"{name} weights", np.concatenate([p.reshape(-1) for p in ck.params])[keep], flat(ps)[keep])
    keys = {0: [], 1: ["momentum_buffer"], 2: ["exp_avg", "exp_avg_sq"]}[len(ck.moments)]
    for key, got in zip(keys, ck.moments):
        a, b = np.concatenate([g.reshape(-1) for g in got])[keep], flat([opt.state[p][key] for p in ps])[keep]
        c.close(f"{name} {key}", a, b)
        if isinstance(opt, AdamW16) and (key == "exp_avg" or opt.both):
            c.bits(f"{name} {key} in BF16", a.tobytes(), b.tobytes())
    if ck.powers:
        for beta, got in zip((0.9, 0.999), ck.powers):
            if abs(got / beta ** ck.steps - 1) > 1e-14:
                c.failures.append(f"{name}: beta power {got!r}, expected {beta ** ck.steps!r}")


def train_args(opt_name, steps):
    return [f"opt={opt_name}", "lr=" + ",".join([str(OPTS[opt_name][0])] * steps), f"wd={WD}"]


def mlp_cases(c, binary, d):
    for seed in range(12):
        x, y, init = random_case(d, seed, 5)
        got = run(binary, "grads", d)
        m = mlp(init)
        xg = x.clone().requires_grad_()
        logits = m(xg)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        c.close(f"mlp {seed} logits", got["logits"], logits.detach())
        c.close(f"mlp {seed} loss", got["loss"], [loss.item()])
        c.close(f"mlp {seed} dx", got["dx"], xg.grad)
        for passes, tag in ((1, "grad"), (2, "acc")):
            if passes == 2:
                F.cross_entropy(m(x), y).backward()
            for name, p in zip(NAMES, m.parameters()):
                want = p.grad.T if name[0] == "w" else p.grad
                c.close(f"mlp {seed} {tag}.{name}", got[f"{tag}.{name}"], want)
        for opt_name in OPTS:
            path = f"{d}/{opt_name}.ck"
            got = run(binary, "train", d, *train_args(opt_name, 3), f"save={path}")
            m, opt, losses, _ = torch_steps(init, opt_name, [(x, y)], 3)
            c.close(f"mlp {seed} {opt_name} losses", got["loss"], losses)
            check_state(c, f"mlp {seed} {opt_name}", Checkpoint(path, opt_name), m, opt)
    c.report("mlp", "12 seeds, 7 optimizers")


def accum_cases(c, binary, d):
    k, b, largest = 4, 5, 0.0
    for seed in range(1000, 1008):
        x, y, init = random_case(d, seed, k * b)
        batches = [(x[i * b:(i + 1) * b], y[i * b:(i + 1) * b]) for i in range(k)]
        for opt_name in OPTS:
            name = f"accum {seed} {opt_name}"
            args = ["train", d, *train_args(opt_name, 3)]
            whole = run(binary, *args, f"save={d}/whole.ck")
            one = run(binary, *args, "parts=1", f"save={d}/one.ck")
            four = run(binary, *args, f"parts={k}", f"save={d}/four.ck")
            c.bits(f"{name}: one batch, losses", one["loss"].tobytes(), whole["loss"].tobytes())
            big, small = Checkpoint(f"{d}/whole.ck", opt_name), Checkpoint(f"{d}/four.ck", opt_name)
            c.bits(f"{name}: one batch, state", Path(f"{d}/one.ck").read_bytes(), big.raw)
            m, opt, losses, _ = torch_steps(init, opt_name, batches, 3)
            c.close(f"{name} losses", four["loss"], losses)
            check_state(c, name, small, m, opt)
            if small.steps != 3:
                c.failures.append(f"{name}: {small.steps} steps counted, expected 3")
            a, w = (np.concatenate([p.reshape(-1) for p in ck.params]) for ck in (small, big))
            c.close(f"{name}: four batches against all rows at once", a, w)
            c.close(f"{name}: mean of four losses", [four["loss"][:k].astype(np.float64).mean()], whole["loss"][:1])
            largest = max(largest, float(np.abs(a - w).max()))
    c.report("accum", "8 seeds, 4 batches of 5 rows, 7 optimizers")
    print(f"       four batches against one of 20 rows: largest weight difference {largest:.1e}")


def clip_cases(c, binary, d):
    clipped = 0
    for seed in range(2000, 2008):
        x, y, init = random_case(d, seed, 6)
        batches = [(x[:3], y[:3]), (x[3:], y[3:])]
        for opt_name in ("sgd", "adamw"):
            for limit in (0.25, 100.0):
                got = run(binary, "train", d, *train_args(opt_name, 3), "parts=2", f"clip={limit}", f"save={d}/clip.ck")
                m, opt, losses, norms = torch_steps(init, opt_name, batches, 3, clip=limit)
                name = f"clip {seed} {opt_name} {limit}"
                c.close(f"{name} norms", got["norm"], norms)
                c.close(f"{name} losses", got["loss"], losses)
                check_state(c, name, Checkpoint(f"{d}/clip.ck"), m, opt)
                clipped += sum(n > limit for n in norms)
    c.report("clip", f"8 seeds, SGD and AdamW, {clipped} of 96 steps clipped")
    if not 0 < clipped < 96:
        c.failures.append("clip: the cases must both clip and not clip")


def config_cases(c, binary, d):
    for old in Path(d).glob("*.bin"):
        old.unlink()
    w0 = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.05, 0.15, 0.25, 0.35]])
    b0, x, t = torch.tensor([0.0, 0.1]), torch.tensor([[0.5, 0.25, 1.0, 0.75]]), torch.tensor([[1.0, 0.0]])
    write(d, w1=w0, b1=b0, x=x, t=t)
    runs = {"sweep 0.1": [0.1] * 20, "sweep 0.01": [0.01] * 20, "sweep 0.001": [0.001] * 20,
            "warm-up": [0.002 * (k + 1) for k in range(5)] + [0.01] * 15,
            "change": [0.01] * 10 + [0.001] * 10, "ten": [0.01] * 10, "change after 5": [0.01] * 5 + [0.001] * 5}
    states = {}
    for name, rates in runs.items():
        got = run(binary, "train", d, "opt=adamw", "wd=0.01", "lr=" + ",".join(map(repr, rates)), f"save={d}/cfg.ck")
        lin = torch.nn.Linear(4, 2)
        with torch.no_grad():
            lin.weight.copy_(w0)
            lin.bias.copy_(b0)
        opt = torch.optim.AdamW(lin.parameters(), lr=rates[0], weight_decay=0.01)
        losses = []
        for rate in rates:
            opt.param_groups[0]["lr"] = rate
            opt.zero_grad()
            loss = F.mse_loss(lin(x), t)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        c.close(f"config {name} losses", got["loss"], losses)
        ck = Checkpoint(f"{d}/cfg.ck")
        check_state(c, f"config {name}", ck, lin, opt)
        states[name] = ck.raw
    if len(set(states.values())) != len(states):
        c.failures.append("config: two different plans gave the same run")
    # Five steps, a new process, five more; with the old rate and with a new one.
    args = ["train", d, "opt=adamw", "wd=0.01"]
    run(binary, *args, "lr=" + ",".join(["0.01"] * 5), f"save={d}/five.ck")
    for rate, same in (("0.01", "ten"), ("0.001", "change after 5")):
        run(binary, *args, "lr=" + ",".join([rate] * 5), f"load={d}/five.ck", f"save={d}/more.ck")
        c.bits(f"config: resumed at {rate}", Path(f"{d}/more.ck").read_bytes(), states[same])
    c.report("config", "Linear(4 -> 2), 7 learning-rate plans")


def rate_cases(c, binary, _d):
    for warmup, total, peak, floor in ((5, 25, 0.01, 0.001), (5, 60, 1e-3, 1e-4), (0, 40, 0.1, 0.0), (10, 200, 3e-4, 0.0)):
        got = run(binary, "rates", total + 1, warmup, total, peak, floor)["rates"]
        opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=peak)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total - warmup, eta_min=floor)
        sched = cosine
        if warmup:
            climb = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1 / warmup, total_iters=warmup - 1)
            sched = torch.optim.lr_scheduler.SequentialLR(opt, [climb, cosine], milestones=[warmup])
        want = []
        for _ in range(total + 1):
            want.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
        c.close(f"rates {warmup} {total}", got, want)
        rel = np.abs(got - np.array(want)) / np.maximum(np.array(want), 1e-12)
        if rel[:-1].max() > 1e-6:  # rates are far below 1, where the shared tolerance says little
            c.failures.append(f"rates {warmup} {total}: relative error {rel[:-1].max():.1e}")
    c.report("rates", "4 schedules against LinearLR and CosineAnnealingLR")


def resume_cases(c, binary, d):
    random_case(d, 3000, 6)
    for opt_name in OPTS:
        def go(steps, *more):
            return run(binary, "train", d, *train_args(opt_name, steps), "parts=2", *more)["loss"]
        straight = go(20, f"save={d}/straight.ck")
        first = go(12, f"save={d}/twelve.ck")
        rest = go(8, f"load={d}/twelve.ck", f"save={d}/resumed.ck")
        c.bits(f"resume {opt_name} losses", np.concatenate([first, rest]).tobytes(), straight.tobytes())
        c.bits(f"resume {opt_name} state", Path(f"{d}/resumed.ck").read_bytes(), Path(f"{d}/straight.ck").read_bytes())
    print("resume: 12 steps, a new process and 8 more give the bits of 20 straight, 7 optimizers")


def main():
    torch.set_num_threads(1)
    c = Checker()
    with tempfile.TemporaryDirectory() as d:
        if len(sys.argv) > 1:
            binary = os.path.abspath(sys.argv[1])
        else:
            binary = f"{d}/mlp_twin"
            subprocess.run(["blood", "build", "--release", "demos.mlp_twin.main", "-o", binary], cwd=ROOT,
                           check=True, capture_output=True, text=True)
        for cases in (mlp_cases, accum_cases, clip_cases, config_cases, rate_cases, resume_cases):
            cases(c, binary, d)
    if c.failures:
        print(f"{len(c.failures)} failures")
        print("\n".join(c.failures[:20]))
        sys.exit(1)
    print("mlp twin: PASS")


if __name__ == "__main__":
    main()
