#!/usr/bin/env python3
"""Check bloodTorch's MNIST twin against BendTorch's PyTorch twin."""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REF_LINE = re.compile(r"epoch 1 train_loss=(\S+) test_correct=(\d+)/10000")


def run(cmd, env=None):
    return subprocess.run(cmd, capture_output=True, text=True, check=True, env=env).stdout


def main():
    root = Path(__file__).resolve().parent.parent
    os.chdir(root)
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    with tempfile.TemporaryDirectory() as tmp:
        binary = str(Path(tmp) / "mnist_twin")
        run(["blood", "build", "--release", "demos.mnist_twin.main", "-o", binary], env)
        b = run([binary, "--epochs", "1", "--batches", "600", "--lr", "0.1"], env)
        r = run([sys.executable, "reference/mnist_ref.py", "1", "0", "sgd", "0.1"], env)
    bl = float(re.search(r"train_loss=(\S+)", b).group(1))
    bh = int(re.search(r"test_correct=(\d+)", b).group(1))
    m = REF_LINE.search(r)
    rl, rh = float(m.group(1)), int(m.group(2))
    err = abs(bl - rl) / (1e-6 + 1e-5 * abs(rl))
    ok = err <= 1.0 and bh == rh
    print(f"mnist twin: blood loss {bl:.8f} hits {bh}/10000 | torch loss {rl:.8f} hits {rh}/10000")
    print(f"mnist twin: loss error {err:.3f} of tolerance; hits {'match' if bh == rh else 'DIFFER'}; {'PASS' if ok else 'FAIL'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
