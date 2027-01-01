#!/usr/bin/env python3
"""Build the bloodTorch experiment manifest, result index and summary SVG.

Reads the saved outputs under results/, records the git commit, Blood version and
machine, writes:
  results/report.json   machine-readable manifest of every evidence file
  results/index.md      human-readable table with the command for each file
  results/summary.svg   one-page visual summary of the headline numbers
"""
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

EVIDENCE = [
    ("bendtorch_mnist_twin.txt", "python3 scripts/mnist_twin_compare.py",
     "BendTorch MNIST twin (4 optimizers, batch sizes, invalid args, full epoch)", "PASS"),
    ("bendtorch_tiny_twin.txt", "python3 scripts/tiny_twin_compare.py",
     "BendTorch two-layer Llama twin (grads, 20 AdamW steps vs f32/f64, generation, checkpoint)", "PASS"),
    ("flow2d_compare.txt", "python3 scripts/flow2d_compare.py 6000",
     "Bend-lab flow-2d twin vs PyTorch and Bend-lab record", "PASS"),
    ("classical_compare.txt", "python3 scripts/classical_compare.py",
     "Bend-lab classical tasks (cancer-knn, wine-pca, iris-mlp, wine-kmeans, cancer-naive-bayes, iris-crossval)", "PASS"),
    ("char_lm_compare.txt", "python3 scripts/char_lm_compare.py",
     "Generic 2-layer causal char transformer twin vs PyTorch", "PASS"),
    ("mlp_compare.txt", "python3 scripts/mlp_compare.py",
     "BendTorch 7-6-3 MLP and Linear(4 -> 2): optimizers, accumulation, clipping, schedules, resume vs PyTorch", "PASS"),
    ("layers_compare.txt", "python3 scripts/layers_compare.py",
     "Every layer outside the model twins: forward and all gradients vs PyTorch, 10 seeds", "PASS"),
    ("formats_compare.txt", "python3 scripts/formats_compare.py",
     "BF16, F16 and 8-bit weights, long sums and safetensors files vs PyTorch and exact sums", "PASS"),
    ("learn_compare.txt", "python3 scripts/learn_compare.py",
     "learn (metrics, preprocessing, folds, grid search, data files) and the DDIM step vs scikit-learn and NumPy", "PASS"),
    ("lab_compare.txt", "python3 scripts/lab_compare.py",
     "Bend-lab attention, iris logistic regression and heart naive Bayes vs NumPy and scikit-learn", "PASS"),
    ("lightning_iris.txt", "blood run --release demos.lightning_iris.main",
     "Lightning-style Iris fit: mini-batches, validation, early stopping and best checkpoint", "PASS"),
    ("diffusion_digits_compare.txt", "python3 scripts/diffusion_digits_compare.py",
     "Bend-lab diffusion-digits twin vs NumPy and Bend record", "PASS"),
    ("diffusion2d_compare.txt", "python3 scripts/diffusion2d_compare.py",
     "Bend-lab diffusion-2d (two moons DDPM + DDIM) twin vs NumPy and Bend record", "PASS"),
    ("periodic_compare.txt", "python3 scripts/periodic_compare.py",
     "Bend-lab periodic transformer twin vs PyTorch", "PASS"),
    ("looped_compare.txt", "python3 scripts/looped_compare.py --full",
     "Bend-lab looped transformer port: grads, 20 steps, 2000-step plain/looped + eval-all vs PyTorch", "PASS"),
    ("bench_compare.md", "python3 scripts/bench_compare.py",
     "Blood vs PyTorch/NumPy kernel benchmarks (fresh-process thread configs)", "measured"),
    ("mnist_compare.md", "python3 scripts/mnist_compare.py",
     "MNIST MLP config sweep: Blood parallel/sequential vs PyTorch 1t/default", "measured"),
    ("cuda_matmul.txt", "LD_LIBRARY_PATH=.deps/cuda/lib .../cuda_demo",
     "CUDA matmul demo: NVRTC kernels (scalar 64, double-buffered float4 64v) vs cuBLAS vs CPU", "measured"),
    ("cuda_streams.txt", "LD_LIBRARY_PATH=.deps/cuda/lib .../cuda_demo streams",
     "CUDA streams and async H2D/D2H copy bandwidth vs synchronous copies", "measured"),
    ("cuda_mnist_compare.txt", "python3 scripts/cuda_mnist_compare.py",
     "GPU MNIST MLP training (cuBLAS + NVRTC kernels) vs PyTorch GPU, CPU Blood and PyTorch CPU", "PASS"),
    ("torch_gpu_mnist.txt", "/home/adeerkhan/github/blood/.venv-cu130/bin/python scripts/torch_gpu_mnist.py --device cuda",
     "PyTorch cu130 GPU MNIST MLP baseline matching cuda_demo's setup", "MEASURED"),
    ("torch_gpu_matmul.txt", "/home/adeerkhan/github/blood/.venv-cu130/bin/python scripts/torch_gpu_matmul.py",
     "PyTorch cu130 GPU matmul baseline for the CUDA demo shapes", "MEASURED"),
    ("profile_mnist.txt", "PROF_DIR=/tmp/opencode/prof blood profile --release --lines demos.main -- --epochs 1 --bend-init --data data/bendtorch/mnist",
     "blood profile fallback (libprof.so) hot functions and static findings", "measured"),
    ("profile_alloc_mnist.txt", "PROF_DIR=/tmp/opencode/prof blood profile --release --alloc demos.main -- --epochs 1 --train-limit 64",
     "blood profile allocation hotspots after scratch-buffer reuse", "measured"),
    ("chunk_tuning.txt", "blood build --release bench.main -o /tmp/bench && /tmp/bench M K N CHUNK",
     "PoolTasks matmul chunk-size tuning across shapes", "measured"),
]

RED = "#dc1f3a"
SLATE = "#64748b"
BLUE = "#2563eb"
INK = "#111827"
MUTED = "#6b7280"
GREEN = "#15803d"
FONT = "system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def read(path):
    p = RESULTS / path
    return p.read_text() if p.exists() else ""


def parse_bench(text):
    rows = {}
    for line in text.splitlines():
        if not line.startswith("| ") or "---" in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 6:
            rows[cells[0]] = cells
    return rows


def parse_mnist_compare(text):
    rows = []
    for line in text.splitlines():
        if line.startswith("| ") and "---" not in line and not line.startswith("| Config"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) == 5:
                rows.append(cells)
    return rows


def first_number(pattern, text, default=0.0):
    m = re.search(pattern, text)
    return float(m.group(1)) if m else default


def main():
    os.chdir(ROOT)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True).stdout.strip()
    version = subprocess.run(["blood", "--version"], capture_output=True, text=True).stdout.strip()
    manifest = {
        "project": "bloodTorch",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git": {"commit": commit, "branch": branch},
        "blood": version,
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "cpus": os.cpu_count(),
        },
        "evidence": [],
    }
    md = ["# bloodTorch results index", "",
          f"Generated by `python3 scripts/report.py` at {manifest['generated_at']} "
          f"on commit `{commit}` ({branch}), {version}.", "",
          "| file | status | what | command |", "|---|---|---|---|"]
    for fname, cmd, what, expected in EVIDENCE:
        text = read(fname)
        exists = (RESULTS / fname).exists()
        tail = text.strip().splitlines()[-1] if text.strip() else ""
        failed = ("FAIL" in text and "PASS" not in text) or "FAILED:" in text
        status = "missing" if not exists else ("FAIL" if failed else expected.upper())
        manifest["evidence"].append({
            "file": fname, "exists": exists, "status": status, "what": what,
            "command": cmd, "last_line": tail,
        })
        md.append(f"| `{fname}` | {status} | {what} | `{cmd}` |")
    (RESULTS / "report.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (RESULTS / "index.md").write_text("\n".join(md) + "\n")

    # ---- summary.svg ----
    w, h = 860, 700
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">',
        f'<title>bloodTorch summary</title>',
        f'<rect width="{w}" height="{h}" rx="14" fill="#ffffff"/>',
        f'<text x="28" y="38" font-family="{FONT}" font-size="22" font-weight="700" fill="{INK}">bloodTorch — evidence summary</text>',
        f'<text x="28" y="60" font-family="{FONT}" font-size="12.5" fill="{MUTED}">commit {esc(commit)} · {esc(version)} · {esc(platform.machine())} · generated {esc(manifest["generated_at"][:19])}Z</text>',
    ]
    # Status grid
    y = 92
    parts.append(f'<text x="28" y="{y}" font-family="{FONT}" font-size="14" font-weight="700" fill="{INK}">Twins and suites</text>')
    y += 22
    for item in manifest["evidence"]:
        ok = item["status"] in ("PASS", "MEASURED")
        color = GREEN if ok else RED
        parts.append(f'<circle cx="36" cy="{y - 4}" r="5" fill="{color}"/>')
        parts.append(f'<text x="52" y="{y}" font-family="{FONT}" font-size="12.5" fill="{INK}">{esc(item["what"])}</text>')
        parts.append(f'<text x="{w - 28}" y="{y}" text-anchor="end" font-family="{FONT}" font-size="12" font-weight="700" fill="{color}">{esc(item["status"])}</text>')
        y += 21

    # MNIST headline bars (ms per epoch)
    mnist = parse_mnist_compare(read("mnist_compare.md"))
    y += 18
    parts.append(f'<text x="28" y="{y}" font-family="{FONT}" font-size="14" font-weight="700" fill="{INK}">MNIST MLP 784-128-10 — epoch ms by run (default config)</text>')
    y += 16
    default_rows = [r for r in mnist if r[0] == "default"]
    maxv = max([float(r[2]) for r in default_rows] + [1.0])
    for label, ms, acc in [(r[1], float(r[2]), r[3]) for r in default_rows]:
        bw = 560 * ms / maxv
        color = RED if label.startswith("Blood") else (SLATE if "1 thread" in label else BLUE)
        parts.append(f'<text x="188" y="{y + 16}" text-anchor="end" font-family="{FONT}" font-size="12.5" fill="{INK}">{esc(label)}</text>')
        parts.append(f'<rect x="196" y="{y}" width="560" height="22" rx="5" fill="#f3f4f6"/>')
        parts.append(f'<rect x="196" y="{y}" width="{bw:.1f}" height="22" rx="5" fill="{color}"/>')
        parts.append(f'<text x="{196 + bw + 8:.1f}" y="{y + 16}" font-family="{FONT}" font-size="12" font-weight="600" fill="{INK}">{ms:.0f} ms · {esc(acc)}</text>')
        y += 30

    # CUDA headline
    cuda_mnist = read("cuda_mnist_compare.txt")
    gpu_ms = first_number(r"gpu|Blood GPU.*?\| (\d+) \|", cuda_mnist, 0.0)
    cpu_ms = first_number(r"Blood CPU parallel.*?\| (\d+) \|", cuda_mnist, 0.0)
    y += 14
    parts.append(f'<text x="28" y="{y}" font-family="{FONT}" font-size="14" font-weight="700" fill="{INK}">GPU MNIST MLP training (1 epoch, 60k rows)</text>')
    y += 24
    for label, ms, color in [("Blood GPU (RTX 5060)", gpu_ms, RED), ("Blood CPU (28t PoolTasks)", cpu_ms, SLATE)]:
        bw = 560 * ms / max(cpu_ms, gpu_ms, 1.0)
        parts.append(f'<text x="188" y="{y + 16}" text-anchor="end" font-family="{FONT}" font-size="12.5" fill="{INK}">{esc(label)}</text>')
        parts.append(f'<rect x="196" y="{y}" width="560" height="22" rx="5" fill="#f3f4f6"/>')
        parts.append(f'<rect x="196" y="{y}" width="{bw:.1f}" height="22" rx="5" fill="{color}"/>')
        parts.append(f'<text x="{196 + bw + 8:.1f}" y="{y + 16}" font-family="{FONT}" font-size="12" font-weight="600" fill="{INK}">{ms:.0f} ms</text>')
        y += 30
    if y > h - 40:
        h = int(y + 30)
        parts[0] = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">'
        parts[1] = parts[1]
        parts[2] = f'<rect width="{w}" height="{h}" rx="14" fill="#ffffff"/>'
    parts.append("</svg>")
    (RESULTS / "summary.svg").write_text("\n".join(parts) + "\n")
    print(f"wrote results/report.json, results/index.md, results/summary.svg ({len(manifest['evidence'])} evidence files)")


if __name__ == "__main__":
    main()
