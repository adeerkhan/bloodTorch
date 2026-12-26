#!/usr/bin/env python3
"""Generate the README SVG charts from the recorded benchmark results.

Numbers are the paired runs in `results/mnist_compare.md` and
`results/bench_compare.md`. Re-run the comparison scripts and update the data
dicts here when the machine or kernels change.
"""
from pathlib import Path

OUT = Path("docs/assets")

RED = "#dc1f3a"
RED_SOFT = "#f87171"
SLATE = "#64748b"
BLUE = "#2563eb"
INK = "#111827"
MUTED = "#6b7280"
GRID = "#e5e7eb"
FONT = "system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def horizontal_bars(path, title, subtitle, rows, unit, max_hint):
    """rows: [(label, value, color)]"""
    w, left, right, top, row_h, gap = 760, 190, 90, 78, 34, 14
    h = top + len(rows) * (row_h + gap) + 34
    maxv = max(max_hint, max(v for _, v, _ in rows))
    plot_w = w - left - right
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">',
        f'<title>{esc(title)}</title>',
        f'<rect width="{w}" height="{h}" rx="14" fill="#ffffff"/>',
        f'<text x="28" y="34" font-family="{FONT}" font-size="20" font-weight="700" fill="{INK}">{esc(title)}</text>',
        f'<text x="28" y="56" font-family="{FONT}" font-size="12.5" fill="{MUTED}">{esc(subtitle)}</text>',
    ]
    for i, (label, value, color) in enumerate(rows):
        y = top + i * (row_h + gap)
        bw = plot_w * value / maxv
        parts.append(f'<text x="{left - 12}" y="{y + row_h / 2 + 5}" text-anchor="end" font-family="{FONT}" font-size="13.5" fill="{INK}">{esc(label)}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{plot_w}" height="{row_h}" rx="6" fill="#f3f4f6"/>')
        parts.append(f'<rect x="{left}" y="{y}" width="{bw:.1f}" height="{row_h}" rx="6" fill="{color}"/>')
        parts.append(f'<text x="{left + bw + 8:.1f}" y="{y + row_h / 2 + 5}" font-family="{FONT}" font-size="13" font-weight="600" fill="{INK}">{value:.0f} {unit}</text>')
    # x axis ticks
    base_y = top + len(rows) * (row_h + gap)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = left + plot_w * frac
        parts.append(f'<line x1="{x:.1f}" y1="{base_y - 4}" x2="{x:.1f}" y2="{base_y + 4}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{base_y + 18}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{MUTED}">{maxv * frac:.0f}</text>')
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts) + "\n")


def grouped_bars(path, title, subtitle, labels, series, unit, y_max):
    """series: [(name, color, [values])]"""
    w, h = 760, 360
    left, right, top, bottom = 62, 24, 86, 66
    plot_w, plot_h = w - left - right, h - top - bottom
    n_groups = len(labels)
    n_series = len(series)
    group_w = plot_w / n_groups
    bar_w = min(34, (group_w - 18) / n_series)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">',
        f'<title>{esc(title)}</title>',
        f'<rect width="{w}" height="{h}" rx="14" fill="#ffffff"/>',
        f'<text x="28" y="34" font-family="{FONT}" font-size="20" font-weight="700" fill="{INK}">{esc(title)}</text>',
        f'<text x="28" y="56" font-family="{FONT}" font-size="12.5" fill="{MUTED}">{esc(subtitle)}</text>',
    ]
    # y grid
    for k in range(0, 5):
        val = y_max * k / 4
        y = top + plot_h - plot_h * k / 4
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w - right}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">{val:.0f}</text>')
    for gi, label in enumerate(labels):
        gx = left + gi * group_w
        group_center = gx + group_w / 2
        total_bars_w = n_series * bar_w + (n_series - 1) * 6
        start_x = group_center - total_bars_w / 2
        for si, (name, color, values) in enumerate(series):
            v = values[gi]
            bh = plot_h * v / y_max
            x = start_x + si * (bar_w + 6)
            y = top + plot_h - bh
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{color}"/>')
            parts.append(f'<text x="{x + bar_w / 2:.1f}" y="{y - 5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="600" fill="{INK}">{v:.0f}</text>')
        parts.append(f'<text x="{group_center:.1f}" y="{top + plot_h + 24}" text-anchor="middle" font-family="{FONT}" font-size="12.5" fill="{INK}">{esc(label)}</text>')
    # legend
    lx = left
    ly = h - 18
    for name, color, _ in series:
        parts.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{lx + 18}" y="{ly}" font-family="{FONT}" font-size="12" fill="{INK}">{esc(name)}</text>')
        lx += 26 + len(name) * 7.2
    parts.append(f'<text x="{w - right}" y="{ly}" text-anchor="end" font-family="{FONT}" font-size="11" fill="{MUTED}">{esc(unit)}</text>')
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts) + "\n")


def parse_table(text, header_prefix):
    rows = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("|") and header_prefix in line:
            # next line is the separator
            for l in lines[i + 2:]:
                if not l.startswith("|"):
                    break
                cells = [c.strip() for c in l.strip().strip("|").split("|")]
                rows.append(cells)
            break
    return rows


def first_num(cell):
    return float(cell.split()[0])


def paren_num(cell):
    # "0.191 (67.1)" -> 67.1
    inside = cell.split("(")[1].split(")")[0]
    return float(inside)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mnist_text = (Path("results") / "mnist_compare.md").read_text()
    mrows = parse_table(mnist_text, "| Config |")
    default = [r for r in mrows if r[0] == "default"]
    want_order = ["PyTorch default", "Blood parallel", "Blood sequential", "PyTorch 1 thread"]
    chosen = []
    for label in want_order:
        for r in default:
            if r[1] == label:
                chosen.append((label, first_num(r[2]), RED if label.startswith("Blood") else (SLATE if "1 thread" in label else BLUE)))
    horizontal_bars(
        OUT / "mnist.svg",
        "MNIST MLP 784-128-10 — average epoch time",
        "batch 64, Adam lr 1e-3, 60k train / 10k test, 2 epochs; lower is better. From results/mnist_compare.md.",
        chosen,
        "ms",
        1.0,
    )

    bench_text = (Path("results") / "bench_compare.md").read_text()
    brows = parse_table(bench_text, "| Shape | Blood 1t")
    shapes = [r[0].replace("512x512x512", "512³").replace("1024x1024x1024", "1024³") for r in brows]
    blood1 = [paren_num(r[1]) for r in brows]
    torch1 = [paren_num(r[3]) for r in brows]
    bloodp = [paren_num(r[2]) for r in brows]
    torchp = [paren_num(r[4]) for r in brows]
    grouped_bars(
        OUT / "matmul.svg",
        "Matmul throughput, single thread",
        "GFLOP/s, higher is better; from results/bench_compare.md.",
        shapes,
        [
            ("Blood 1t", RED, blood1),
            ("PyTorch 1t", SLATE, torch1),
        ],
        "GFLOP/s",
        max(max(blood1), max(torch1)) * 1.35,
    )
    grouped_bars(
        OUT / "threaded.svg",
        "Matmul throughput, all threads",
        "GFLOP/s with Blood PoolTasks (28t) vs PyTorch default (20t); from results/bench_compare.md.",
        shapes,
        [
            ("Blood PoolTasks", RED, bloodp),
            ("PyTorch default", BLUE, torchp),
        ],
        "GFLOP/s",
        max(max(bloodp), max(torchp)) * 1.35,
    )
    print("wrote docs/assets/mnist.svg, matmul.svg, threaded.svg from results/")


if __name__ == "__main__":
    main()
