"""
RQ1 CPU-scaling curve plots from the rq1_curve campaign data.

Reads one campaign directory (results/rq1_curve_<date>/) where each JSON file
encodes its configuration in the file name:

    cpu16_mem1g_20.json         -> 16-CPU quota, memory arm "1g"
    cpu2_mem8g_20.json          -> 2-CPU quota, memory-sweep arm "8g"
    oom_025cpu_256m.json        -> failure boundary (not plotted)

The unconstrained baseline scenarios were removed from the campaign design:
the 16-CPU point (the VM maximum) now serves as the reference point of the
ladder, and a dedicated memory sweep (16/8/4/2/1 GB at a fixed 2-CPU quota)
isolates the memory axis.

Produces:
    rq1_curve_latency.png     p50 line + p50-p95 band vs CPU quota (per arm)
    rq1_curve_throughput.png  throughput vs CPU quota (per arm)
    rq1_curve_overhead.png    infrastructure overhead (p50 - global floor)
    rq1_per_digit_heatmap.png per-digit mean latency for selected configs

The supplementary memory sweep is rendered separately by
scripts/plot_mem_sweep.py (kept out of the paper).

Usage:
    python scripts/plot_rq1_curve.py
    python scripts/plot_rq1_curve.py --campaign-dir results/rq1_curve_2026-10-04
    python scripts/plot_rq1_curve.py --output-dir results/figures
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})

ARM_COLORS = {"1g": "#4C72B0", "512m": "#DD8452"}
ARM_LABELS = {"1g": "1 GB", "512m": "512 MB"}
# x-axis categories, left to right; the ladder starts at the VM maximum (16)
X_ORDER = ["16", "12", "8", "4", "2", "0.5"]
X_LABELS = ["16", "12", "8", "4", "2", "0.5"]

HEATMAP_DEFAULT = [
    "cpu16_mem512m_20",
    "cpu12_mem512m_20",
    "cpu8_mem512m_20",
    "cpu4_mem512m_20",
    "cpu2_mem512m_20",
    "cpu05_mem512m_20",
]
HEATMAP_LABELS = [
    "16 CPU\n512 MB",
    "12 CPU\n512 MB",
    "8 CPU\n512 MB",
    "4 CPU\n512 MB",
    "2 CPU\n512 MB",
    "0.5 CPU\n512 MB",
]
HEATMAP_COLORS = ["#4C72B0", "#55A868", "#DD8452", "#C44E52", "#8172B2", "#937860"]
HEATMAP_LABEL_BY_STEM = dict(zip(HEATMAP_DEFAULT, HEATMAP_LABELS))

FMT = lambda v: f"{v:,.0f}".replace(",", "\u202f")


def pct(a, q):
    """numpy-style linear-interpolation percentile."""
    a = sorted(a)
    pos = (len(a) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(a) - 1)
    return a[lo] + (a[hi] - a[lo]) * (pos - lo)


def load_campaign(campaign_dir: Path) -> dict[str, dict]:
    """Return {(arm, x_key): data} for all benchmark JSONs in the campaign."""
    points = {}
    for f in sorted(campaign_dir.glob("*.json")):
        m = re.match(r"cpu(\d+)(\d?)_mem(\d+)g(\b|_)|cpu(\d+)(\d?)_mem(\d+)m(\b|_)", f.name)
        # Simpler two-pass parse: ladder arms (1g/512m) and memory-sweep arms
        m2 = re.match(r"cpu(\d+)(\d?)_mem(\d+)(g|m)(?:_20)?\.json", f.name)
        if not m2:
            continue  # e.g. oom_025cpu_256m.json, manifest.json or error stubs
        digits = (m2.group(1) or "") + (m2.group(2) or "")
        key = str(int(digits)) if digits != "05" else "0.5"
        arm = f"{m2.group(3)}{m2.group(4)}"
        with open(f) as fh:
            data = json.load(fh)
        if "raw_latencies_ms" not in data:
            print(f"  [WARN] {f.name} has no raw_latencies_ms — skipping")
            continue
        points[(arm, key)] = data
    return points


def _series(points, arm):
    xs, p50s, p95s, tps = [], [], [], []
    for key in X_ORDER:
        d = points.get((arm, key))
        if d is None:
            continue
        raw = d["raw_latencies_ms"]
        xs.append(X_ORDER.index(key))
        p50s.append(pct(raw, 50))
        p95s.append(pct(raw, 95))
        tps.append(d["throughput_req_per_sec"])
    return xs, p50s, p95s, tps


def plot_latency_curve(points, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for arm in ["1g", "512m"]:
        xs, p50s, p95s, _ = _series(points, arm)
        if not xs:
            continue
        plotted = True
        color = ARM_COLORS[arm]
        ax.fill_between(xs, p50s, p95s, color=color, alpha=0.15, linewidth=0)
        ax.plot(xs, p50s, "-o", color=color, label=f"p50 — {ARM_LABELS[arm]}", markersize=6)
        ax.plot(xs, p95s, "--s", color=color, alpha=0.65, label=f"p95 — {ARM_LABELS[arm]}", markersize=5)
    if not plotted:
        plt.close(fig)
        print("  [SKIP] latency curve — no data")
        return
    ax.set_yscale("log")
    ax.set_xticks(range(len(X_ORDER)))
    ax.set_xticklabels(X_LABELS)
    ax.set_xlabel("CPU cores")
    ax.set_ylabel("End-to-end latency (ms, log scale)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  saved → {out}")


def plot_throughput_curve(points, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for arm in ["1g", "512m"]:
        xs, _, _, tps = _series(points, arm)
        if not xs:
            continue
        plotted = True
        color = ARM_COLORS[arm]
        ax.plot(xs, tps, "-o", color=color, label=ARM_LABELS[arm], markersize=6)
    if not plotted:
        plt.close(fig)
        print("  [SKIP] throughput curve — no data")
        return
    ax.set_yscale("log")
    ax.set_xticks(range(len(X_ORDER)))
    ax.set_xticklabels(X_LABELS)
    ax.set_xlabel("CPU cores")
    ax.set_ylabel("Throughput (requests / second, log scale)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  saved → {out}")


def plot_overhead(points, out: Path) -> None:
    """Infrastructure overhead = p50 - global floor, one bar per config."""
    all_raw = [v["raw_latencies_ms"] for v in points.values()]
    if not all_raw:
        print("  [SKIP] overhead — no data")
        return
    floor = min(min(r) for r in all_raw)

    labels, overheads, colors = [], [], []
    for arm in ["1g", "512m"]:
        for key in X_ORDER:
            d = points.get((arm, key))
            if d is None:
                continue
            labels.append(f"{key}\n{ARM_LABELS[arm]}")
            overheads.append(pct(d["raw_latencies_ms"], 50) - floor)
            colors.append(ARM_COLORS[arm])

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(range(len(labels)), overheads, color=colors, alpha=0.82, width=0.6)
    for bar, val in zip(bars, overheads):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.02 + max(overheads) * 0.01,
                FMT(val), ha="center", va="bottom", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(max(overheads) * 0.0002, max(overheads) * 1.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Infrastructure overhead\n= p50 − floor (ms, log scale)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  saved → {out}   (floor = {FMT(floor)} ms)")


def plot_heatmap(campaign: Path, stems, labels, out: Path) -> None:
    matrix, cols = [], []
    for stem in stems:
        path = campaign / f"{stem}.json"
        if not path.exists():
            print(f"  [SKIP] heatmap column {stem} — file missing")
            continue
        with open(path) as fh:
            data = json.load(fh)
        per_digit = {r["digit"]: r["latency_ms"]["mean"] for r in data["per_digit"]}
        matrix.append([per_digit[d] for d in range(10)])
        cols.append(stem)

    mat = np.array(matrix).T  # rows=digits, cols=configs
    col_min, col_max = mat.min(axis=0, keepdims=True), mat.max(axis=0, keepdims=True)
    norm = (mat - col_min) / (col_max - col_min + 1e-9)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.grid(False)
    im = ax.imshow(norm, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    for row in range(10):
        for col in range(len(cols)):
            color = "white" if norm[row, col] > 0.6 else "black"
            ax.text(col, row, FMT(mat[row, col]), ha="center", va="center",
                    fontsize=8, color=color)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([HEATMAP_LABEL_BY_STEM.get(c, c) for c in cols], fontsize=9)
    ax.set_yticks(range(10))
    ax.set_yticklabels([f"Digit {d}" for d in range(10)])
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04, label="Relative latency (within config)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  saved → {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-dir", default=None,
                        help="Campaign directory (default: latest results/rq1_curve_*)")
    parser.add_argument("--output-dir", default="results/figures")
    parser.add_argument("--heatmap", default=",".join(HEATMAP_DEFAULT),
                        help="Comma-separated campaign JSON stems for the per-digit heatmap")
    args = parser.parse_args()

    results_root = Path("results")
    if args.campaign_dir:
        campaign = Path(args.campaign_dir)
    else:
        candidates = sorted(results_root.glob("rq1_curve_*"))
        if not candidates:
            raise SystemExit("No campaign directory found (results/rq1_curve_*)")
        campaign = candidates[-1]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Campaign : {campaign}")
    points = load_campaign(campaign)
    print(f"  {len(points)} data point(s) loaded\n")

    print("Rendering plots…")
    plot_latency_curve(points, out_dir / "rq1_curve_latency.png")
    plot_throughput_curve(points, out_dir / "rq1_curve_throughput.png")
    plot_overhead(points, out_dir / "rq1_curve_overhead.png")

    stems = [s.strip() for s in args.heatmap.split(",") if s.strip()]
    plot_heatmap(campaign, stems, [HEATMAP_LABEL_BY_STEM.get(s, s) for s in stems], out_dir / "rq1_per_digit_heatmap.png")

    print(f"\nDone. Figures saved to {out_dir}/")


if __name__ == "__main__":
    main()
