"""
RQ1 curve plots from the AGGREGATE of the three benchmark campaigns.

Reads results/aggregate_summary.json (produced by
scripts/aggregate_campaigns.py), which averages per-campaign statistics
over the agreed run set {c2, c3, c5} (0.5 CPU / 512 MB filled from c4;
see that script's docstring for the provenance rules).

Produces (same structure as the per-campaign plot_rq1_curve.py):
    rq1_curve_latency.png     p50 line + p50-p95 band vs CPU quota (per arm)
    rq1_curve_throughput.png  throughput vs CPU quota (per arm)
    rq1_curve_overhead.png    infrastructure overhead (p50 - global floor)
    rq1_per_digit_heatmap.png per-digit mean latency (aggregated)

Usage:
    python scripts/plot_rq1_aggregate.py
    python scripts/plot_rq1_aggregate.py --summary results/aggregate_summary.json
    python scripts/plot_rq1_aggregate.py --output-dir ../iop_paper/figures/new
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})

ARM_COLORS = {"mem1g": "#4C72B0", "mem512m": "#DD8452"}
ARM_LABELS = {"mem1g": "1 GB", "mem512m": "512 MB"}
# x-axis categories, left to right; the ladder starts at the VM maximum (16)
X_ORDER = ["cpu16", "cpu12", "cpu8", "cpu4", "cpu2", "cpu05"]
X_LABELS = ["16", "12", "8", "4", "2", "0.5"]

HEATMAP_ARMS = "mem512m"  # heatmap shows the 512 MB arm, as in the paper
HEATMAP_CPU = ["cpu16", "cpu12", "cpu8", "cpu4", "cpu2", "cpu05"]
HEATMAP_LABELS = [
    "16 CPU\n512 MB",
    "12 CPU\n512 MB",
    "8 CPU\n512 MB",
    "4 CPU\n512 MB",
    "2 CPU\n512 MB",
    "0.5 CPU\n512 MB",
]

FMT = lambda v: f"{v:,.0f}".replace(",", "\u202f")


def arm_of(key: str) -> str:
    return key.split("/")[1]


def cpu_of(key: str) -> str:
    return key.split("/")[0]


def _series(summary, arm):
    xs, p50s, p95s, tps = [], [], [], []
    for cpu in X_ORDER:
        d = summary["configs"].get(f"{cpu}/{arm}")
        if d is None:
            continue
        xs.append(X_ORDER.index(cpu))
        p50s.append(d["p50"])
        p95s.append(d["p95"])
        tps.append(d["throughput"])
    return xs, p50s, p95s, tps


def plot_latency_curve(summary, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for arm in ["mem1g", "mem512m"]:
        xs, p50s, p95s, _ = _series(summary, arm)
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


def plot_throughput_curve(summary, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for arm in ["mem1g", "mem512m"]:
        xs, _, _, tps = _series(summary, arm)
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


def plot_overhead(summary, out: Path) -> None:
    """Infrastructure overhead = p50 - global raw minimum, one bar per config."""
    floor = summary["floor_raw_min"]

    labels, overheads, colors = [], [], []
    for arm in ["mem1g", "mem512m"]:
        for cpu in X_ORDER:
            d = summary["configs"].get(f"{cpu}/{arm}")
            if d is None:
                continue
            labels.append(f"{X_LABELS[X_ORDER.index(cpu)]}\n{ARM_LABELS[arm]}")
            overheads.append(d["p50"] - floor)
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


def plot_heatmap(summary, out: Path) -> None:
    import numpy as np

    cols = []
    matrix = []
    for cpu, label in zip(HEATMAP_CPU, HEATMAP_LABELS):
        d = summary["configs"].get(f"{cpu}/{HEATMAP_ARMS}")
        if d is None:
            print(f"  [SKIP] heatmap column {cpu} — no aggregate data")
            continue
        matrix.append([row["mean_latency"] for row in d["per_digit"]])
        cols.append(label)

    mat = np.array(matrix).T  # rows=digits, cols=configs
    col_min, col_max = mat.min(axis=0, keepdims=True), mat.max(axis=0, keepdims=True)
    norm = (mat - col_min) / (col_max - col_min + 1e-9)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.grid(False)
    im = ax.imshow(norm, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    for row in range(mat.shape[0]):
        for col in range(mat.shape[1]):
            color = "white" if norm[row, col] > 0.6 else "black"
            ax.text(col, row, FMT(mat[row, col]), ha="center", va="center",
                    fontsize=8, color=color)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=9)
    ax.set_yticks(range(10))
    ax.set_yticklabels([f"Digit {d}" for d in range(10)])
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04, label="Relative latency (within config)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  saved → {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="results/aggregate_summary.json")
    parser.add_argument("--output-dir", default="results/figures")
    args = parser.parse_args()

    with open(args.summary) as fh:
        summary = json.load(fh)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Summary   : {args.summary}")
    print(f"Base runs : {', '.join(summary['base_runs'])}")
    print(f"Floor     : {summary['floor_p50']:.0f} ms "
          f"({summary['worst_over_floor']:.1f}x)\n")

    print("Rendering plots…")
    plot_latency_curve(summary, out_dir / "rq1_curve_latency.png")
    plot_throughput_curve(summary, out_dir / "rq1_curve_throughput.png")
    plot_overhead(summary, out_dir / "rq1_curve_overhead.png")
    plot_heatmap(summary, out_dir / "rq1_per_digit_heatmap.png")

    print(f"\nDone. Figures saved to {out_dir}/")


if __name__ == "__main__":
    main()
