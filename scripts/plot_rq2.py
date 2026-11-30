"""
RQ2 plots: K3d concurrent load and replica scaling behaviour.

All data sourced exclusively from results/rq2/k3d_concurrent.json.
Three scenarios:
  - 1 replica  / 1 client  (sequential baseline)
  - 1 replica  / 3 clients (queuing under concurrent load)
  - 3 replicas / 3 clients (replica scaling with concurrent load)

The latency distribution and the latency/throughput summary are saved as one
image per panel so each can be included as a separate subfigure (a), (b), (c)
in LaTeX.

Usage:
    python scripts/plot_rq2.py
    python scripts/plot_rq2.py --output-dir results/figures
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# ── shared style ───────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})

# Use thin space (U+202F) as thousands separator — comma is a decimal separator
# in many locales and would be misleading in an international thesis.
def _fmt(v, decimals=0) -> str:
    return f"{v:,.{decimals}f}".replace(",", "\u202f")

PALETTE = {
    "k3d_1r_1c": "#4C72B0",   # blue
    "k3d_1r_3c": "#DD8452",   # orange
    "k3d_3r_3c": "#55A868",   # green
}

LABELS = {
    "k3d_1r_1c": "1 replica\n1 client",
    "k3d_1r_3c": "1 replica\n3 clients",
    "k3d_3r_3c": "3 replicas\n3 clients",
}

# label → JSON "label" field
_JSON_LABELS = {
    "k3d_1r_1c": "1 replica / 1 client",
    "k3d_1r_3c": "1 replica / 3 clients",
    "k3d_3r_3c": "3 replicas / 3 clients",
}


# ── data loading ───────────────────────────────────────────────────────────────

def load_all(base: Path) -> dict[str, dict | None]:
    path = base / "results/rq2/k3d_concurrent.json"
    if not path.exists():
        print(f"  [MISSING] {path} — run scripts/run_concurrent_benchmark.py first")
        return {k: None for k in PALETTE}
    with open(path) as f:
        scenarios = json.load(f)
    by_label = {s["label"]: s for s in scenarios}
    return {k: by_label.get(v) for k, v in _JSON_LABELS.items()}


# ── Plot 1: latency distribution — one single-panel image per K3d scenario ─────

def plot_latency_distribution(data: dict, out: Path) -> None:
    keys      = ["k3d_1r_1c", "k3d_1r_3c", "k3d_3r_3c"]
    available = [(k, data[k]) for k in keys if data[k] is not None]
    if not available:
        print("  [SKIP] plot_latency_distribution — no data")
        return

    for key, scenario in available:
        values = scenario["raw_latencies_ms"]
        color  = PALETTE[key]
        label  = LABELS[key]

        fig, ax = plt.subplots(figsize=(5.5, 5))

        bp = ax.boxplot(
            [values],
            patch_artist=True,
            widths=0.45,
            medianprops=dict(color="white", linewidth=2.5),
            whiskerprops=dict(linewidth=1.4),
            capprops=dict(linewidth=1.4),
            flierprops=dict(marker="o", markersize=5, alpha=0.6,
                            markerfacecolor=color, markeredgecolor=color),
        )
        bp["boxes"][0].set_facecolor(color)
        bp["boxes"][0].set_alpha(0.82)

        lo, hi = min(values), max(values)
        stats = {
            "min": lo,
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)),
            "max": hi,
        }

        # spread annotation y-positions to avoid overlap
        padding   = (hi - lo) * 0.25
        ylim_range = (hi + padding * 2.5) - (lo - padding)
        min_gap   = ylim_range * 0.05
        label_y   = dict(stats)
        keys_asc  = sorted(label_y, key=label_y.__getitem__)
        for i in range(1, len(keys_asc)):
            if label_y[keys_asc[i]] - label_y[keys_asc[i - 1]] < min_gap:
                label_y[keys_asc[i]] = label_y[keys_asc[i - 1]] + min_gap
        for i in range(len(keys_asc) - 2, -1, -1):
            if label_y[keys_asc[i + 1]] - label_y[keys_asc[i]] < min_gap:
                label_y[keys_asc[i]] = label_y[keys_asc[i + 1]] - min_gap

        x_right = 1.32
        for name, val in stats.items():
            ax.annotate(
                f"{name} = {_fmt(val)} ms",
                xy=(1, val), xytext=(x_right, label_y[name]),
                fontsize=8, va="center", color="#333333",
                arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.8),
            )

        ax.set_ylim(lo - padding, hi + padding * 2.5)
        ax.set_xlim(0.5, 2.0)
        ax.set_xticks([1])
        ax.set_xticklabels([label], fontsize=11)
        ax.set_ylabel("End-to-end latency (ms)")
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: _fmt(v)))

        fig.tight_layout()
        path = out.with_name(f"{out.stem}_{key}{out.suffix}")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  saved → {path}")


# ── Plot 2: replica scaling — 1r/3c vs 3r/3c (clients held constant at 3) ─────

def plot_replica_scaling(data: dict, out: Path) -> None:
    needed = ["k3d_1r_3c", "k3d_3r_3c"]
    if any(data[k] is None for k in needed):
        print("  [SKIP] plot_replica_scaling — data missing")
        return

    labels      = [LABELS[k] for k in needed]
    colors      = [PALETTE[k] for k in needed]
    throughputs = [data[k]["throughput_req_per_sec"] for k in needed]
    p50s        = [float(np.percentile(data[k]["raw_latencies_ms"], 50)) for k in needed]

    fig, (ax_tp, ax_lat) = plt.subplots(1, 2, figsize=(10, 5))

    # throughput
    bars = ax_tp.bar(labels, throughputs, color=colors, alpha=0.82, width=0.45)
    for bar, val in zip(bars, throughputs):
        ax_tp.text(bar.get_x() + bar.get_width() / 2,
                   val + max(throughputs) * 0.015,
                   f"{val:.3f} req/s",
                   ha="center", va="bottom", fontsize=10)
    scale = throughputs[1] / throughputs[0] if throughputs[0] else float("nan")
    ax_tp.set_title(f"Throughput  (×{scale:.2f} with 3 replicas)", fontsize=11)
    ax_tp.set_ylabel("Requests / second")
    ax_tp.set_ylim(0, max(throughputs) * 1.2)

    # p50 latency
    bars2 = ax_lat.bar(labels, p50s, color=colors, alpha=0.82, width=0.45)
    for bar, val in zip(bars2, p50s):
        ax_lat.text(bar.get_x() + bar.get_width() / 2,
                    val + max(p50s) * 0.015,
                    f"{_fmt(val)} ms",
                    ha="center", va="bottom", fontsize=10)
    ax_lat.set_title("Median latency (p50)", fontsize=11)
    ax_lat.set_ylabel("Median latency (ms)")
    ax_lat.set_ylim(0, max(p50s) * 1.2)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  saved → {out}")


# ── Plot 3a: latency summary — p50/p99 grouped bars, all 3 scenarios ───────────

def plot_concurrent_scaling(data: dict, out: Path) -> None:
    keys      = ["k3d_1r_1c", "k3d_1r_3c", "k3d_3r_3c"]
    available = [k for k in keys if data[k] is not None]
    if not available:
        print("  [SKIP] plot_concurrent_scaling — no data")
        return

    labels      = [LABELS[k].replace("\n", " ") for k in available]
    p50s        = [float(np.percentile(data[k]["raw_latencies_ms"], 50)) for k in available]
    p99s        = [float(np.percentile(data[k]["raw_latencies_ms"], 99)) for k in available]
    throughputs = [data[k]["throughput_req_per_sec"]   for k in available]
    colors      = [PALETTE[k]                          for k in available]

    # latency summary (saved to its own image)
    fig, ax_lat = plt.subplots(figsize=(6, 5))

    x = np.arange(len(available))
    w = 0.35

    bars_p50 = ax_lat.bar(x - w / 2, p50s, w, label="p50", color=colors, alpha=0.82)
    bars_p99 = ax_lat.bar(x + w / 2, p99s, w, label="p99", color=colors, alpha=0.40,
                          edgecolor=colors, linewidth=1.2)
    for bar, val in zip(bars_p50, p50s):
        ax_lat.text(bar.get_x() + bar.get_width() / 2, val + max(p99s) * 0.01,
                    _fmt(val), ha="center", va="bottom", fontsize=8)
    for bar, val in zip(bars_p99, p99s):
        ax_lat.text(bar.get_x() + bar.get_width() / 2, val + max(p99s) * 0.01,
                    _fmt(val), ha="center", va="bottom", fontsize=8)
    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels(labels, fontsize=9)
    ax_lat.set_ylabel("Latency (ms)")
    ax_lat.set_ylim(0, max(p99s) * 1.18)
    ax_lat.legend(fontsize=9)

    fig.tight_layout()
    lat_path = out.with_name(f"{out.stem}_latency_summary{out.suffix}")
    fig.savefig(lat_path, dpi=150)
    plt.close(fig)
    print(f"  saved → {lat_path}")

    # throughput (saved to its own image)
    fig, ax_tp = plt.subplots(figsize=(6, 5))

    bars_tp = ax_tp.bar(labels, throughputs, color=colors, alpha=0.82, width=0.45)
    for bar, val in zip(bars_tp, throughputs):
        ax_tp.text(bar.get_x() + bar.get_width() / 2,
                   val + max(throughputs) * 0.015,
                   f"{val:.3f} req/s", ha="center", va="bottom", fontsize=9)
    ax_tp.set_ylabel("Throughput (requests / second)")
    ax_tp.set_ylim(0, max(throughputs) * 1.2)

    fig.tight_layout()
    tp_path = out.with_name(f"{out.stem}_throughput{out.suffix}")
    fig.savefig(tp_path, dpi=150)
    plt.close(fig)
    print(f"  saved → {tp_path}")


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/figures")
    parser.add_argument("--base-dir",   default=".")
    args = parser.parse_args()

    base    = Path(args.base_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading results…")
    data = load_all(base)
    present = sum(1 for v in data.values() if v is not None)
    missing = sum(1 for v in data.values() if v is None)
    print(f"  {present} scenario(s) loaded, {missing} missing\n")

    print("Rendering plots…")
    plot_latency_distribution(data, out_dir / "rq2_latency_distribution.png")
    plot_replica_scaling(     data, out_dir / "rq2_replica_scaling.png")
    plot_concurrent_scaling(  data, out_dir / "rq2_concurrent_scaling.png")

    print(f"\nDone. Figures saved to {out_dir}/")


if __name__ == "__main__":
    main()
