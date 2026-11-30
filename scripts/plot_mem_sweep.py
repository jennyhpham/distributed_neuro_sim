"""
Memory-sweep diagram: SNN inference latency and throughput versus memory limit
at a fixed 2-CPU quota.

The memory sweep is a supplementary experiment and is intentionally *not* part
of the paper; this script only renders it for inspection.

Data sources (both use the identical 200-request sequential protocol, so their
points can be merged):
    results/rq1_memsweep_<date>/cpu2_mem{16g,8g,4g,2g}_20.json   (new sweep)
    results/rq1_curve_<date>/cpu2_mem{1g,512m}_20.json           (shared ladder)

Produces:
    results/figures/rq1_mem_sweep.png

Usage:
    python scripts/plot_mem_sweep.py
    python scripts/plot_mem_sweep.py --sweep-dir results/rq1_memsweep_2026-10-13 \
        --ladder-dir results/rq1_curve_2026-10-04 --output-dir results/figures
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

# (label, mem_key, memory limit in MiB, source)
POINTS = [
    ("512 MB", "cpu2_mem512m_20", 512, "ladder"),
    ("1 GB", "cpu2_mem1g_20", 1024, "ladder"),
    ("2 GB", "cpu2_mem2g_20", 2048, "sweep"),
    ("4 GB", "cpu2_mem4g_20", 4096, "sweep"),
    ("8 GB", "cpu2_mem8g_20", 8192, "sweep"),
    ("16 GB", "cpu2_mem16g_20", 16384, "sweep"),
]
COLOR = "#55A868"


def pct(a, q):
    """numpy-style linear-interpolation percentile."""
    a = sorted(a)
    pos = (len(a) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(a) - 1)
    return a[lo] + (a[hi] - a[lo]) * (pos - lo)


def load_point(base: Path, stem: str):
    with open(base / f"{stem}.json") as fh:
        d = json.load(fh)
    raw = d["raw_latencies_ms"]
    return pct(raw, 50), pct(raw, 95), d["throughput_req_per_sec"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-dir", default="results/rq1_memsweep_2026-10-13")
    ap.add_argument("--ladder-dir", default="results/rq1_curve_2026-10-04")
    ap.add_argument("--output-dir", default="results/figures")
    args = ap.parse_args()

    sweep, ladder = Path(args.sweep_dir), Path(args.ladder_dir)

    labels, p50s, p95s, tps, srcs = [], [], [], [], []
    for label, stem, _, src in POINTS:
        base = sweep if src == "sweep" else ladder
        if not (base / f"{stem}.json").exists():
            print(f"  [WARN] missing {base / (stem + '.json')} — skipping {label}")
            continue
        p50, p95, tp = load_point(base, stem)
        labels.append(label)
        p50s.append(p50)
        p95s.append(p95)
        tps.append(tp)
        srcs.append(src)

    if not p50s:
        raise SystemExit("No memory-sweep points found.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "rq1_mem_sweep.png"

    x = list(range(len(labels)))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    ax1.fill_between(x, p50s, p95s, color=COLOR, alpha=0.15, linewidth=0)
    ax1.plot(x, p50s, "-o", color=COLOR, label="p50", markersize=6)
    ax1.plot(x, p95s, "--s", color=COLOR, alpha=0.7, label="p95", markersize=5)
    ax1.axvline(-0.5, color="#C44E52", ls=":", lw=1.5)
    ax1.text(-0.7, (min(p50s) + max(p95s)) / 2,
             "workload footprint \u2248 0.4 GB (below 512 MB)",
             rotation=90, ha="center", va="center", fontsize=7.5, color="#C44E52")
    ax1.set_xlim(-1.15, len(labels) - 0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Memory limit (swap disabled)")
    ax1.set_ylabel("End-to-end latency (ms)")
    ax1.set_title("Latency at fixed 2-CPU quota", fontsize=11)
    ax1.legend(fontsize=9, loc="upper right")

    colors = ["#4C72B0" if s == "ladder" else COLOR for s in srcs]
    bars = ax2.bar(x, tps, color=colors, alpha=0.85, width=0.6)
    for b, v in zip(bars, tps):
        ax2.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center",
                 va="bottom", fontsize=8, color="#333333")
    ax2.set_ylim(0, max(tps) * 1.18)
    ax2.set_xlim(-1.15, len(labels) - 0.5)
    ax2.axvline(-0.5, color="#C44E52", ls=":", lw=1.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Memory limit (swap disabled)")
    ax2.set_ylabel("Throughput (requests / second)")
    ax2.set_title("Throughput at fixed 2-CPU quota", fontsize=11)

    from matplotlib.patches import Patch
    ax2.legend(handles=[Patch(color=COLOR, label="memory sweep"),
                        Patch(color="#4C72B0", label="shared ladder point")],
               fontsize=8, loc="upper left", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  saved → {out}")


if __name__ == "__main__":
    main()
