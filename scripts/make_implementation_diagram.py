"""Generate the implementation-overview diagram (figures/implementation_overview.png).

Pure-matplotlib reimplementation of the original block diagram so it can be
regenerated when the experimental design changes (no drawing-tool source file
is tracked in the repo).

Usage:
    python scripts/make_implementation_diagram.py [--output results/figures/implementation_overview.png]
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse

plt.rcParams.update({"font.family": "DejaVu Sans"})

C_TRAIN = "#8FAADC"   # SNN training (blue)
C_CONT = "#9DC3E6"    # container / orchestration (light blue)
C_ART = "#FBE5D6"     # build artifact (tan)
C_NOTE = "#FFF2CC"


def box(ax, x, y, w, h, title=None, fc="white", ec="#2E5A88",
        title_fc=None, title_h=0.055, title_fs=10.5, radius=0.012):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={radius}",
                                fc=fc, ec=ec, lw=1.2, zorder=2))
    if title:
        ax.add_patch(FancyBboxPatch((x, y + h - title_h), w, title_h,
                                    boxstyle="round,pad=0.004,rounding_size=0.008",
                                    fc=title_fc or ec, ec=ec, lw=1.2, zorder=3))
        ax.text(x + w / 2, y + h - title_h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color="black", zorder=4)


def inner_box(ax, x, y, w, h, text, fc="white", ec="#2E5A88", fs=9, lw=1.0, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.01",
                                fc=fc, ec=ec, lw=lw, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            zorder=4, linespacing=1.45, fontweight=weight)


def arrow(ax, xy_from, xy_to, lw=1.4, color="#333333", connectionstyle="arc3,rad=0", ls="-"):
    ax.add_patch(FancyArrowPatch(xy_from, xy_to, arrowstyle="-|>", mutation_scale=14,
                                 lw=lw, color=color, connectionstyle=connectionstyle,
                                 linestyle=ls, zorder=5))


def label(ax, x, y, text, fs=8.5, color="#333333", ha="center", weight=None):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=color,
            fontstyle="italic", fontweight=weight, zorder=6,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="results/figures/implementation_overview.png")
    args = ap.parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(13.5, 7.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 57)
    ax.axis("off")

    # ── outer host frame ────────────────────────────────────────────────────
    ax.add_patch(FancyBboxPatch((0.5, 0.5), 99, 55.5, boxstyle="round,pad=0.01,rounding_size=0.6",
                                fc="white", ec="#7F7F7F", lw=1.4, zorder=1))
    ax.text(50, 54.6, "Windows 11 + WSL2 + Docker Desktop  (16 logical CPUs exposed to containers)",
            ha="center", va="center", fontsize=12, fontweight="bold")

    # ── SNN training ────────────────────────────────────────────────────────
    box(ax, 2, 35, 21, 16.5, title="SNN Training", title_fc=C_TRAIN)
    inner_box(ax, 3.5, 41.5, 18, 7,
              "BindsNET simulator\nSTDP learning rule\nMNIST training data")
    ax.add_patch(Ellipse((12.5, 38.2), 14, 3.6, fc="#DAE3F3", ec="#2E5A88", lw=1.0, zorder=3))
    ax.text(12.5, 38.2, "Model weights (.pt)", ha="center", va="center", fontsize=9, zorder=4)

    # ── container image ─────────────────────────────────────────────────────
    box(ax, 27.5, 35, 21, 16.5, title="Container Image", title_fc=C_ART, ec="#8C5A28")
    inner_box(ax, 29, 36.5, 18, 12,
              "neuro-sim:latest\n\nApp code + dependencies\n+ model weights baked in\nFastAPI inference server",
              ec="#8C5A28")

    # ── virtual edge deployment ─────────────────────────────────────────────
    box(ax, 53, 22.5, 45.5, 29, title="Virtual Edge Deployment", title_fc=C_CONT)
    ax.text(75.75, 48.6,
            "Every container / pod runs the same FastAPI SNN inference server:\n"
            "image → Poisson encoding → SNN simulation → digit prediction",
            ha="center", va="center", fontsize=8.8, fontstyle="italic", zorder=4,
            bbox=dict(fc=C_NOTE, ec="#BF9000", boxstyle="round,pad=0.35", lw=0.9))

    # standalone docker (RQ1)
    box(ax, 54.5, 24, 20.5, 21.5, title="Standalone Docker (RQ1)", title_fc=C_CONT,
        title_fs=9.5, title_h=0.05)
    inner_box(ax, 55.7, 37.2, 18.1, 6.4,
              "CPU-quota ladder\n16 → 12 → 8 → 4 → 2 → 0.5 cores\n(two memory arms: 1 GB / 512 MB)",
              fs=8.0)
    inner_box(ax, 55.7, 29.3, 18.1, 6.6,
              "Memory sweep @ fixed 2 CPU\n16 → 8 → 4 → 2 → 1 GB\n(0.25 CPU / 256 MB → OOM boundary)",
              fs=8.0)
    ax.text(64.75, 25.9, "fresh container per scenario", ha="center", va="center",
            fontsize=8.3, fontstyle="italic", zorder=4)

    # K3d (RQ2)
    box(ax, 77.5, 24, 20, 21.5, title="K3d Cluster (RQ2)", title_fc=C_CONT,
        title_fs=9.5, title_h=0.05)
    inner_box(ax, 80.5, 40.6, 14, 3.0, "Load Balancer", fs=9)
    inner_box(ax, 80.5, 36.0, 14, 3.0, "Service", fs=9)
    inner_box(ax, 80.5, 31.4, 14, 3.0, "Pod replicas (1 → 3)", fs=9)
    inner_box(ax, 80.5, 26.8, 14, 3.0, "Health probes + Prometheus", fs=8.0)
    arrow(ax, (87.5, 40.6), (87.5, 39.1))
    arrow(ax, (87.5, 36.0), (87.5, 34.5))
    arrow(ax, (87.5, 31.4), (87.5, 29.9))

    # ── benchmarking & analysis ─────────────────────────────────────────────
    box(ax, 40, 2, 58.5, 13, title="Benchmarking & Analysis", title_fc="#BFBFBF")
    inner_box(ax, 42, 3.5, 24, 8,
              "Benchmark client\nSends MNIST test images\nto the inference endpoint\n(200 requests / scenario)",
              fs=9)
    inner_box(ax, 68.5, 3.5, 28.5, 8,
              "Results\nlatency percentiles | throughput | accuracy\n| spike counts | failure boundary", fs=9)
    arrow(ax, (66.2, 7.5), (68.3, 7.5))

    # ── arrows between panels ───────────────────────────────────────────────
    arrow(ax, (23.2, 43.5), (27.2, 43.5))
    label(ax, 25.2, 46.2, "docker build\n(weights baked in)", fs=8)
    arrow(ax, (48.7, 45.5), (52.7, 45.5))
    label(ax, 50.7, 48.4, "docker build", fs=8)
    arrow(ax, (48.7, 41.5), (52.7, 36.5), connectionstyle="arc3,rad=-0.15")
    label(ax, 51.0, 40.0, "docker run /\nk3d image import", fs=8)

    arrow(ax, (58, 22.4), (52, 15.6), connectionstyle="arc3,rad=0.15", ls="--", color="#555555")
    label(ax, 52.6, 18.8, "inference responses", fs=8.3)
    arrow(ax, (96.5, 15.7), (92, 23.8), connectionstyle="arc3,rad=-0.25", ls="--", color="#555555")
    label(ax, 97.3, 18.8, "POST /predict", fs=8.3)

    # ── legend ──────────────────────────────────────────────────────────────
    box(ax, 2, 6, 20, 14, title="Legend", title_fc="white", ec="#7F7F7F", title_fs=10)
    legend_items = [
        (C_TRAIN, "SNN training", "#2E5A88"),
        (C_CONT, "Container / orchestration", "#2E5A88"),
        (C_ART, "Build artifact", "#8C5A28"),
    ]
    for i, (fc, lab, ec) in enumerate(legend_items):
        yy = 15.0 - i * 3.2
        ax.add_patch(FancyBboxPatch((3.6, yy), 4.6, 2.2, boxstyle="round,pad=0.003,rounding_size=0.01",
                                    fc=fc, ec=ec, lw=1.0, zorder=3))
        ax.text(9.2, yy + 1.1, lab, ha="left", va="center", fontsize=9, zorder=4)

    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"saved → {out}")


if __name__ == "__main__":
    main()
