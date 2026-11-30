"""Analyse the interleaved memory sweep against the grouped one.

Purpose: decide whether the between-memory scatter seen in the grouped sweep
(one measurement per level, ~1.5 h apart) is a memory effect or a wall-clock /
session effect.

Logic:
  * Grouped     : each level measured ONCE, levels ~1.5 h apart (200 req/pt).
  * Interleaved : the same six levels revisited in two randomised laps
                  (80 req/pt), so each level is sampled at two very different
                  points in time, decorrelated from memory.

If the scatter were a memory effect, the level ordering would be stable across
laps and monotonic in the memory limit. If it were a slow host drift aligned
with the grouped order, interleaving would collapse it. This script reports both
signals plus a permutation test for the level (memory) effect controlling for
the run/phase.

Usage:
    python scripts/analyze_memsweep_interleaved.py \
        --interleaved-dir results/rq1_memsweep_interleaved_2026-10-14
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

LEVELS = ["512m", "1g", "2g", "4g", "8g", "16g"]
LABELS = {"512m": "512 MB", "1g": "1 GB", "2g": "2 GB",
          "4g": "4 GB", "8g": "8 GB", "16g": "16 GB"}
MEM_MIB = {"512m": 512, "1g": 1024, "2g": 2048, "4g": 4096, "8g": 8192, "16g": 16384}

GROUPED = [
    ("512m", "results/rq1_curve_2026-10-04/cpu2_mem512m_20.json"),
    ("1g", "results/rq1_curve_2026-10-04/cpu2_mem1g_20.json"),
    ("2g", "results/rq1_memsweep_2026-10-13/cpu2_mem2g_20.json"),
    ("4g", "results/rq1_memsweep_2026-10-13/cpu2_mem4g_20.json"),
    ("8g", "results/rq1_memsweep_2026-10-13/cpu2_mem8g_20.json"),
    ("16g", "results/rq1_memsweep_2026-10-13/cpu2_mem16g_20.json"),
]

FNAME = re.compile(r"lap(\d+)_\d+_cpu([\d.]+)_mem(\d+)([gm])_(\d+)\.json")


def pct(a, q):
    A = sorted(a)
    pos = (len(A) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(A) - 1)
    return A[lo] + (A[hi] - A[lo]) * (pos - lo)


def p50_of(path: Path):
    with open(path) as fh:
        d = json.load(fh)
    if "raw_latencies_ms" not in d:
        return None
    return pct(d["raw_latencies_ms"], 50)


def load_grouped():
    out = {}
    for key, rel in GROUPED:
        p = Path(rel)
        if p.exists():
            v = p50_of(p)
            if v:
                out[key] = v
    return out


def load_interleaved(directory: Path):
    laps: dict[int, dict[str, float]] = {}
    for f in sorted(directory.glob("*.json")):
        m = FNAME.match(f.name)
        if not m:
            continue
        lap = int(m.group(1))
        level = f"{m.group(3)}{m.group(4)}"
        v = p50_of(f)
        if v:
            laps.setdefault(lap, {})[level] = v
    return laps


def spread(d) -> float:
    vals = [v for v in d.values() if v]
    return max(vals) / min(vals) if len(vals) >= 2 else float("nan")


def rank_corr(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = pos
        return r
    rx, ry = rank(xs), rank(ys)
    n = len(xs)
    d2 = sum((rx[i] - ry[i]) ** 2 for i in range(n))
    return 1 - 6 * d2 / (n * (n * n - 1))


def permutation_level_test(mat, n_perm=20000, seed=0):
    """Permutation test on the level (memory) effect, controlling for run.

    mat: (levels x runs) array of log10(p50). Run means are removed, then the
    observed between-level variance of the residual row-means is compared with
    a null built by shuffling level labels independently within each run.
    """
    rng = np.random.default_rng(seed)
    resid = mat - mat.mean(axis=0, keepdims=True)
    obs = resid.mean(axis=1).var()

    null = np.empty(n_perm)
    for i in range(n_perm):
        perm = np.empty_like(resid)
        for c in range(resid.shape[1]):
            perm[:, c] = rng.permutation(resid[:, c])
        null[i] = perm.mean(axis=1).var()
    p = (np.count_nonzero(null >= obs) + 1) / (n_perm + 1)
    return obs, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interleaved-dir", default="results/rq1_memsweep_interleaved_2026-10-14")
    ap.add_argument("--output-dir", default="results/figures")
    args = ap.parse_args()

    laps = load_interleaved(Path(args.interleaved_dir))
    runs = {"grouped": load_grouped()}
    for k in sorted(laps):
        runs[f"lap{k}"] = laps[k]

    print("Memory-sweep comparison (all at fixed 2-CPU quota)\n")
    cols = [k for k in runs]
    header = f"{'level':>7} " + " ".join(f"{c:>9}" for c in cols)
    print(header)
    for key in LEVELS:
        row = f"{LABELS[key]:>7} "
        row += " ".join(f"{runs[c].get(key, float('nan')):9.0f}" for c in cols)
        print(row)

    print()
    for c in cols:
        print(f"{c:>9} between-level spread (max/min p50): {spread(runs[c]):.2f}x")

    if len(laps) >= 2:
        ks = sorted(laps)
        deltas = []
        for key in LEVELS:
            if all(key in laps[k] for k in ks):
                vals = [laps[k][key] for k in ks]
                deltas.append(max(vals) / min(vals))
        if deltas:
            print(f"\nsame-level lap-to-lap spread: {min(deltas):.2f}x - {max(deltas):.2f}x "
                  f"(mean {sum(deltas) / len(deltas):.2f}x)")

    # Cross-lap rank stability: if a memory effect existed, ordering would persist.
    if len(laps) >= 2:
        ks = sorted(laps)
        keys = [k for k in LEVELS if all(k in laps[l] for l in ks)]
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                rho = rank_corr([laps[ks[i]][k] for k in keys], [laps[ks[j]][k] for k in keys])
                print(f"order correlation {ks[i]} vs {ks[j]}: Spearman rho = {rho:+.2f}")

    # Monotonicity in memory size (a real memory effect should be monotonic).
    for c in cols:
        keys = [k for k in LEVELS if k in runs[c]]
        if len(keys) >= 3:
            rho = rank_corr([MEM_MIB[k] for k in keys], [runs[c][k] for k in keys])
            print(f"{c:>9} Spearman rho (memory size vs p50) = {rho:+.2f}")

    # Permutation test on the level effect, controlling for run.
    usable = [k for k in LEVELS if all(k in runs[c] for c in cols)]
    mat = np.array([[np.log10(runs[c][k]) for c in cols] for k in usable])
    obs, p = permutation_level_test(mat)
    print(f"\nlevel-effect permutation test (levels={usable}, runs={cols}):")
    print(f"  residual between-level variance = {obs:.5f}  (p = {p:.3f})")
    print("  -> p >= 0.05 means no evidence of a memory effect beyond run noise")

    # Figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = np.arange(len(LEVELS))
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        styles = {"grouped": ("#4C72B0", "-o"), "lap1": ("#DD8452", "-s"), "lap2": ("#55A868", "-^")}
        for c in cols:
            ys = [runs[c].get(k, np.nan) for k in LEVELS]
            color, marker = styles.get(c, ("#888888", "-o"))
            ax.plot(x, ys, marker, color=color, label=c, markersize=6)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[k] for k in LEVELS])
        ax.set_xlabel("Memory limit (swap disabled)")
        ax.set_ylabel("p50 end-to-end latency (ms) at fixed 2-CPU quota")
        ax.set_title("Memory-sweep p50: grouped vs interleaved laps", fontsize=11)
        ax.grid(alpha=0.35, linestyle="--")
        ax.legend(fontsize=9)
        fig.tight_layout()
        out = Path(args.output_dir) / "rq1_memsweep_interleaved.png"
        fig.savefig(out, dpi=150)
        print(f"\nfigure -> {out}")
    except Exception as e:  # noqa: BLE001
        print(f"(figure skipped: {e})")


if __name__ == "__main__":
    main()
