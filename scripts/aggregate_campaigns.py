"""
Aggregate the three chosen RQ1 curve campaigns into one summary.

Run set (agreed 2026-11-19):
    c2 = results/rq1_curve_2026-10-16   12/12 valid
    c3 = results/rq1_curve_c3           12/12 valid
    c5 = results/rq1_curve_c5           11/12 valid (cpu05_mem512m contaminated)

Documented adjustments:
    1. 0.5 CPU / 512 MB is not measured in c5 (cold-start contamination;
       archived as rejected4_). The cell is filled with c4
       (results/rq1_curve_c4, CV 0.045 - the least-variable independent
       source). Disclosed in the paper's table caption.
    2. c5's 16 CPU / 512 MB run contains two outlier requests
       (3,301 ms and 3,580 ms vs p50 1,137 ms). Requests above
       OUTLIER_THRESHOLD_MS are dropped from that cell (2 of 200);
       the p50 is unaffected (1,135 -> 1,137 ms).

Aggregate = simple mean per config of per-campaign statistics
(percentiles recomputed from raw_latencies_ms with linear interpolation,
matching scripts/plot_rq1_curve.py). CV is the mean of the per-run
intra-run CVs. Throughput is the mean of the recorded throughput fields.

Output: results/aggregate_summary.json (values + full provenance).

Usage:
    python scripts/aggregate_campaigns.py
"""

import json
import statistics
from pathlib import Path

RESULTS = Path("results")
OUT = RESULTS / "aggregate_summary.json"

CONFIGS = [
    ("cpu16", "mem1g"), ("cpu16", "mem512m"),
    ("cpu12", "mem1g"), ("cpu12", "mem512m"),
    ("cpu8", "mem1g"), ("cpu8", "mem512m"),
    ("cpu4", "mem1g"), ("cpu4", "mem512m"),
    ("cpu2", "mem1g"), ("cpu2", "mem512m"),
    ("cpu05", "mem1g"), ("cpu05", "mem512m"),
]

CAMPAIGNS = {
    "c2": "rq1_curve_2026-10-16",
    "c3": "rq1_curve_c3",
    "c4": "rq1_curve_c4",
    "c5": "rq1_curve_c5",
}
BASE_RUNS = ["c2", "c3", "c5"]

# cell -> list of campaigns whose values are averaged (overrides BASE_RUNS)
CELL_OVERRIDES = {
    ("cpu05", "mem512m"): ["c2", "c3", "c4"],  # c5 contaminated (rejected4_)
}

# (campaign, cpu, mem) -> drop raw requests above this threshold (ms)
OUTLIER_FILTERS = {
    ("c5", "cpu16", "mem512m"): 3000.0,  # 2 transient outliers (3,301 / 3,580 ms)
}


def pct(values, q):
    """numpy-style linear-interpolation percentile."""
    values = sorted(values)
    pos = (len(values) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def load_cell(campaign, cpu, mem):
    path = RESULTS / CAMPAIGNS[campaign] / f"{cpu}_{mem}_20.json"
    if not path.exists():
        return None
    with open(path) as fh:
        data = json.load(fh)
    raw = list(data["raw_latencies_ms"])
    dropped = 0
    threshold = OUTLIER_FILTERS.get((campaign, cpu, mem))
    if threshold is not None:
        kept = [x for x in raw if x < threshold]
        dropped = len(raw) - len(kept)
        if dropped:
            print(f"  [filter] {campaign} {cpu}_{mem}: dropped {dropped} "
                  f"outlier request(s) above {threshold:.0f} ms")
        raw = kept
    return {
        "data": data,
        "raw": raw,
        "p50": pct(raw, 50),
        "p95": pct(raw, 95),
        "p99": pct(raw, 99),
        "min": min(raw),
        "max": max(raw),
        "cv": statistics.pstdev(raw) / statistics.mean(raw),
        "throughput": data["throughput_req_per_sec"],
        "acc_prop": data["accuracy"]["proportion_weighting"],
        "acc_all": data["accuracy"]["all_activity"],
        "per_digit": {
            row["digit"]: {
                "mean_latency": row["latency_ms"]["mean"],
                "accuracy_proportion": row["accuracy_proportion"],
                "accuracy_all_activity": row["accuracy_all_activity"],
            }
            for row in data["per_digit"]
        },
        "dropped_requests": dropped,
    }


def main():
    print("Aggregating campaigns:", ", ".join(BASE_RUNS))
    summary = {
        "description": "RQ1 curve aggregate over three campaigns "
                       "(simple mean of per-campaign statistics)",
        "campaigns": {
            name: {"dir": d, "role": "base" if name in BASE_RUNS else "gap-fill"}
            for name, d in CAMPAIGNS.items()
        },
        "base_runs": BASE_RUNS,
        "cell_overrides": {f"{cpu}/{mem}": runs
                           for (cpu, mem), runs in CELL_OVERRIDES.items()},
        "outlier_filters": {f"{c}/{cpu}/{mem}": thr
                            for (c, cpu, mem), thr in OUTLIER_FILTERS.items()},
        "configs": {},
    }

    for cpu, mem in CONFIGS:
        runs = CELL_OVERRIDES.get((cpu, mem), BASE_RUNS)
        cells = []
        for campaign in runs:
            cell = load_cell(campaign, cpu, mem)
            if cell is None:
                raise SystemExit(f"Missing cell: {campaign} {cpu}_{mem}")
            cells.append((campaign, cell))

        def mean(field):
            return statistics.mean(c[field] for _, c in cells)

        per_digit = []
        for digit in range(10):
            per_digit.append({
                "digit": digit,
                "mean_latency": statistics.mean(
                    c["per_digit"][digit]["mean_latency"] for _, c in cells),
                "accuracy_proportion": statistics.mean(
                    c["per_digit"][digit]["accuracy_proportion"] for _, c in cells),
                "accuracy_all_activity": statistics.mean(
                    c["per_digit"][digit]["accuracy_all_activity"] for _, c in cells),
            })

        summary["configs"][f"{cpu}/{mem}"] = {
            "p50": mean("p50"),
            "p95": mean("p95"),
            "p99": mean("p99"),
            "max": max(c["max"] for _, c in cells),
            "min": min(c["min"] for _, c in cells),
            "cv": mean("cv"),
            "throughput": mean("throughput"),
            "accuracy_prop": mean("acc_prop"),
            "accuracy_all": mean("acc_all"),
            "per_digit": per_digit,
            "runs": [c for c, _ in cells],
            "dropped_requests": {c: cell["dropped_requests"]
                                 for c, cell in cells if cell["dropped_requests"]},
        }
        print(f"  {cpu}/{mem:8s} p50={summary['configs'][f'{cpu}/{mem}']['p50']:8.0f}"
              f"  runs={runs}")

    floors = [v["p50"] for v in summary["configs"].values()]
    summary["floor_p50"] = min(floors)
    summary["worst_over_floor"] = max(floors) / min(floors)
    raw_mins = [v["min"] for v in summary["configs"].values()]
    summary["floor_raw_min"] = min(raw_mins)

    with open(OUT, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nfloor (min p50)        = {summary['floor_p50']:.0f} ms")
    print(f"worst / floor          = {summary['worst_over_floor']:.2f}x")
    print(f"overhead floor (raw)   = {summary['floor_raw_min']:.0f} ms")
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
