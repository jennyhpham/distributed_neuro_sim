"""Generate an interleaved (time-decorrelated) memory-sweep config.

Motivation
----------
The grouped memory sweep measured each memory level exactly once, ~1.5 h apart
at the fixed 2-CPU quota, so the memory axis is confounded with wall-clock time:
a slowly varying host background load shifts each level's median by seconds.
This generator emits a config in which the six memory levels are visited in a
randomised order and repeated over several laps (each lap a different
permutation), so any drift is spread across all levels instead of mapping onto
the memory axis.

The request count per point is reduced (default 8 images/digit = 80 requests) so
that two full laps fit inside one overnight window at the 2-CPU quota. The
protocol is otherwise identical (fresh container per point, health check,
sequential client, swap disabled).

Usage:
    python scripts/make_interleaved_sweep_config.py
    python scripts/make_interleaved_sweep_config.py --laps 2 --n-runs 8 --seed 20261014
"""

import argparse
import random
from pathlib import Path

import yaml

LEVELS = [
    ("512m", "512 MB"),
    ("1g", "1 GB"),
    ("2g", "2 GB"),
    ("4g", "4 GB"),
    ("8g", "8 GB"),
    ("16g", "16 GB"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261014)
    ap.add_argument("--n-runs", type=int, default=8, help="images per digit (x10 requests)")
    ap.add_argument("--cpus", default="2", help="CPU quota held fixed across the sweep")
    ap.add_argument("--out", default="configs/rq1_memsweep_interleaved.yaml")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    scenarios, orders = [], []
    for lap in range(1, args.laps + 1):
        order = LEVELS[:]
        rng.shuffle(order)
        orders.append((lap, [k for k, _ in order]))
        for pos, (key, label) in enumerate(order, start=1):
            scenarios.append({
                "name": f"lap{lap}.{pos} {args.cpus} CPU / {label}",
                "output": f"lap{lap}_{pos:02d}_cpu{args.cpus}_mem{key}_{args.n_runs}.json",
                "docker": {"cpus": args.cpus, "memory": key, "memory_swap": key},
            })

    cfg = {"benchmark": {
        "image": "neuro-sim:latest",
        "port": 8000,
        "n_runs": args.n_runs,
        "timeout": 600,
        "data_dir": "/data/mnist",
        "output_dir": "results/rq1_memsweep_interleaved",
        "scenarios": scenarios,
    }}

    out = Path(args.out)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"wrote {out}: {len(scenarios)} scenarios "
          f"({args.laps} laps x {len(LEVELS)} levels, {args.n_runs * 10} requests each)")
    for lap, keys in orders:
        print(f"  lap{lap}: {' -> '.join(keys)}")


if __name__ == "__main__":
    main()
