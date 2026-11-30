# Benchmark results — provenance guide

Every benchmark produces a JSON file with the full configuration block
(`config`), per-digit statistics, and raw per-request latencies
(`raw_latencies_ms`). This file documents where each result came from so any
figure or number can be traced back and re-derived.

## Environment (single host, all experiments)

- Laptop: Lenovo Yoga Pro 9 16IAH10 (Intel Core Ultra 9 285H, 64 GB RAM),
  Windows 11, plugged in.
- Docker Desktop with WSL2 backend. The WSL2 VM exposes **16 logical CPUs**
  and ~31 GB memory to Docker (`docker info` → NCPU=16) — this is what all
  containers see.
- Server image: `neuro-sim:latest` (see repo `Dockerfile`; CPU-only PyTorch,
  model `IncreasingInhibitionNetwork`, 400 neurons, 100 ms simulation window).
- Protocol: sequential benchmark client, 200 requests = 20 distinct MNIST
  images per digit class (RQ1); K3d concurrent scenarios as in
  `scripts/run_concurrent_benchmark.py` (RQ2).
- Percentile convention: linear interpolation (numpy default). Files produced
  before 2026-10-05 store a `latency_ms` summary block computed with an older
  floor-index method; those summary blocks disagree with the raw latencies and
  must not be quoted — recompute from `raw_latencies_ms` (as all plot scripts
  do). New files (2026-10-05 onwards) are internally consistent.

## Active data

| Path | What it is |
|---|---|
| `rq1_curve_2026-10-16/` | **RQ1 campaign c2**: 2 memory arms (1 GB vs 512 MB) × CPU quota ladder (16/12/8/4/2/0.5, 16 = VM maximum = reference point) + 0.25 CPU / 256 MB OOM boundary. 200 requests per point. |
| `rq1_curve_c3/` | **RQ1 campaign c3**: same ladder, 12/12 valid. |
| `rq1_curve_c4/` | **RQ1 campaign c4**: 10/12 valid (missing cpu05_mem1g, cpu2_mem512m; failed attempts archived as rejected*). Used only as the gap-fill source for `cpu05_mem512m` in the aggregate. |
| `rq1_curve_c5/` | **RQ1 campaign c5**: 11/12 valid. The in-directory `cpu05_mem512m_20.json` was a contaminated cold-start (57,597 ms p50) and is archived as `rejected4_`; the 16 CPU / 512 MB run contains two transient outlier requests (>3,000 ms) that the aggregate drops. |
| `aggregate_summary.json` | **Aggregated RQ1 results** over campaigns {c2, c3, c5} (0.5 CPU / 512 MB filled from c4). Produced by `scripts/aggregate_campaigns.py`; source of the paper's Section 4 table/figures. |
| `figures_aggregate/` | Paper figures regenerated from the aggregate by `scripts/plot_rq1_aggregate.py`. |
| `rq2/k3d_concurrent.json` | **Main RQ2 data**: K3d load-balancing scenarios (1r/1c, 1r/3c, 3r/3c). |

## Not included

Earlier and superseded campaigns (March and early October 2026), exploratory
runs, and figures not used in the paper are kept locally only and are not part
of this repository. The aggregate and the paper use only the campaigns listed
above.

## Reproducing

See `docs/reproducing.md` for the full walkthrough: build the image, run the
campaign, regenerate every figure. Campaign JSONs are copied between sessions
only when the host, image, and protocol are identical; the campaign
`manifest.json` records exactly which files were reused and when they were
measured.

The files listed under *Active data* are tracked in git. Other result files
kept in the working tree (rejected attempts, superseded campaigns, exploratory
figures) are intentionally not committed.
