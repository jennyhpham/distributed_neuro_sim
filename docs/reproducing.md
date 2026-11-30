# Reproducing the benchmarks

Everything in this repository runs inside Docker. You need **Docker only** —
no local Python, torch, or BindsNET installation. Total disk needed: ~7 GB
(image) + a few hundred MB of results.

> **Environment note.** All published results were produced on one laptop
> (Windows 11 + Docker Desktop/WSL2, VM with 16 logical CPUs and ~31 GB RAM).
> Docker CPU limits are *time quotas* (`--cpus=N` = N cores' worth of compute
> time; visible cores never change). Absolute latencies vary between sessions
> on a shared host — only compare runs from the same campaign.

---

## 0. Prerequisites

```bash
git lfs install && git lfs pull   # fetches models/increasing_inhibition_network_400.pt
```

---

## 1. Build the images

```bash
# inference server + benchmark client (CPU-only PyTorch, ~3 GB)
docker build -t neuro-sim:latest .

# campaign orchestrator (Docker CLI + Python, needed only for the full campaign)
docker build -f docker/orchestrator.Dockerfile -t bench-orchestrator:latest .
```

`neuro-sim:latest` contains the FastAPI inference server **and** everything
the benchmark client needs (torch, torchvision, requests), so it doubles as
the client image.

---

## 2. Run the RQ1 CPU-scaling campaign

`configs/rq1_curve.yaml` defines the full design: two memory arms
(**1 GB** vs **512 MB**) × CPU quotas **16 → 12 → 8 → 4 → 2 → 0.5**
(16 = the VM maximum, i.e. the ladder has no separate unconstrained
"baseline" — the 16-CPU point serves as the reference), a **memory sweep**
of **16 → 8 → 4 → 2 → 1 GB at a fixed 2-CPU quota** (isolates the memory
axis), and the **0.25 CPU / 256 MB** OOM failure boundary. Each point =
200 requests (20 distinct MNIST images per digit).

Run it (PowerShell on Windows):

```powershell
$REPO = "C:\path\to\distributed_neuro_sim"   # absolute repo path

docker run -d --name rq1-campaign `
  -v /var/run/docker.sock:/var/run/docker.sock `
  -v "${REPO}:/work" -w /work `
  bench-orchestrator:latest `
  python scripts/run_benchmarks.py `
    --config configs/rq1_curve.yaml `
    --client-image neuro-sim:latest `
    --host-repo-dir "$REPO" `
    --output-dir results/rq1_curve_2026-10-04 `
    --skip-existing
```

(Linux/macOS: same command with `bash` line endings and `$REPO`.)

What happens per scenario:

1. the orchestrator starts a fresh server container with the scenario's
   `--cpus`/`--memory` limits (no swap; `--memory-swap` = `--memory`),
2. waits for `/health` (up to 60 s; the model load takes ~10–40 s),
3. starts a **client container** (`--client-image`) on the same bridge network
   that sends the 200 requests and writes the JSON to the mounted repository,
4. removes the server container.

### Expected wall time per point (200 sequential requests)

| CPU quota | ≈ latency/request | ≈ wall time |
|---|---|---|
| 16 / 12 | 1–2 s | 4–6 min |
| 8 | ~3 s | ~10 min |
| 4 | ~8 s | ~28 min |
| 2 | ~14 s | ~50 min |
| 0.5 | ~70 s | **~4 h** |
| 0.25 / 256 MB | — | OOM in seconds |

The 2-CPU memory-sweep points (16/8/4/2 GB) each take ~50 min on top of the
ladder. Full campaign: **~8 h**. Keep the machine awake (Windows sleep freezes
the WSL2 VM mid-run).

### Monitoring and resuming

```powershell
docker logs --tail 30 rq1-campaign     # progress (one summary per digit)
ls results\rq1_curve_2026-10-04        # completed points

# after an interruption, simply rerun the same command —
# --skip-existing resumes where it left off
```

Failure handling is automatic: a server container that dies before becoming
healthy is recorded as `{"error": "oom_killed"}` or `startup_timeout` in the
scenario's JSON file and the campaign moves on (that is how the 0.25 CPU OOM
point is captured).

### Faster subset runs

`--only` selects scenarios by substring of their output file name:

```powershell
# just the two 0.5-CPU points
python scripts/run_benchmarks.py --config configs/rq1_curve.yaml `
  --client-image neuro-sim:latest --host-repo-dir "$REPO" `
  --output-dir results/rq1_curve_2026-10-04 --skip-existing --only cpu05
```

---

## 3. Single-scenario runs (manual)

Against a running server, from any machine that can reach it:

```bash
docker run --rm -p 8000:8000 --cpus="0.5" --memory="512m" --memory-swap="512m" \
  neuro-sim:latest    # server

# client (same bridge network — resolve the server IP first)
docker inspect <server-id> --format '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}'
docker run --rm --entrypoint python \
  -v "$REPO:/work" -e URL=http://<ip>:8000 \
  -e OUT=/work/results/my_point.json \
  neuro-sim:latest /work/scripts/bench_client_entrypoint.py
```

Or in a devcontainer (package installed via `pip install -e .`) simply use the
`neuro-sim-bench` CLI described in the README.

---

## 4. RQ2 — K3d concurrent load

Requires `k3d` + `kubectl` on the host. Full walkthrough (cluster setup,
image import, manifests, the three scenarios) is in
`docs/k3d-concurrent-benchmark.md`. Output lands in `results/rq2/k3d_concurrent.json`.

---

## 5. Generate the figures

```bash
# RQ1 curve (latency curve, throughput curve, overhead, heatmap)
PYTHONDONTWRITEBYTECODE=1 python scripts/plot_rq1_curve.py \
  --campaign-dir results/rq1_curve_2026-10-04 --output-dir results/figures

# RQ2 (latency panels a/b/c, latency summary, throughput)
PYTHONDONTWRITEBYTECODE=1 python scripts/plot_rq2.py --output-dir results/figures

# legacy 4-config RQ1 figures (kept for comparison, uses the archived partial session)
PYTHONDONTWRITEBYTECODE=1 python scripts/plot_rq1.py --output-dir results/figures
```

(Requires a local Python with numpy/matplotlib, e.g. inside the devcontainer.
`PYTHONDONTWRITEBYTECODE=1` avoids writing `__pycache__` into root-owned
directories.)

All latency/percentile figures are computed from `raw_latencies_ms` with
linear interpolation (numpy's default). Never quote the `latency_ms` summary
block of JSONs produced before 2026-10-05 — those used a floor-index method
and disagree slightly; raw latencies are always the ground truth.

---

## 6. Data layout and provenance

See `results/README.md` for what every directory contains. Key points:

- `results/rq1_curve_<date>/` — one JSON per campaign point; the file name
  encodes the configuration (`cpu16_mem1g_20.json`).
- `results/archive/` — superseded sessions, kept for provenance.
- `results/rq2/` — K3d concurrent-load data.
- Copying files between campaigns is only legitimate if host, image, and
  protocol are identical; document it in the campaign `manifest.json`.

---

## 7. Sanity checks after a campaign

1. Every scenario JSON contains `config` (url, n_images_per_digit=20,
   total_requests=200, model, n_neurons=400, simulation_time_ms=100).
2. `len(raw_latencies_ms) == 200` (except the OOM point, which has an
   `error` key instead).
3. Throughput ≈ `200 / mean(latency)`; accuracy is reported for both decoding
   methods (expect 75–85% with the trained model).
4. Spot-check monotonicity: latency should rise and throughput should fall as
   the CPU quota shrinks; the two memory arms should agree within noise, and
   the 2-CPU memory sweep should be flat from 16 GB down to 1 GB (memory only
   matters once it falls below the workload's resident footprint, ~350 MB).
