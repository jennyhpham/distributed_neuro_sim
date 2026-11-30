# Orchestrator image for the benchmark campaign: lets scripts/run_benchmarks.py
# start/stop sibling containers and run the containerized benchmark client, so
# the whole campaign needs nothing but Docker on the host (no local Python).
#
# Build (from repo root):
#   docker build -f docker/orchestrator.Dockerfile -t bench-orchestrator:latest .
#
# Run (see configs/rq1_curve.yaml header for the full command):
#   - mounts the Docker socket to manage sibling containers
#   - mounts the repository at /work for results/configs/scripts
#   - BENCH_HOST_DIR / --host-repo-dir must be the repo path as the Docker
#     daemon sees it (Windows path on Docker Desktop), used for nested mounts.

FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends docker.io docker-cli \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir requests pyyaml

WORKDIR /work
