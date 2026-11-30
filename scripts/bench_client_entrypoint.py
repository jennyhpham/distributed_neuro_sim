"""Container entry point for the neuro-sim benchmark client.

Runs inside a container that has the project's dependencies (torch,
torchvision, requests — e.g. the neuro-sim:latest image itself) and is
attached to the same Docker network as the inference server. It waits for
the server's /health endpoint, then executes the benchmark.

Environment variables:
    URL      target server, e.g. http://172.17.0.3:8000   (required)
    OUT      output JSON path inside this container       (required)
    N_RUNS   images per digit (default 20 → 200 requests)
    TIMEOUT  per-request HTTP timeout in seconds (default 300)
    DATA_DIR MNIST cache directory (default /data/mnist)

The repository is expected to be mounted at /work so that
neuro_sim.benchmark can be imported from /work/src.
"""

import os
import sys
import time

import requests

url = os.environ["URL"]
out = os.environ["OUT"]
n_runs = int(os.environ.get("N_RUNS", "20"))
timeout = int(os.environ.get("TIMEOUT", "300"))
data_dir = os.environ.get("DATA_DIR", "/data/mnist")

print(f"polling {url}/health ...", flush=True)
for i in range(300):  # up to 10 minutes
    try:
        r = requests.get(f"{url}/health", timeout=3)
        if r.ok:
            print(f"healthy after ~{i * 2}s", flush=True)
            break
    except requests.RequestException:
        pass
    time.sleep(2)
else:
    print("health timeout", flush=True)
    sys.exit(1)

sys.path.insert(0, "/work/src")
from neuro_sim.benchmark import run_benchmark  # noqa: E402

run_benchmark(
    url=url,
    n_runs=n_runs,
    output_json=out,
    timeout=timeout,
    data_dir=data_dir,
)
