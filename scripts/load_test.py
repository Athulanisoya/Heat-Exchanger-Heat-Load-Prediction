"""Five-client local/hosted smoke benchmark; does not print credentials or inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from threading import Event, Thread
import time

import httpx
import numpy as np
import psutil


def run(url, key, duration, pid=None):
    headers = {"X-API-Key": key}
    with httpx.Client(base_url=url, headers=headers, timeout=30) as client:
        # Fill the cache with the three largest estimators before measuring RSS.
        for scenario in ("clean", "noisy", "reconstruction"):
            warm_sample = client.get("/api/v1/samples", params={"scenario": scenario, "seed": 42})
            warm_sample.raise_for_status()
            client.post(
                "/api/v1/predictions",
                json={
                    "scenario": scenario,
                    "algorithm": "random_forest",
                    "inputs": warm_sample.json()["inputs"],
                },
            ).raise_for_status()
        response = client.get("/api/v1/samples", params={"scenario": "reconstruction", "seed": 42})
        response.raise_for_status()
        payload = {
            "scenario": "reconstruction",
            "algorithm": "gradient_boosting",
            "inputs": response.json()["inputs"],
        }
        client.post("/api/v1/predictions", json=payload).raise_for_status()
    memory = []
    stop = Event()

    def measure():
        if pid:
            process = psutil.Process(pid)
            while not stop.wait(0.2):
                memory.append(process.memory_info().rss)

    monitor = Thread(target=measure, daemon=True)
    monitor.start()
    deadline = time.monotonic() + duration

    def worker(_):
        timings, failures = [], 0
        with httpx.Client(base_url=url, headers=headers, timeout=30) as client:
            while time.monotonic() < deadline:
                started = time.perf_counter()
                try:
                    client.post("/api/v1/predictions", json=payload).raise_for_status()
                    timings.append(time.perf_counter() - started)
                except httpx.HTTPError:
                    failures += 1
        return timings, failures

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(worker, range(5)))
    stop.set()
    monitor.join()
    timings = [v for values, _ in results for v in values]
    report = {
        "clients": 5,
        "duration_seconds": duration,
        "successful_requests": len(timings),
        "failed_requests": sum(f for _, f in results),
        "warm_p95_ms": float(np.percentile(timings, 95) * 1000) if timings else None,
        "peak_backend_rss_mb": max(memory) / 1024**2 if memory else None,
        "measurement": "client-observed warm reconstruction/Gradient Boosting latency; cache preloaded with all three forests; cold start excluded",
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/load-test.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if report["failed_requests"] or not timings or report["warm_p95_ms"] >= 1000:
        raise SystemExit("Load test acceptance target not met")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--pid", type=int)
    args = parser.parse_args()
    run(args.url, os.environ["API_KEY"], args.seconds, args.pid)
