"""Empirical local HTTP profiling with complete per-request timings.
Jaimin Ashokkumar Purohit, 2025EM1200262.
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, json, time, platform, statistics
import httpx, numpy as np, pandas as pd
from src.config import ROOT
from serving.predictor import Predictor
from serving.schemas import PredictRequest


def summary(values):
    return {
        key: float(value)
        for key, value in zip(
            ["p50_ms", "p95_ms", "p99_ms"], np.percentile(values, [50, 95, 99])
        )
    }


def run(base_url, requests=320, output=None):
    out = Path(output or ROOT / "reports")
    out.mkdir(exist_ok=True)
    payloads = json.loads((ROOT / "reports/test_requests.json").read_text())
    assert len(payloads) >= requests
    payloads = payloads[:requests]
    timings = []
    with httpx.Client(base_url=base_url, timeout=20, trust_env=False) as client:
        health = client.get("/health")
        health.raise_for_status()
        for p in payloads[:20]:
            client.post("/predict", json=p).raise_for_status()
        for concurrency in [1, 4]:

            def one(pair):
                i, p = pair
                start = time.perf_counter()
                r = client.post("/predict", json=p)
                ms = (time.perf_counter() - start) * 1000
                if r.status_code != 200:
                    raise RuntimeError(f"Benchmark request failed: {r.status_code}")
                body = r.json()
                assert body["record_id"] == p["record_id"]
                return {
                    "concurrency": concurrency,
                    "request_number": i,
                    "record_id": p["record_id"],
                    "latency_ms": ms,
                    "status": r.status_code,
                    "risk_score": body["risk_score"],
                }

            start = time.perf_counter()
            if concurrency == 1:
                rows = [one(pair) for pair in enumerate(payloads)]
            else:
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    rows = list(pool.map(one, enumerate(payloads)))
            elapsed = time.perf_counter() - start
            timings.extend(rows)
            measured = {
                "concurrency": concurrency,
                "requests": len(rows),
                "wall_seconds": elapsed,
                "requests_per_second": len(rows) / elapsed,
                **summary([x["latency_ms"] for x in rows]),
            }
            if concurrency == 1:
                results = [measured]
            else:
                results.append(measured)
        batch_sizes = [1, 32, 128]
        batches = []
        batch_timing_rows = []
        for size in batch_sizes:
            durations = []
            for repeat in range(20):
                start = time.perf_counter()
                r = client.post("/predict-batch", json={"records": payloads[:size]})
                r.raise_for_status()
                assert len(r.json()) == size
                duration = (time.perf_counter() - start) * 1000
                durations.append(duration)
                batch_timing_rows.append(
                    {"batch_size": size, "repeat": repeat, "duration_ms": duration}
                )
            batches.append(
                {
                    "batch_size": size,
                    "repeats": 20,
                    "median_batch_ms": float(np.median(durations)),
                    "records_per_second_at_median": size
                    / (np.median(durations) / 1000),
                }
            )
        system = client.get("/metrics").json()
    # Separate loaded-pipeline work from local HTTP/validation overhead. Not an additive decomposition.
    predictor = Predictor(ROOT / "artifacts")
    records = [PredictRequest.model_validate(x) for x in payloads]
    direct = []
    for _ in range(20):
        start = time.perf_counter()
        predictor.score(records[:128])
        direct.append((time.perf_counter() - start) * 1000)
    baseline = [PredictRequest.model_validate(x) for x in payloads[:32]]
    first_scores = predictor.score(baseline)
    for i in range(32):
        assert abs(timings[i]["risk_score"] - first_scores[i].risk_score) < 1e-12
    pd.DataFrame(batch_timing_rows).to_csv(out / "http_batch_timings.csv", index=False)
    pd.DataFrame({"duration_ms": direct}).to_csv(
        out / "loaded_pipeline_timings.csv", index=False
    )
    pd.DataFrame(timings).to_csv(out / "http_request_timings.csv", index=False)
    record = {
        "scope": "one local uvicorn worker, loopback HTTP with persistent client; 20 warmups excluded; no WAN/TLS/cold-start/autoscaling measurement",
        "environment": {
            "platform": platform.platform(),
            "logical_cpus": __import__("os").cpu_count(),
        },
        "runs": results,
        "batch_ablation": batches,
        "loaded_pipeline_128_median_ms": float(np.median(direct)),
        "request_timings_file": "http_request_timings.csv",
        "observed_service_metrics": system,
        "clock": "time.perf_counter",
        "percentile_method": "numpy.percentile default linear interpolation",
    }
    (out / "benchmark.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8765")
    p.add_argument("--requests", type=int, default=320)
    a = p.parse_args()
    assert a.requests >= 100
    run(a.base_url, a.requests)
