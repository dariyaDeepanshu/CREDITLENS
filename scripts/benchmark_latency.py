"""Benchmarks /decision end-to-end request latency against a running API
instance (`uvicorn creditlens.api.main:app`). Numbers feed the eval table in
docs/MODEL_CARD.md.

Run: python scripts/benchmark_latency.py --n 200 --base-url http://127.0.0.1:8123
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import requests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--base-url", default="http://127.0.0.1:8123")
    args = parser.parse_args()

    preds = pd.read_parquet("reports/models/champion_test_predictions_calibrated.parquet")
    ids = preds["SK_ID_CURR"].sample(n=min(args.n, len(preds)), random_state=0).tolist()

    latencies_ms = []
    for sk_id in ids:
        t0 = time.perf_counter()
        r = requests.post(f"{args.base_url}/decision", json={"sk_id_curr": int(sk_id)}, timeout=10)
        latencies_ms.append((time.perf_counter() - t0) * 1000)
        r.raise_for_status()

    arr = np.array(latencies_ms)
    result = {
        "n_requests": len(arr),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(arr.mean()),
        "max_ms": float(arr.max()),
    }
    print(json.dumps(result, indent=2))
    with open("reports/tables/api_latency.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
