"""A small closed-loop load test for POST /predict (or /predict/batch).

N worker threads each hold one keep-alive connection and send requests back
to back until the total is reached. Latency is measured per request on the
client, so it includes the HTTP client and the loopback network.

    uv run python scripts/loadtest.py --requests 2000 --concurrency 8
    uv run python scripts/loadtest.py --requests 200 --concurrency 1 --batch-size 256

The client is Python and runs on the same machine as the server here, so it
competes with the server for CPU. Read the numbers as a floor for what the
service does, not a ceiling.
"""

from __future__ import annotations

import argparse
import random
import statistics
import threading
import time
from datetime import datetime, timedelta

import httpx


def body(rng: random.Random) -> dict:
    hour = datetime(2012, 1, 1) + timedelta(hours=rng.randrange(24 * 90))
    temp = rng.uniform(-5, 35)
    return {
        "timestamp": hour.isoformat(),
        "is_holiday": rng.random() < 0.03,
        "weather": rng.choices([1, 2, 3, 4], weights=[65, 26, 8, 1])[0],
        "temp_c": round(temp, 1),
        "feels_like_c": round(temp - rng.uniform(0, 4), 1),
        "humidity_pct": round(rng.uniform(20, 100), 1),
        "wind_kmh": round(rng.uniform(0, 40), 1),
    }


def percentile(ordered: list[float], q: float) -> float:
    """Nearest-rank percentile of an already sorted list."""
    rank = max(1, -(-len(ordered) * q // 100))  # ceil without importing math
    return ordered[int(rank) - 1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=100, help="untimed requests sent first")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="send this many items per request to /predict/batch instead of /predict",
    )
    args = parser.parse_args()

    def request(rng: random.Random) -> tuple[str, dict]:
        if args.batch_size:
            return "/predict/batch", {"items": [body(rng) for _ in range(args.batch_size)]}
        return "/predict", body(rng)

    with httpx.Client(base_url=args.url, timeout=10.0) as client:
        rng = random.Random(args.seed)
        for _ in range(args.warmup):
            path, payload = request(rng)
            client.post(path, json=payload).raise_for_status()

    remaining = args.requests
    lock = threading.Lock()
    latencies: list[float] = []
    failures: list[str] = []

    def worker(seed: int) -> None:
        nonlocal remaining
        rng = random.Random(seed)
        mine: list[float] = []
        with httpx.Client(base_url=args.url, timeout=10.0) as client:
            while True:
                with lock:
                    if remaining <= 0:
                        break
                    remaining -= 1
                path, payload = request(rng)
                started = time.perf_counter()
                try:
                    status = client.post(path, json=payload).status_code
                except httpx.HTTPError as exc:
                    status = type(exc).__name__
                elapsed = time.perf_counter() - started
                if status == 200:
                    mine.append(elapsed)
                else:
                    with lock:
                        failures.append(str(status))
        with lock:
            latencies.extend(mine)

    threads = [
        threading.Thread(target=worker, args=(args.seed + 1 + n,)) for n in range(args.concurrency)
    ]
    wall_start = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - wall_start

    per_request = args.batch_size or 1
    print(
        f"requests     {args.requests} at concurrency {args.concurrency}, "
        f"{per_request} prediction(s) each"
    )
    print(f"failed       {len(failures)}" + (f"  {sorted(set(failures))}" if failures else ""))
    if not latencies:
        return 1
    latencies.sort()
    ms = [value * 1000 for value in latencies]
    print(
        f"throughput   {len(ms) / wall:.0f} req/s, "
        f"{len(ms) * per_request / wall:.0f} predictions/s over {wall:.1f} s"
    )
    print(
        f"latency ms   mean {statistics.fmean(ms):.1f}  p50 {percentile(ms, 50):.1f}  "
        f"p95 {percentile(ms, 95):.1f}  p99 {percentile(ms, 99):.1f}  max {ms[-1]:.1f}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
