"""Replay a stretch of data/hour.csv against a running API, in time order.

For every hour H in the range the script does what the real system would do
at the start of that hour:

  1. deliver the count for hour H - 24h (counts reach the service a day late)
  2. ask for a prediction for hour H, using that hour's weather

Hours missing from the file get no prediction, and their count never arrives.

So the store fills with the traffic a deployment would see: predictions
first, the matching actual a day later.

    uv run python scripts/replay.py --start 2012-01-01 --end 2012-02-01

With --warmup-days 0 the first predictions use the fallback level, and the
service switches to observed levels once 72 hours of actuals have arrived.
"""

from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path

import httpx
import pandas as pd

from demand_api.features import LEVEL_LAG, LEVEL_WINDOW, TARGET, load_raw

ACTUALS_CHUNK = 1000


def post_actuals(client: httpx.Client, rows: pd.DataFrame) -> None:
    items = [
        {"timestamp": ts.isoformat(), "rentals": int(count)}
        for ts, count in zip(rows["timestamp"], rows[TARGET], strict=True)
    ]
    for start in range(0, len(items), ACTUALS_CHUNK):
        client.post(
            "/actuals", json={"items": items[start : start + ACTUALS_CHUNK]}
        ).raise_for_status()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--data", type=Path, default=Path("data/hour.csv"))
    parser.add_argument("--start", required=True, help="first hour to predict, e.g. 2012-01-01")
    parser.add_argument("--end", required=True, help="stop before this time, e.g. 2012-02-01")
    parser.add_argument(
        "--warmup-days",
        type=int,
        default=(LEVEL_WINDOW + LEVEL_LAG).days,
        help="days of earlier actuals to load first, as if the service had been running "
        "(default: %(default)s, enough for a full level window; 0 starts cold)",
    )
    parser.add_argument(
        "--flush",
        action="store_true",
        help="at the end, also deliver the last day of actuals that would still be in transit",
    )
    args = parser.parse_args()

    history = load_raw(str(args.data))
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    hours = history[(history["timestamp"] >= start) & (history["timestamp"] < end)]
    if hours.empty:
        print(f"no rows in {args.data} between {start} and {end}", file=sys.stderr)
        return 1
    by_time = history.set_index("timestamp")[TARGET]

    with httpx.Client(base_url=args.url, timeout=10.0) as client:
        ready = client.get("/ready")
        if ready.status_code != 200:
            print(f"service is not ready: {ready.text}", file=sys.stderr)
            return 1

        # Everything that would already have arrived before the first hour.
        arrived_before = start - LEVEL_LAG
        warmup = history[
            (history["timestamp"] >= arrived_before - timedelta(days=args.warmup_days))
            & (history["timestamp"] < arrived_before)
        ]
        post_actuals(client, warmup)

        errors: list[float] = []
        fallbacks = 0
        delivered = len(warmup)
        weather_by_time = hours.set_index("timestamp")
        # Walk the clock, not the rows: the file has missing hours, and the
        # count for H - 24h still arrives when hour H itself has no row.
        for now in pd.date_range(start, end, freq="h", inclusive="left"):
            late = now - LEVEL_LAG
            if late in by_time.index:
                post_actuals(client, pd.DataFrame({"timestamp": [late], TARGET: [by_time[late]]}))
                delivered += 1
            if now not in weather_by_time.index:
                continue
            row = weather_by_time.loc[now]
            response = client.post(
                "/predict",
                json={
                    "timestamp": now.isoformat(),
                    "is_holiday": bool(row["is_holiday"]),
                    "weather": int(row["weather"]),
                    "temp_c": float(row["temp_c"]),
                    "feels_like_c": float(row["feels_like_c"]),
                    "humidity_pct": float(row["humidity_pct"]),
                    "wind_kmh": float(row["wind_kmh"]),
                },
            )
            response.raise_for_status()
            body = response.json()
            fallbacks += body["demand_level"]["source"] == "fallback"
            errors.append(abs(body["predicted_rentals"] - row[TARGET]))

        if args.flush:
            in_transit = hours[hours["timestamp"] >= end - LEVEL_LAG]
            post_actuals(client, in_transit)
            delivered += len(in_transit)

    print(f"period            {hours['timestamp'].min()} to {hours['timestamp'].max()}")
    print(f"predictions       {len(errors)}")
    print(f"  with fallback   {fallbacks}")
    print(f"actuals delivered {delivered} ({len(warmup)} as warm-up)")
    print(f"MAE vs actuals    {sum(errors) / len(errors):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
