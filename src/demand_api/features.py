"""Feature construction shared by training and serving.

There is exactly one function that turns an observation into a model row.
Training calls it on the historical data and the API calls it on each request,
so the two cannot drift apart.

Calendar month is deliberately not a feature. With a single year of history it
is indistinguishable from the system's growth, and a model that learns
"January is quiet" from the launch month is badly wrong the next January.
The recent demand level carries the same seasonal information and stays right
when ridership grows.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

FEATURES: list[str] = [
    "hour",
    "day_of_week",
    "is_holiday",
    "is_working_day",
    "weather",
    "temp_c",
    "feels_like_c",
    "humidity_pct",
    "wind_kmh",
    "recent_level",
]
TARGET = "rentals"

# recent_level for the hour starting at T is the mean hourly rentals over
# (T - LEVEL_LAG - LEVEL_WINDOW, T - LEVEL_LAG]. The lag is there because
# counts are not known the moment an hour ends; a day is a safe allowance.
LEVEL_WINDOW = timedelta(days=7)
LEVEL_LAG = timedelta(days=1)
LEVEL_MIN_HOURS = 72  # fewer observed hours than this and the level is not trusted

# The UCI file stores weather min-max scaled. These are the constants its
# readme gives; load_raw() undoes the scaling so the model works in real units.
_TEMP_MIN, _TEMP_MAX = -8.0, 39.0
_FEEL_MIN, _FEEL_MAX = -16.0, 50.0
_WIND_MAX = 67.0


def level_window(timestamp: datetime) -> tuple[datetime, datetime]:
    """The (exclusive start, inclusive end) of the level window for an hour."""
    end = timestamp - LEVEL_LAG
    return end - LEVEL_WINDOW, end


def build_row(
    timestamp: datetime,
    *,
    is_holiday: bool,
    weather: int,
    temp_c: float,
    feels_like_c: float,
    humidity_pct: float,
    wind_kmh: float,
    recent_level: float,
) -> dict[str, float]:
    """Turn one observation into the model's feature row."""
    day_of_week = timestamp.weekday()  # Monday = 0
    return {
        "hour": timestamp.hour,
        "day_of_week": day_of_week,
        "is_holiday": int(is_holiday),
        "is_working_day": int(day_of_week < 5 and not is_holiday),
        "weather": weather,
        "temp_c": temp_c,
        "feels_like_c": feels_like_c,
        "humidity_pct": humidity_pct,
        "wind_kmh": wind_kmh,
        "recent_level": recent_level,
    }


def load_raw(path: str) -> pd.DataFrame:
    """Read the UCI hour.csv into real units with a proper timestamp."""
    raw = pd.read_csv(path, parse_dates=["dteday"])
    return pd.DataFrame(
        {
            "timestamp": raw["dteday"] + pd.to_timedelta(raw["hr"], unit="h"),
            "is_holiday": raw["holiday"].astype(bool),
            "weather": raw["weathersit"].astype(int),
            "temp_c": raw["temp"] * (_TEMP_MAX - _TEMP_MIN) + _TEMP_MIN,
            "feels_like_c": raw["atemp"] * (_FEEL_MAX - _FEEL_MIN) + _FEEL_MIN,
            "humidity_pct": raw["hum"] * 100.0,
            "wind_kmh": raw["windspeed"] * _WIND_MAX,
            TARGET: raw["cnt"].astype(int),
        }
    )


def historical_levels(observations: pd.DataFrame, counts: pd.Series | None = None) -> pd.Series:
    """recent_level for every row of a history, NaN where too little is known.

    The level for the hour at T is the mean of whatever counts exist in
    `level_window(T)`, the same rule as the service's SQL query on its
    `actuals` table. Hours missing from the history are simply absent from the
    window, and the hour T - LEVEL_LAG itself does not need to be present.

    `counts` (rentals indexed by timestamp) is where the levels are computed
    from; by default the observations' own counts. A retrain from the store
    passes every stored actual, including hours that never had a prediction.
    """
    if counts is None:
        counts = pd.Series(observations[TARGET].to_numpy(), index=observations["timestamp"])
    if not counts.index.is_monotonic_increasing:
        raise ValueError("counts must be sorted by timestamp")
    times = counts.index.to_numpy()
    targets = observations["timestamp"]
    # Integer counts summed in float64 are exact, so the mean equals SQLite's AVG.
    cumulative = np.concatenate([[0.0], np.cumsum(counts.to_numpy(dtype=float))])
    # Window (T - LAG - WINDOW, T - LAG]: side="right" excludes the start, includes the end.
    end = np.searchsorted(times, (targets - LEVEL_LAG).to_numpy(), side="right")
    start = np.searchsorted(times, (targets - LEVEL_LAG - LEVEL_WINDOW).to_numpy(), side="right")
    hours = end - start
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (cumulative[end] - cumulative[start]) / hours
    return pd.Series(np.where(hours >= LEVEL_MIN_HOURS, mean, np.nan), index=observations.index)


def build_frame(observations: pd.DataFrame, counts: pd.Series | None = None) -> pd.DataFrame:
    """Feature rows plus target for a history; rows without a level are dropped.

    The returned frame keeps a `timestamp` column for splitting by time.
    `counts` is passed on to `historical_levels`.
    """
    levels = historical_levels(observations, counts)
    rows = [
        build_row(
            obs.timestamp.to_pydatetime(),
            is_holiday=bool(obs.is_holiday),
            weather=int(obs.weather),
            temp_c=float(obs.temp_c),
            feels_like_c=float(obs.feels_like_c),
            humidity_pct=float(obs.humidity_pct),
            wind_kmh=float(obs.wind_kmh),
            recent_level=float(level),
        )
        for obs, level in zip(observations.itertuples(index=False), levels, strict=True)
    ]
    frame = pd.DataFrame(rows, columns=FEATURES)
    frame[TARGET] = observations[TARGET].to_numpy()
    frame["timestamp"] = observations["timestamp"].to_numpy()
    return frame.dropna(subset=["recent_level"]).reset_index(drop=True)
