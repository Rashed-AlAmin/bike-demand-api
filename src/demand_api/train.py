"""Train the demand model and write a versioned artifact.

Every split is by time, never random: the model is fitted on the history up
to a cut-off and scored on the months that follow, which is the only
situation it will ever be used in.

Three modes:

    demand-train                       fit on data/hour.csv before --train-end, score the
                                       three months after, write a new version
    demand-train --store demand.db --as-of 2012-05-01
                                       retrain from the service's own store (see
                                       history_from_store), write a new version
    demand-train --rollback            point `current` back at the previous version
    demand-train --backtest            print the rolling-origin table
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from demand_api import artifact, model
from demand_api.features import FEATURES, LEVEL_LAG, TARGET, build_frame, load_raw

DEFAULT_TRAIN_END = "2012-01-01"
TEST_MONTHS = 3
WEATHER_INPUTS = ["is_holiday", "weather", "temp_c", "feels_like_c", "humidity_pct", "wind_kmh"]


def baseline_predictions(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Mean rentals for the same hour and working-day flag: the bar to beat."""
    keys = ["hour", "is_working_day"]
    table = train.groupby(keys)[TARGET].mean().rename("baseline").reset_index()
    merged = test[keys].merge(table, on=keys, how="left")
    return merged["baseline"].fillna(train[TARGET].mean()).to_numpy()


def scaled_baseline_predictions(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Mean of rentals / recent_level by hour and working day, times the current level.

    The baseline above with growth built in: the fair bar for a model that
    predicts relative to the level.
    """
    keys = ["hour", "is_working_day"]
    ratio = (train[TARGET] / train["recent_level"]).rename("ratio")
    table = ratio.groupby([train[k] for k in keys]).mean().reset_index()
    merged = test[keys].merge(table, on=keys, how="left")
    fallback = float(ratio.mean())
    return merged["ratio"].fillna(fallback).to_numpy() * test["recent_level"].to_numpy()


def scores(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(actual, predicted)), 2),
        "rmse": round(float(root_mean_squared_error(actual, predicted)), 2),
    }


def split(frame: pd.DataFrame, train_end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    cut = pd.Timestamp(train_end)
    test_end = cut + pd.DateOffset(months=TEST_MONTHS)
    train = frame[frame["timestamp"] < cut]
    test = frame[(frame["timestamp"] >= cut) & (frame["timestamp"] < test_end)]
    return train, test


def fit_and_score(frame: pd.DataFrame, train_end: str) -> tuple[object, dict]:
    train, test = split(frame, train_end)
    if train.empty or test.empty:
        raise ValueError(f"train_end={train_end} leaves an empty train or test set")
    estimator = model.fit(train)
    actual = test[TARGET].to_numpy()
    report = {
        "train_end": train_end,
        "train_rows": len(train),
        "test_rows": len(test),
        "test_period": [str(test["timestamp"].min()), str(test["timestamp"].max())],
        "test_scores": scores(actual, model.predict(estimator, test)),
        "baseline_test_scores": scores(actual, baseline_predictions(train, test)),
        "scaled_baseline_test_scores": scores(actual, scaled_baseline_predictions(train, test)),
    }
    return estimator, report


def backtest(frame: pd.DataFrame) -> list[dict]:
    """Rolling-origin evaluation: refit at each quarter start, score the quarter after."""
    first = frame["timestamp"].min() + pd.DateOffset(months=6)
    last = frame["timestamp"].max() - pd.DateOffset(months=TEST_MONTHS - 1)
    cuts = pd.date_range(first.normalize().replace(day=1), last, freq="QS")
    return [fit_and_score(frame, str(cut.date()))[1] for cut in cuts]


def _metadata(data_sha256: str, train_set: pd.DataFrame, **extra) -> dict:
    return {
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "features": FEATURES,
        "model_inputs": model.MODEL_INPUTS,
        "target": TARGET,
        "target_form": model.TARGET_FORM,
        "data_sha256": data_sha256,
        # Used when the service has not yet seen enough actuals to compute a level.
        "fallback_level": round(float(train_set["recent_level"].iloc[-1]), 2),
        **extra,
    }


def train(data_path: Path, out_dir: Path, train_end: str = DEFAULT_TRAIN_END) -> dict:
    frame = build_frame(load_raw(str(data_path)))
    estimator, report = fit_and_score(frame, train_end)
    train_set, _ = split(frame, train_end)
    metadata = _metadata(artifact.sha256_of(data_path), train_set, **report)
    return artifact.save(estimator, metadata, out_dir)


# --------------------------------------------------------------------------
# retraining from the service's store
# --------------------------------------------------------------------------

_STORE_QUERY = """
SELECT a.timestamp, a.rentals, p.features
FROM actuals AS a
LEFT JOIN (
    SELECT timestamp, features, MAX(logged_at) FROM predictions GROUP BY timestamp
) AS p ON p.timestamp = a.timestamp
WHERE a.timestamp <= ?
ORDER BY a.timestamp
"""


def history_from_store(
    store_path: Path, history_csv: Path, history_end: str, as_of: str
) -> tuple[pd.DataFrame, pd.Series]:
    """Training observations and level counts known at `as_of`.

    The store holds every actual count, and for each predicted hour the
    weather inputs the caller sent (inside the logged feature row). That is
    enough to rebuild a training row with the same `build_frame` training
    uses: the logged recent_level is not reused; the level is recomputed from
    the stored actuals. Hours the service never predicted have no weather, so
    they count towards levels but are not training rows.

    The store starts at deployment, so the history file supplies the hours
    before `history_end` (the original training data). Nothing at or after
    `history_end` is taken from the file.

    Leakage guard: the count for hour H reaches the service LEVEL_LAG after H,
    so only hours with H + LEVEL_LAG <= as_of are used, from either source.
    `received_at` is wall-clock time and is not used, so a replay of past data
    is guarded the same way as live traffic.
    """
    cutoff = pd.Timestamp(as_of) - LEVEL_LAG
    history = load_raw(str(history_csv))
    history = history[
        (history["timestamp"] < pd.Timestamp(history_end)) & (history["timestamp"] <= cutoff)
    ]
    uri = f"{Path(store_path).resolve().as_uri()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        rows = connection.execute(_STORE_QUERY, (cutoff.isoformat(timespec="seconds"),)).fetchall()
    finally:
        connection.close()
    records = []
    for timestamp, rentals, features in rows:
        if pd.Timestamp(timestamp) < pd.Timestamp(history_end):
            continue
        inputs = json.loads(features) if features else {}
        records.append(
            {
                "timestamp": pd.Timestamp(timestamp),
                TARGET: int(rentals),
                **{name: inputs.get(name, np.nan) for name in WEATHER_INPUTS},
            }
        )
    stored = pd.DataFrame.from_records(records, columns=["timestamp", TARGET, *WEATHER_INPUTS])
    combined = pd.concat([history, stored], ignore_index=True).sort_values("timestamp")
    counts = pd.Series(combined[TARGET].to_numpy(), index=combined["timestamp"].to_numpy())
    observations = combined.dropna(subset=WEATHER_INPUTS).reset_index(drop=True)
    return observations, counts


def train_from_store(
    store_path: Path,
    history_csv: Path,
    out_dir: Path,
    as_of: str,
    history_end: str = DEFAULT_TRAIN_END,
) -> dict:
    observations, counts = history_from_store(store_path, history_csv, history_end, as_of)
    frame = build_frame(observations, counts)
    if frame.empty:
        raise ValueError(f"no training rows known at {as_of}")
    estimator = model.fit(frame)
    metadata = _metadata(
        artifact.sha256_of(history_csv),
        frame,
        source="store",
        store=str(store_path),
        as_of=as_of,
        train_rows=len(frame),
        train_period=[str(frame["timestamp"].min()), str(frame["timestamp"].max())],
    )
    return artifact.save(estimator, metadata, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=Path("data/hour.csv"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--train-end", default=DEFAULT_TRAIN_END)
    parser.add_argument(
        "--backtest", action="store_true", help="print the rolling-origin table and exit"
    )
    parser.add_argument("--store", type=Path, help="retrain from this service database")
    parser.add_argument("--as-of", help="with --store: use only data that had arrived by this time")
    parser.add_argument(
        "--rollback", action="store_true", help="point current at the previous version"
    )
    args = parser.parse_args()
    if args.backtest:
        print(json.dumps(backtest(build_frame(load_raw(str(args.data)))), indent=2))
    elif args.rollback:
        print(json.dumps({"current": artifact.rollback(args.out)}))
    elif args.store:
        as_of = args.as_of or datetime.now().isoformat(timespec="seconds")
        metadata = train_from_store(args.store, args.data, args.out, as_of, args.train_end)
        print(json.dumps(metadata, indent=2))
    else:
        print(json.dumps(train(args.data, args.out, args.train_end), indent=2))


if __name__ == "__main__":
    main()
