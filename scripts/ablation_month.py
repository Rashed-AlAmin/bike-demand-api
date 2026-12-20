"""Reproduce the finding that led to dropping calendar month as a feature.

Fits four models on 2011 and scores them on Q1 2012, differing only in whether
`month` and `recent_level` are features. All four predict absolute rentals,
the target form used before the switch to predicting relative to the level
(see scripts/target_form.py). Everything else (estimator, rows, seed) is
identical.

    uv run python scripts/ablation_month.py
"""

from __future__ import annotations

from pathlib import Path

from demand_api.features import FEATURES, TARGET, build_frame, load_raw
from demand_api.model import new_estimator
from demand_api.train import DEFAULT_TRAIN_END, baseline_predictions, scores, split

DATA = Path(__file__).resolve().parent.parent / "data" / "hour.csv"


def main() -> None:
    frame = build_frame(load_raw(str(DATA)))
    frame["month"] = frame["timestamp"].dt.month
    train, test = split(frame, DEFAULT_TRAIN_END)
    actual = test[TARGET].to_numpy()

    without_level = [name for name in FEATURES if name != "recent_level"]
    variants = {
        "month, no recent_level": [*without_level, "month"],
        "neither": without_level,
        "month and recent_level": [*FEATURES, "month"],
        "recent_level, no month": FEATURES,
    }
    print(f"train < {DEFAULT_TRAIN_END}: {len(train)} rows, test: {len(test)} rows")
    print(f"{'features':<34} {'MAE':>7} {'RMSE':>7}")
    for name, columns in variants.items():
        estimator = new_estimator().fit(train[columns], train[TARGET])
        result = scores(actual, estimator.predict(test[columns]))
        print(f"{name:<34} {result['mae']:>7.2f} {result['rmse']:>7.2f}")
    result = scores(actual, baseline_predictions(train, test))
    print(f"{'baseline (hour x working day)':<34} {result['mae']:>7.2f} {result['rmse']:>7.2f}")


if __name__ == "__main__":
    main()
