"""Early stopping on a random 15% of training hours (shipped) against the latest 15% by time.

The shipped estimator lets scikit-learn hold out a random 15% of the training
rows to decide when to stop adding trees. Neighbouring hours are nearly
copies of each other, so that validation set may favour more trees than a
held-out stretch of the latest weeks would. This compares the two on the
frozen 2012 replay and on the six-fold backtest, same estimator otherwise.

    uv run python scripts/early_stopping.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from demand_api import model
from demand_api.features import TARGET, build_frame, load_raw
from demand_api.train import TEST_MONTHS, split

ROOT = Path(__file__).resolve().parents[1]


def fit_time_holdout(train: pd.DataFrame):
    train = train.sort_values("timestamp")
    cut = int(len(train) * 0.85)
    fitted, held = train.iloc[:cut], train.iloc[cut:]

    def target(frame):
        level = frame[model.LEVEL].to_numpy(dtype=float)
        return frame[model.MODEL_INPUTS], frame[TARGET].to_numpy(dtype=float) / level, level

    x, y, w = target(fitted)
    xv, yv, wv = target(held)
    estimator = model.new_estimator()
    return estimator.fit(x, y, sample_weight=w, X_val=xv, y_val=yv, sample_weight_val=wv)


def mae(estimator, test: pd.DataFrame) -> float:
    return float(np.mean(np.abs(model.predict(estimator, test) - test[TARGET].to_numpy())))


def main() -> None:
    frame = build_frame(load_raw(str(ROOT / "data" / "hour.csv")))
    rows = []
    train, _ = split(frame, "2012-01-01")
    year = frame[(frame["timestamp"] >= "2012-01-01") & (frame["timestamp"] < "2013-01-01")]
    shipped, timed = model.fit(train), fit_time_holdout(train)
    rows.append(("frozen 2011 model, all of 2012", mae(shipped, year), mae(timed, year),
                 shipped.n_iter_, timed.n_iter_))  # fmt: skip
    # The same six cuts as `demand-train --backtest`.
    first = frame["timestamp"].min() + pd.DateOffset(months=6)
    last = frame["timestamp"].max() - pd.DateOffset(months=TEST_MONTHS - 1)
    for cut in pd.date_range(first.normalize().replace(day=1), last, freq="QS"):
        train, test = split(frame, str(cut.date()))
        shipped, timed = model.fit(train), fit_time_holdout(train)
        rows.append((f"backtest, train before {cut.date()}", mae(shipped, test), mae(timed, test),
                     shipped.n_iter_, timed.n_iter_))  # fmt: skip
    table = pd.DataFrame(
        rows, columns=["setting", "random 15% (shipped)", "latest 15%", "trees", "trees, latest"]
    )
    print(table.round(2).to_string(index=False))
    backtest = table[table["setting"].str.startswith("backtest")]
    print(
        f"backtest mean: shipped {backtest.iloc[:, 1].mean():.2f}, "
        f"latest 15% {backtest.iloc[:, 2].mean():.2f}"
    )


if __name__ == "__main__":
    main()
