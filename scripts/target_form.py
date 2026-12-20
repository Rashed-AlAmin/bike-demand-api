"""Compare target forms: absolute rentals against rentals relative to the level.

Two evaluations, the same for every candidate:

  frozen   fit once on 2011, predict every hour of 2012 (MAE by month and for the year)
  backtest refit at each of six quarter starts, score the quarter after

Candidates:

  absolute          rentals, recent_level as a tree input (the earlier shipped form)
  ratio, level in   rentals / recent_level, level also a tree input
  ratio, level out  rentals / recent_level, level only as the scale (shipped now)
  baseline          mean rentals by hour and working day
  scaled baseline   mean of rentals / level by hour and working day, times the level

    uv run python scripts/target_form.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from demand_api import model
from demand_api.features import FEATURES, TARGET, build_frame, load_raw
from demand_api.train import baseline_predictions, scaled_baseline_predictions, split

DATA = Path(__file__).resolve().parent.parent / "data" / "hour.csv"
CUTS = ["2011-07-01", "2011-10-01", "2012-01-01", "2012-04-01", "2012-07-01", "2012-10-01"]


def absolute(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    return model.new_estimator().fit(train[FEATURES], train[TARGET]).predict(test[FEATURES])


def ratio_level_in(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    level = train["recent_level"]
    estimator = model.new_estimator().fit(
        train[FEATURES], train[TARGET] / level, sample_weight=level
    )
    return estimator.predict(test[FEATURES]) * test["recent_level"].to_numpy()


def ratio_level_out(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    return model.predict(model.fit(train), test)


CANDIDATES = {
    "absolute": absolute,
    "ratio, level in": ratio_level_in,
    "ratio, level out (shipped)": ratio_level_out,
    "baseline": baseline_predictions,
    "scaled baseline": scaled_baseline_predictions,
}


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(predicted - actual)))


def main() -> None:
    frame = build_frame(load_raw(str(DATA)))
    train = frame[frame["timestamp"] < pd.Timestamp("2012-01-01")]
    test = frame[frame["timestamp"] >= pd.Timestamp("2012-01-01")]
    actual = test[TARGET].to_numpy()
    month = test["timestamp"].dt.month.to_numpy()
    frozen = {}
    for name, candidate in CANDIDATES.items():
        errors = pd.Series(np.abs(candidate(train, test) - actual))
        frozen[name] = [*errors.groupby(month).mean().round(1), round(errors.mean(), 2)]
    table = pd.DataFrame(frozen, index=[*range(1, 13), "2012"])
    print("Frozen: fit on 2011, MAE on each month of 2012")
    print(table.to_string())

    rows = []
    for cut in CUTS:
        fit_rows, score_rows = split(frame, cut)
        truth = score_rows[TARGET].to_numpy()
        rows.append(
            {"train before": cut}
            | {
                name: round(mae(truth, c(fit_rows, score_rows)), 2)
                for name, c in CANDIDATES.items()
            }
        )
    backtest = pd.DataFrame(rows).set_index("train before")
    backtest.loc["mean"] = backtest.mean().round(2)
    print("\nBacktest: refit at each cut, MAE on the next three months")
    print(backtest.to_string())


if __name__ == "__main__":
    main()
