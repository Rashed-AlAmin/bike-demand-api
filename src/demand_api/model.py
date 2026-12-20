"""The model's target form, shared by training and serving.

The model predicts demand relative to the recent level: the estimator learns
the multiplier rentals / recent_level from the calendar and weather, and the
prediction is that multiplier times the level. The level enters only as this
scale factor, never as a tree input.

Why: trees cannot extrapolate. A model given the level as an input learns
nothing about levels above the highest one in its training data, and in 2012
ridership grew past everything seen in 2011. A multiplier learned at one level
still applies at a higher one. See README, "Predicting relative to the level".

The Poisson loss on the ratio, weighted by the level, has the same minimiser as
a Poisson model of the counts with log(level) as an offset, so the counts are
still treated as counts.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from demand_api.features import FEATURES, TARGET

LEVEL = "recent_level"
# The estimator's inputs: every logged feature except the level, which is the scale.
MODEL_INPUTS: list[str] = [name for name in FEATURES if name != LEVEL]
TARGET_FORM = "rentals / recent_level, Poisson loss weighted by recent_level"


def new_estimator() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=0.06,
        max_iter=400,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=0,
    )


def fit(frame: pd.DataFrame) -> HistGradientBoostingRegressor:
    """Fit on feature rows that carry the target column."""
    level = frame[LEVEL].to_numpy(dtype=float)
    ratio = frame[TARGET].to_numpy(dtype=float) / level
    return new_estimator().fit(frame[MODEL_INPUTS], ratio, sample_weight=level)


def predict(estimator: Any, frame: pd.DataFrame) -> np.ndarray:
    """Predicted rentals for feature rows (the ten FEATURES columns)."""
    return estimator.predict(frame[MODEL_INPUTS]) * frame[LEVEL].to_numpy(dtype=float)
