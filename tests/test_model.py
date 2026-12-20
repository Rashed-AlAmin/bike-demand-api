"""The target form: the model predicts a multiplier of the recent level."""

from __future__ import annotations

import numpy as np

from demand_api import model
from demand_api.train import scaled_baseline_predictions, split


def test_prediction_is_proportional_to_the_level(loaded, frame):
    rows = frame.iloc[5000:5200].copy()
    base = model.predict(loaded.estimator, rows)
    rows["recent_level"] *= 2.5
    np.testing.assert_allclose(model.predict(loaded.estimator, rows), 2.5 * base, rtol=1e-12)
    assert "recent_level" not in model.MODEL_INPUTS


def test_shipped_split_beats_the_scaled_baseline(loaded, frame):
    train, test = split(frame, "2012-01-01")
    actual = test["rentals"].to_numpy()
    mae = np.mean(np.abs(model.predict(loaded.estimator, test) - actual))
    scaled = np.mean(np.abs(scaled_baseline_predictions(train, test) - actual))
    assert round(mae, 2) == loaded.metadata["test_scores"]["mae"]
    assert mae < 0.85 * scaled
