"""Retraining from the service's own store, and the guard against future data."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from demand_api import artifact
from demand_api.features import LEVEL_LAG, build_frame
from demand_api.store import PredictionRecord, Store
from demand_api.train import history_from_store, train_from_store
from tests.conftest import DATA

HISTORY_END = "2012-01-01"


def fill_store(path, raw, start: str, end: str, unpredicted_day: str | None = None) -> None:
    """Actuals and logged predictions for [start, end), as the replay would leave them.

    On `unpredicted_day` the actuals arrive but no prediction was logged.
    """
    rows = raw[(raw["timestamp"] >= pd.Timestamp(start)) & (raw["timestamp"] < pd.Timestamp(end))]
    store = Store(path)
    try:
        store.upsert_actuals(
            (ts.to_pydatetime(), int(n))
            for ts, n in zip(rows["timestamp"], rows["rentals"], strict=True)
        )
        store.log_predictions(
            [
                PredictionRecord(
                    request_id=f"{start}-{i}",
                    timestamp=row.timestamp.to_pydatetime(),
                    model_version="test",
                    features={
                        "is_holiday": int(row.is_holiday),
                        "weather": int(row.weather),
                        "temp_c": float(row.temp_c),
                        "feels_like_c": float(row.feels_like_c),
                        "humidity_pct": float(row.humidity_pct),
                        "wind_kmh": float(row.wind_kmh),
                    },
                    prediction=1.0,
                    level_source="observed",
                )
                for i, row in enumerate(rows.itertuples(index=False))
                if row.timestamp.strftime("%Y-%m-%d") != unpredicted_day
            ]
        )
    finally:
        store.close()


@pytest.fixture
def store_path(raw, tmp_path):
    path = tmp_path / "demand.db"
    fill_store(path, raw, "2011-12-20", "2012-03-01", unpredicted_day="2012-01-10")
    return path


def test_retrain_uses_only_data_that_had_arrived(store_path, raw, tmp_path):
    as_of = "2012-02-01T00:00:00"
    observations, counts = history_from_store(store_path, DATA, HISTORY_END, as_of)
    cutoff = pd.Timestamp(as_of) - LEVEL_LAG
    assert observations["timestamp"].max() <= cutoff
    assert counts.index.max() <= cutoff
    # The history file holds all of 2012, but only rows before history_end come from it.
    assert observations["timestamp"].max() > pd.Timestamp(HISTORY_END)

    # Rows written after as_of, or a corrected future count, change nothing.
    fill_store(store_path, raw, "2012-03-01", "2012-06-01")
    store = Store(store_path)
    store.upsert_actuals([(pd.Timestamp("2012-02-20").to_pydatetime(), 99999)])
    store.close()
    again_obs, again_counts = history_from_store(store_path, DATA, HISTORY_END, as_of)
    pd.testing.assert_frame_equal(observations, again_obs)
    pd.testing.assert_series_equal(counts, again_counts)


def test_rows_rebuilt_from_the_store_equal_the_training_rows(store_path, frame):
    observations, counts = history_from_store(store_path, DATA, HISTORY_END, "2012-03-01")
    rebuilt = build_frame(observations, counts).set_index("timestamp")
    expected = frame.set_index("timestamp").loc[rebuilt.index]
    pd.testing.assert_frame_equal(rebuilt, expected, check_dtype=False)
    assert rebuilt.index.max() == pd.Timestamp("2012-02-29T00:00:00")
    # Hours without a logged prediction have no weather, so they are not training rows,
    # but their counts are in the levels of the days after (checked by the equality above).
    assert not (rebuilt.index.strftime("%Y-%m-%d") == "2012-01-10").any()


def test_train_from_store_writes_a_new_version(store_path, trained_dir, tmp_path):
    import shutil

    out = tmp_path / "artifacts"
    shutil.copytree(trained_dir, out, symlinks=True)
    before = artifact.current_version(out)
    metadata = train_from_store(store_path, DATA, out, "2012-02-15")
    assert metadata["source"] == "store"
    assert metadata["previous_version"] == before
    assert artifact.current_version(out) == metadata["model_version"] != before
    assert (
        json.loads((out / before / artifact.METADATA_FILE).read_text())["model_version"] == before
    )
    assert pd.Timestamp(metadata["train_period"][1]) <= pd.Timestamp("2012-02-14")
