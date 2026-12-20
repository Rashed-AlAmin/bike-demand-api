"""Train/serve parity: the service must feed the model the row training built.

The whole history is delivered through POST /actuals, then hours spread over
the two years are requested through the API. The feature row the service
logged for each one has to equal the row `build_frame` produced for training.
"""

from __future__ import annotations

import json

import pytest

from demand_api import model
from demand_api.features import FEATURES, LEVEL_LAG, LEVEL_MIN_HOURS
from demand_api.schemas import MAX_PREDICT_BATCH
from tests.conftest import payload, post_actuals

EXACT = [name for name in FEATURES if name != "recent_level"]


@pytest.fixture
def full_client(client, raw):
    post_actuals(client, raw)
    return client


def test_logged_features_equal_training_rows(full_client, raw, frame, loaded, db):
    # Every 53rd training row: 53 is coprime with 24 and 7, so the sample
    # walks through every hour of the day and day of the week. The first and
    # last rows are added because the ends are where a window goes wrong.
    picked = sorted({*range(0, len(frame), 53), len(frame) - 1})
    expected = frame.iloc[picked].reset_index(drop=True)
    sources = raw[raw["timestamp"].isin(expected["timestamp"])]
    assert list(sources["timestamp"]) == list(expected["timestamp"])
    bodies = [payload(source) for source in sources.itertuples(index=False)]

    served = []
    for start in range(0, len(bodies), MAX_PREDICT_BATCH):
        response = full_client.post(
            "/predict/batch", json={"items": bodies[start : start + MAX_PREDICT_BATCH]}
        )
        assert response.status_code == 200, response.text
        served.extend(response.json()["predictions"])
    assert len(served) == len(expected) > 300

    offline = model.predict(loaded.estimator, expected)
    hours_seen, days_seen = set(), set()
    for item, want, offline_prediction in zip(
        served, expected.itertuples(index=False), offline, strict=True
    ):
        (row,) = db("SELECT * FROM predictions WHERE request_id = ?", (item["request_id"],))
        logged = json.loads(row["features"])

        assert list(logged) == FEATURES
        assert row["timestamp"] == want.timestamp.isoformat()
        for name in EXACT:
            assert logged[name] == getattr(want, name), (name, row["timestamp"])
        assert logged["recent_level"] == pytest.approx(want.recent_level, rel=1e-12)
        assert row["level_source"] == "observed"
        assert item["demand_level"]["source"] == "observed"
        assert row["prediction"] == pytest.approx(offline_prediction, rel=1e-9)
        assert item["predicted_rentals"] == row["prediction"]
        hours_seen.add(logged["hour"])
        days_seen.add(logged["day_of_week"])

    assert hours_seen == set(range(24))
    assert days_seen == set(range(7))
    assert expected["is_holiday"].sum() > 0, "the sample should include a holiday"


def test_hours_whose_lag_hour_is_missing_match_training(full_client, raw, frame, db):
    """The file has gaps. When the hour exactly LEVEL_LAG before T is one of
    them, the level is still the mean of the counts that do exist in the
    window. Training must keep these rows and agree with the service on them.
    """
    present = set(raw["timestamp"])
    gap_rows = frame[~(frame["timestamp"] - LEVEL_LAG).isin(present)].reset_index(drop=True)
    assert len(gap_rows) > 100, "the history has more than 100 such hours"
    sources = raw[raw["timestamp"].isin(gap_rows["timestamp"])]
    bodies = [payload(source) for source in sources.itertuples(index=False)]

    served = []
    for start in range(0, len(bodies), MAX_PREDICT_BATCH):
        response = full_client.post(
            "/predict/batch", json={"items": bodies[start : start + MAX_PREDICT_BATCH]}
        )
        assert response.status_code == 200, response.text
        served.extend(response.json()["predictions"])

    for item, want in zip(served, gap_rows.itertuples(index=False), strict=True):
        (row,) = db("SELECT * FROM predictions WHERE request_id = ?", (item["request_id"],))
        logged = json.loads(row["features"])
        assert row["timestamp"] == want.timestamp.isoformat()
        assert item["demand_level"]["source"] == "observed"
        for name in EXACT:
            assert logged[name] == getattr(want, name), (name, row["timestamp"])
        assert logged["recent_level"] == pytest.approx(want.recent_level, rel=1e-12)


def test_single_predict_matches_training_row(full_client, raw, frame, db):
    want = frame.iloc[len(frame) // 2]
    source = raw[raw["timestamp"] == want["timestamp"]].iloc[0]
    response = full_client.post("/predict", json=payload(source))
    assert response.status_code == 200, response.text
    (row,) = db(
        "SELECT features FROM predictions WHERE request_id = ?", (response.json()["request_id"],)
    )
    logged = json.loads(row["features"])
    for name in EXACT:
        assert logged[name] == want[name]
    assert logged["recent_level"] == pytest.approx(want["recent_level"], rel=1e-12)


def test_level_threshold_agrees_with_training(full_client, raw, frame):
    """At the start of the history, training drops the hours whose window
    holds fewer than LEVEL_MIN_HOURS counts. The service must switch from
    fallback to observed at the same hour training starts keeping rows.
    """
    in_frame = set(frame["timestamp"])
    first_kept = frame["timestamp"].min()
    early = raw[raw["timestamp"] <= first_kept]
    last_dropped = early[~early["timestamp"].isin(in_frame)].iloc[-1]
    first = raw[raw["timestamp"] == first_kept].iloc[0]

    dropped = full_client.post("/predict", json=payload(last_dropped)).json()["demand_level"]
    kept = full_client.post("/predict", json=payload(first)).json()["demand_level"]

    assert dropped["source"] == "fallback"
    assert dropped["hours_observed"] == LEVEL_MIN_HOURS - 1
    assert kept["source"] == "observed"
    assert kept["hours_observed"] == LEVEL_MIN_HOURS
