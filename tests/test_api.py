from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from demand_api import artifact
from demand_api.app import create_app
from demand_api.features import FEATURES, LEVEL_MIN_HOURS, level_window
from demand_api.schemas import MAX_ACTUALS_BATCH, MAX_PREDICT_BATCH
from tests.conftest import SAMPLE

SAMPLE_HOUR = datetime.fromisoformat(SAMPLE["timestamp"])


def metric(client: TestClient, name: str, labels: str = "") -> float:
    """Read one sample from /metrics; 0.0 when the series does not exist yet."""
    text = client.get("/metrics").text
    match = re.search(rf"^{re.escape(name + labels)} (\S+)$", text, flags=re.MULTILINE)
    return float(match.group(1)) if match else 0.0


def actual_items(hours: list[datetime], rentals: int = 100) -> dict:
    return {"items": [{"timestamp": h.isoformat(), "rentals": rentals} for h in hours]}


# --- prediction and logging -------------------------------------------------


def test_empty_store_uses_the_fallback_level_and_says_so(client, loaded, db):
    response = client.post("/predict", json=SAMPLE)
    assert response.status_code == 200, response.text
    body = response.json()

    fallback = loaded.metadata["fallback_level"]
    assert body["demand_level"] == {"value": fallback, "source": "fallback", "hours_observed": 0}
    assert body["model_version"] == loaded.version
    assert body["predicted_rentals"] > 0

    (row,) = db("SELECT * FROM predictions")
    assert row["request_id"] == body["request_id"]
    assert row["level_source"] == "fallback"
    assert row["model_version"] == loaded.version
    assert row["timestamp"] == "2012-03-05T08:00:00"
    assert row["prediction"] == body["predicted_rentals"]
    features = json.loads(row["features"])
    assert list(features) == FEATURES
    assert features["recent_level"] == fallback
    assert datetime.fromisoformat(row["logged_at"]).utcoffset() == timedelta(0)
    assert metric(client, "demand_api_fallback_level_predictions_total") == 1.0


def test_level_switches_to_observed_at_the_minimum_hours(client, db):
    _, end = level_window(SAMPLE_HOUR)
    hours = [end - timedelta(hours=i) for i in range(LEVEL_MIN_HOURS)]

    client.post("/actuals", json=actual_items(hours[:-1], rentals=40))
    short = client.post("/predict", json=SAMPLE).json()
    assert short["demand_level"]["source"] == "fallback"
    assert short["demand_level"]["hours_observed"] == LEVEL_MIN_HOURS - 1

    client.post("/actuals", json=actual_items(hours[-1:], rentals=40))
    enough = client.post("/predict", json=SAMPLE).json()
    assert enough["demand_level"] == {
        "value": 40.0,
        "source": "observed",
        "hours_observed": LEVEL_MIN_HOURS,
    }
    assert metric(client, "demand_api_fallback_level_predictions_total") == 1.0
    sources = [r["level_source"] for r in db("SELECT level_source FROM predictions ORDER BY rowid")]
    assert sources == ["fallback", "observed"]


def test_actuals_outside_the_window_do_not_count(client):
    start, end = level_window(SAMPLE_HOUR)
    # The last 24 hours before the predicted hour are not yet known in
    # production, and anything at or before the window start is too old.
    too_recent = [end + timedelta(hours=i) for i in range(1, 25)]
    too_old = [start - timedelta(hours=i) for i in range(0, 100)]
    client.post("/actuals", json=actual_items(too_recent + too_old))
    level = client.post("/predict", json=SAMPLE).json()["demand_level"]
    assert level["source"] == "fallback"
    assert level["hours_observed"] == 0


def test_the_level_changes_the_prediction(client):
    """Guards against the level being computed and then not passed to the model."""
    low = client.post("/predict", json=SAMPLE).json()
    _, end = level_window(SAMPLE_HOUR)
    hours = [end - timedelta(hours=i) for i in range(LEVEL_MIN_HOURS)]
    client.post("/actuals", json=actual_items(hours, rentals=400))
    high = client.post("/predict", json=SAMPLE).json()
    assert high["demand_level"]["value"] == 400.0
    assert high["predicted_rentals"] > low["predicted_rentals"]


def test_timestamp_is_truncated_to_the_hour(client, db):
    body = client.post("/predict", json={**SAMPLE, "timestamp": "2012-03-05T08:47:31.5"}).json()
    assert body["timestamp"] == "2012-03-05T08:00:00"
    (row,) = db("SELECT timestamp, features FROM predictions")
    assert row["timestamp"] == "2012-03-05T08:00:00"
    assert json.loads(row["features"])["hour"] == 8


def test_working_day_is_derived_not_supplied(client, db):
    monday = client.post("/predict", json=SAMPLE).json()
    holiday = client.post("/predict", json={**SAMPLE, "is_holiday": True}).json()
    saturday = client.post("/predict", json={**SAMPLE, "timestamp": "2012-03-10T08:00:00"}).json()
    flags = {}
    for name, item in [("monday", monday), ("holiday", holiday), ("saturday", saturday)]:
        (row,) = db("SELECT features FROM predictions WHERE request_id = ?", (item["request_id"],))
        flags[name] = json.loads(row["features"])["is_working_day"]
    assert flags == {"monday": 1, "holiday": 0, "saturday": 0}


# --- validation -------------------------------------------------------------


@pytest.mark.parametrize(
    "timestamp",
    ["2012-03-05T08:00:00Z", "2012-03-05T08:00:00+00:00", "2012-03-05T08:00:00+06:00"],
)
def test_timezone_aware_timestamp_is_rejected(client, db, timestamp):
    response = client.post("/predict", json={**SAMPLE, "timestamp": timestamp})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "timestamp"]
    assert db("SELECT COUNT(*) FROM predictions")[0][0] == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("weather", 0),
        ("weather", 5),
        ("weather", 2.5),
        ("temp_c", 80),
        ("temp_c", -90),
        ("feels_like_c", 120),
        ("humidity_pct", -1),
        ("humidity_pct", 100.5),
        ("wind_kmh", -0.1),
        ("wind_kmh", 400),
        ("is_holiday", "maybe"),
        ("is_holiday", 1),
        ("timestamp", "1012-03-05T08:00:00"),
        ("timestamp", "not a time"),
    ],
)
def test_out_of_range_input_is_rejected(client, db, field, value):
    response = client.post("/predict", json={**SAMPLE, field: value})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]
    assert db("SELECT COUNT(*) FROM predictions")[0][0] == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [("weather", 1), ("weather", 4), ("humidity_pct", 0), ("humidity_pct", 100), ("wind_kmh", 0)],
)
def test_range_edges_are_accepted(client, field, value):
    assert client.post("/predict", json={**SAMPLE, field: value}).status_code == 200


def test_missing_and_unknown_fields_are_rejected(client):
    missing = {k: v for k, v in SAMPLE.items() if k != "wind_kmh"}
    assert client.post("/predict", json=missing).status_code == 422
    # A caller sending `recent_level` should learn that the service owns it.
    assert client.post("/predict", json={**SAMPLE, "recent_level": 50}).status_code == 422


# --- batch ------------------------------------------------------------------


def test_batch_equals_singles(client, db):
    _, end = level_window(SAMPLE_HOUR)
    client.post(
        "/actuals", json=actual_items([end - timedelta(hours=i) for i in range(100)], rentals=77)
    )
    items = [
        SAMPLE,
        {**SAMPLE, "timestamp": "2012-03-05T17:00:00", "weather": 3, "temp_c": 4.0},
        {**SAMPLE, "timestamp": "2012-03-06T13:00:00", "is_holiday": True},
        {**SAMPLE, "timestamp": "2012-06-01T03:00:00"},  # no actuals here: fallback
        SAMPLE,
    ]
    singles = [client.post("/predict", json=item).json() for item in items]
    response = client.post("/predict/batch", json={"items": items})
    assert response.status_code == 200, response.text
    batch = response.json()["predictions"]

    def comparable(item: dict) -> dict:
        return {k: v for k, v in item.items() if k not in ("request_id", "predicted_rentals")}

    assert [comparable(b) for b in batch] == [comparable(s) for s in singles]
    assert [b["predicted_rentals"] for b in batch] == pytest.approx(
        [s["predicted_rentals"] for s in singles], rel=1e-12
    )
    assert [b["demand_level"]["source"] for b in batch] == [
        "observed", "observed", "observed", "fallback", "observed",
    ]  # fmt: skip

    ids = [item["request_id"] for item in singles + batch]
    assert len(set(ids)) == len(ids)
    assert db("SELECT COUNT(*) FROM predictions")[0][0] == len(ids)
    for single, batched in zip(singles, batch, strict=True):
        rows = db(
            "SELECT timestamp, features, level_source FROM predictions WHERE request_id IN (?, ?)",
            (single["request_id"], batched["request_id"]),
        )
        assert tuple(rows[0]) == tuple(rows[1])


def test_batch_size_is_bounded(client, db):
    assert client.post("/predict/batch", json={"items": []}).status_code == 422
    too_many = {"items": [SAMPLE] * (MAX_PREDICT_BATCH + 1)}
    assert client.post("/predict/batch", json=too_many).status_code == 422
    assert db("SELECT COUNT(*) FROM predictions")[0][0] == 0
    at_limit = client.post("/predict/batch", json={"items": [SAMPLE] * MAX_PREDICT_BATCH})
    assert at_limit.status_code == 200
    assert db("SELECT COUNT(*) FROM predictions")[0][0] == MAX_PREDICT_BATCH


def test_one_bad_item_rejects_the_whole_batch(client, db):
    response = client.post("/predict/batch", json={"items": [SAMPLE, {**SAMPLE, "weather": 9}]})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "items", 1, "weather"]
    assert db("SELECT COUNT(*) FROM predictions")[0][0] == 0


# --- actuals ----------------------------------------------------------------


def test_actuals_upsert_is_idempotent(client, db):
    body = {
        "items": [
            {"timestamp": "2012-03-01T10:00:00", "rentals": 120},
            {"timestamp": "2012-03-01T11:00:00", "rentals": 95},
        ]
    }
    assert client.post("/actuals", json=body).json() == {"stored": 2}
    first = [tuple(r) for r in db("SELECT timestamp, rentals FROM actuals ORDER BY timestamp")]
    assert client.post("/actuals", json=body).json() == {"stored": 2}
    again = [tuple(r) for r in db("SELECT timestamp, rentals FROM actuals ORDER BY timestamp")]
    assert first == again == [("2012-03-01T10:00:00", 120), ("2012-03-01T11:00:00", 95)]


def test_a_corrected_actual_replaces_the_earlier_one(client, db):
    client.post("/actuals", json={"items": [{"timestamp": "2012-03-01T10:00:00", "rentals": 120}]})
    client.post("/actuals", json={"items": [{"timestamp": "2012-03-01T10:00:00", "rentals": 131}]})
    rows = db("SELECT timestamp, rentals, received_at FROM actuals")
    assert [(r["timestamp"], r["rentals"]) for r in rows] == [("2012-03-01T10:00:00", 131)]
    assert datetime.fromisoformat(rows[0]["received_at"]).utcoffset() == timedelta(0)


@pytest.mark.parametrize(
    "item",
    [
        {"timestamp": "2012-03-01T10:30:00", "rentals": 5},  # not an hourly bucket
        {"timestamp": "2012-03-01T10:00:00Z", "rentals": 5},
        {"timestamp": "2012-03-01T10:00:00", "rentals": -1},
        {"timestamp": "2012-03-01T10:00:00", "rentals": 5.5},
        {"timestamp": "2012-03-01T10:00:00"},
    ],
)
def test_bad_actuals_are_rejected_and_nothing_is_stored(client, db, item):
    good = {"timestamp": "2012-03-01T09:00:00", "rentals": 5}
    assert client.post("/actuals", json={"items": [good, item]}).status_code == 422
    assert db("SELECT COUNT(*) FROM actuals")[0][0] == 0


def test_actuals_batch_is_bounded(client):
    hours = [SAMPLE_HOUR + timedelta(hours=i) for i in range(MAX_ACTUALS_BATCH + 1)]
    assert client.post("/actuals", json=actual_items(hours)).status_code == 422
    assert client.post("/actuals", json=actual_items(hours[:-1])).status_code == 200
    assert client.post("/actuals", json={"items": []}).status_code == 422


# --- model artifact, health, readiness --------------------------------------


def test_ready_and_model_report_the_loaded_artifact(client, loaded):
    assert client.get("/health").json() == {"status": "ok"}
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready", "reason": None, "model_version": loaded.version}
    info = client.get("/model").json()
    assert info["model_version"] == loaded.version == loaded.metadata["model_sha256"][:12]
    assert info["metadata"] == loaded.metadata


def assert_degraded(client: TestClient, reason_part: str) -> None:
    assert client.get("/health").status_code == 200  # alive, so not restarted in a loop
    ready = client.get("/ready")
    assert ready.status_code == 503
    assert ready.json()["status"] == "unavailable"
    assert reason_part in ready.json()["reason"]
    for path, body in [("/predict", SAMPLE), ("/predict/batch", {"items": [SAMPLE]})]:
        response = client.post(path, json=body)
        assert response.status_code == 503
        assert reason_part in response.json()["detail"]
    assert client.get("/model").status_code == 503
    # Ground truth must keep accumulating while the model is out.
    stored = client.post(
        "/actuals", json={"items": [{"timestamp": "2012-03-01T10:00:00", "rentals": 1}]}
    )
    assert stored.status_code == 200


def test_tampered_model_file_is_refused(model_dir, db_path, db):
    with (model_dir / artifact.CURRENT / artifact.MODEL_FILE).open("ab") as handle:
        handle.write(b"\x00")
    with TestClient(create_app(model_dir=model_dir, db_path=db_path)) as client:
        assert_degraded(client, "checksum mismatch")
        assert db("SELECT COUNT(*) FROM predictions")[0][0] == 0
        labels = '{method="POST",route="/predict",status="503"}'
        assert metric(client, "demand_api_requests_total", labels) == 1.0


def test_missing_model_does_not_stop_the_app(tmp_path, db_path):
    with TestClient(create_app(model_dir=tmp_path / "nowhere", db_path=db_path)) as client:
        assert_degraded(client, "no model artifact")


def test_metadata_without_checksum_is_refused(model_dir, db_path):
    path = model_dir / artifact.CURRENT / artifact.METADATA_FILE
    metadata = json.loads(path.read_text())
    del metadata["model_sha256"]
    path.write_text(json.dumps(metadata))
    with TestClient(create_app(model_dir=model_dir, db_path=db_path)) as client:
        assert_degraded(client, "unreadable metadata")


def test_model_trained_on_other_features_is_refused(model_dir, db_path):
    path = model_dir / artifact.CURRENT / artifact.METADATA_FILE
    metadata = json.loads(path.read_text())
    metadata["features"] = ["month", *metadata["features"][:-1]]
    path.write_text(json.dumps(metadata))
    with TestClient(create_app(model_dir=model_dir, db_path=db_path)) as client:
        assert_degraded(client, "different feature list")


def test_configuration_comes_from_the_environment(trained_dir, tmp_path, monkeypatch):
    target = tmp_path / "from-env" / "demand.db"
    monkeypatch.setenv("MODEL_DIR", str(trained_dir))
    monkeypatch.setenv("DB_PATH", str(target))
    with TestClient(create_app()) as client:
        assert client.get("/ready").status_code == 200
        assert client.post("/predict", json=SAMPLE).status_code == 200
    assert target.is_file()


# --- metrics ----------------------------------------------------------------


def test_metrics_count_requests_by_route_and_status(client):
    client.post("/predict", json=SAMPLE)
    client.post("/predict", json=SAMPLE)
    client.post("/predict", json={**SAMPLE, "weather": 9})
    client.post("/predict/batch", json={"items": [SAMPLE, SAMPLE, SAMPLE]})
    client.get("/definitely/not/a/route")

    def count(route: str, status: str, method: str = "POST") -> float:
        labels = f'{{method="{method}",route="{route}",status="{status}"}}'
        return metric(client, "demand_api_requests_total", labels)

    assert count("/predict", "200") == 2.0
    assert count("/predict", "422") == 1.0
    assert count("/predict/batch", "200") == 1.0
    assert count("unmatched", "404", method="GET") == 1.0
    assert metric(client, "demand_api_predicted_rentals_count") == 5.0
    assert metric(client, "demand_api_fallback_level_predictions_total") == 5.0
    latency = 'demand_api_request_duration_seconds_count{method="POST",route="/predict"}'
    assert metric(client, latency) == 3.0
    assert client.get("/metrics").headers["content-type"].startswith("text/plain")


# --- concurrency ------------------------------------------------------------


def test_concurrent_requests_are_all_logged(client, db):
    def one(i: int) -> int:
        hour = SAMPLE_HOUR + timedelta(hours=i)
        posted = client.post("/actuals", json=actual_items([hour - timedelta(days=2)], rentals=i))
        predicted = client.post("/predict", json={**SAMPLE, "timestamp": hour.isoformat()})
        return max(posted.status_code, predicted.status_code)

    with ThreadPoolExecutor(max_workers=16) as pool:
        statuses = list(pool.map(one, range(200)))

    assert set(statuses) == {200}
    assert db("SELECT COUNT(*) FROM predictions")[0][0] == 200
    assert db("SELECT COUNT(DISTINCT request_id) FROM predictions")[0][0] == 200
    assert db("SELECT COUNT(*) FROM actuals")[0][0] == 200
