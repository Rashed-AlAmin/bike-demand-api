from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from demand_api import artifact
from demand_api.app import create_app
from demand_api.features import build_frame, load_raw
from demand_api.schemas import MAX_ACTUALS_BATCH
from demand_api.train import train

DATA = Path(__file__).resolve().parent.parent / "data" / "hour.csv"


@pytest.fixture(scope="session")
def trained_dir(tmp_path_factory) -> Path:
    """A model trained once per test run, so tests do not depend on artifacts/."""
    out = tmp_path_factory.mktemp("artifacts")
    train(DATA, out)
    return out


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    return load_raw(str(DATA))


@pytest.fixture(scope="session")
def frame(raw) -> pd.DataFrame:
    return build_frame(raw)


@pytest.fixture(scope="session")
def loaded(trained_dir) -> artifact.LoadedModel:
    return artifact.load(trained_dir)


@pytest.fixture
def model_dir(trained_dir, tmp_path) -> Path:
    """A private copy of the artifact that a test is free to damage."""
    target = tmp_path / "model"
    shutil.copytree(trained_dir, target)
    return target


@pytest.fixture
def db_path(tmp_path) -> Path:
    return tmp_path / "demand.db"


@pytest.fixture
def client(trained_dir, db_path):
    with TestClient(create_app(model_dir=trained_dir, db_path=db_path)) as test_client:
        yield test_client


@pytest.fixture
def db(db_path):
    """Read the database the way the monitoring job does: a separate connection."""

    def query(sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        try:
            return conn.execute(sql, params).fetchall()
        finally:
            conn.close()

    return query


def payload(row) -> dict:
    """The /predict body for one row of the raw history."""
    return {
        "timestamp": pd.Timestamp(row.timestamp).isoformat(),
        "is_holiday": bool(row.is_holiday),
        "weather": int(row.weather),
        "temp_c": float(row.temp_c),
        "feels_like_c": float(row.feels_like_c),
        "humidity_pct": float(row.humidity_pct),
        "wind_kmh": float(row.wind_kmh),
    }


def post_actuals(client: TestClient, history: pd.DataFrame) -> None:
    items = [
        {"timestamp": ts.isoformat(), "rentals": int(count)}
        for ts, count in zip(history["timestamp"], history["rentals"], strict=True)
    ]
    for start in range(0, len(items), MAX_ACTUALS_BATCH):
        response = client.post("/actuals", json={"items": items[start : start + MAX_ACTUALS_BATCH]})
        assert response.status_code == 200, response.text


SAMPLE = {
    "timestamp": "2012-03-05T08:00:00",
    "is_holiday": False,
    "weather": 1,
    "temp_c": 12.5,
    "feels_like_c": 11.0,
    "humidity_pct": 55.0,
    "wind_kmh": 14.0,
}
