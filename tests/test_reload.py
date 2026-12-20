"""Hot reload of a new model version through POST /admin/reload."""

from __future__ import annotations

import json
import shutil

import pytest
from fastapi.testclient import TestClient

from demand_api import artifact, model
from demand_api.app import create_app
from tests.conftest import SAMPLE

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def versions_dir(trained_dir, tmp_path):
    """A model directory with the trained version as current, symlink layout intact."""
    out = tmp_path / "artifacts"
    shutil.copytree(trained_dir, out, symlinks=True)
    return out


def add_version(out, frame, rows: int) -> str:
    current = json.loads((out / artifact.CURRENT / artifact.METADATA_FILE).read_text())
    keep = {k: v for k, v in current.items() if k not in ("model_sha256", "model_version")}
    return artifact.save(model.fit(frame.iloc[:rows]), keep, out)["model_version"]


def test_reload_is_absent_without_a_configured_token(versions_dir, db_path, monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    with TestClient(create_app(model_dir=versions_dir, db_path=db_path)) as client:
        assert client.post("/admin/reload", headers=AUTH).status_code == 404


@pytest.mark.parametrize(
    "headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN}]
)
def test_reload_needs_the_token(versions_dir, db_path, headers):
    app = create_app(model_dir=versions_dir, db_path=db_path, admin_token=TOKEN)
    with TestClient(app) as client:
        assert client.post("/admin/reload", headers=headers).status_code == 401


def test_reload_swaps_in_the_new_current_version(versions_dir, db_path, frame, loaded):
    app = create_app(model_dir=versions_dir, db_path=db_path, admin_token=TOKEN)
    with TestClient(app) as client:
        assert client.post("/predict", json=SAMPLE).json()["model_version"] == loaded.version
        new = add_version(versions_dir, frame, 4000)
        # Written to disk but not yet loaded: the service keeps the old model.
        assert client.post("/predict", json=SAMPLE).json()["model_version"] == loaded.version
        response = client.post("/admin/reload", headers=AUTH)
        assert response.status_code == 200, response.text
        assert response.json() == {"model_version": new, "previous_version": loaded.version}
        assert client.get("/ready").json()["model_version"] == new
        assert client.post("/predict", json=SAMPLE).json()["model_version"] == new

        artifact.rollback(versions_dir)
        assert client.post("/admin/reload", headers=AUTH).json()["model_version"] == loaded.version
        assert client.post("/predict", json=SAMPLE).json()["model_version"] == loaded.version


def test_a_bad_new_version_is_refused_and_the_old_one_keeps_serving(
    versions_dir, db_path, frame, loaded
):
    app = create_app(model_dir=versions_dir, db_path=db_path, admin_token=TOKEN)
    with TestClient(app) as client:
        new = add_version(versions_dir, frame, 4000)
        with (versions_dir / new / artifact.MODEL_FILE).open("ab") as handle:
            handle.write(b"\x00")
        response = client.post("/admin/reload", headers=AUTH)
        assert response.status_code == 409
        assert "checksum mismatch" in response.json()["detail"]
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["model_version"] == loaded.version
        assert client.post("/predict", json=SAMPLE).json()["model_version"] == loaded.version


def test_reload_brings_up_a_service_that_started_without_a_model(tmp_path, db_path, frame, loaded):
    out = tmp_path / "artifacts"
    app = create_app(model_dir=out, db_path=db_path, admin_token=TOKEN)
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 503
        keep = {
            k: v for k, v in loaded.metadata.items() if k not in ("model_sha256", "model_version")
        }
        artifact.save(model.fit(frame.iloc[:4000]), keep, out)
        assert client.post("/admin/reload", headers=AUTH).status_code == 200
        assert client.get("/ready").status_code == 200


def test_a_refused_version_does_not_stay_current_across_a_restart(
    versions_dir, db_path, frame, loaded
):
    app = create_app(model_dir=versions_dir, db_path=db_path, admin_token=TOKEN)
    with TestClient(app) as client:
        new = add_version(versions_dir, frame, 4000)
        with (versions_dir / new / artifact.MODEL_FILE).open("ab") as handle:
            handle.write(b"\x00")
        assert client.post("/admin/reload", headers=AUTH).status_code == 409
    assert artifact.current_version(versions_dir) == loaded.version
    restarted = create_app(model_dir=versions_dir, db_path=db_path, admin_token=TOKEN)
    with TestClient(restarted) as client:
        assert client.get("/ready").status_code == 200
        assert client.get("/ready").json()["model_version"] == loaded.version
