"""Versioned artifacts: a directory per version, an atomic `current` pointer, rollback."""

from __future__ import annotations

import json

import pytest

from demand_api import artifact, model


@pytest.fixture
def two_versions(frame, tmp_path):
    out = tmp_path / "artifacts"
    first = artifact.save(model.fit(frame.iloc[:3000]), {"note": "first"}, out)
    second = artifact.save(model.fit(frame.iloc[:4000]), {"note": "second"}, out)
    return out, first, second


def test_each_version_gets_its_own_directory_and_current_moves(two_versions):
    out, first, second = two_versions
    assert first["model_version"] != second["model_version"]
    for meta in (first, second):
        assert (out / meta["model_version"] / artifact.MODEL_FILE).is_file()
    assert artifact.current_version(out) == second["model_version"]
    assert second["previous_version"] == first["model_version"]
    assert first["previous_version"] is None
    assert artifact.load(out).version == second["model_version"]


def test_rollback_points_current_at_the_previous_version(two_versions):
    out, first, second = two_versions
    assert artifact.rollback(out) == first["model_version"]
    assert artifact.load(out).version == first["model_version"]
    # The newer version is kept, so the rollback can itself be undone.
    assert (out / second["model_version"]).is_dir()
    with pytest.raises(artifact.ArtifactError, match="no previous version"):
        artifact.rollback(out)


def test_saving_an_existing_version_does_not_rewrite_it(frame, tmp_path):
    out = tmp_path / "artifacts"
    estimator = model.fit(frame.iloc[:3000])
    first = artifact.save(estimator, {"note": "first"}, out)
    again = artifact.save(estimator, {"note": "again"}, out)
    assert again == first
    stored = json.loads((out / first["model_version"] / artifact.METADATA_FILE).read_text())
    assert stored["note"] == "first"
    assert {p.name for p in out.iterdir()} == {
        first["model_version"],
        artifact.CURRENT,
        artifact.HISTORY,
    }
    assert artifact.history(out) == [first["model_version"]]


def test_pointer_to_a_missing_version_is_refused(tmp_path):
    with pytest.raises(artifact.ArtifactError, match="no model version"):
        artifact.point_current(tmp_path, "abcdef123456")


def test_rollback_after_re_saving_an_old_version_goes_to_the_one_it_replaced(frame, tmp_path):
    # Save A, then B, then A again (deterministic training reproduces A). B was serving
    # before the last save, so a rollback must return to B, whatever A's frozen metadata says.
    out = tmp_path / "artifacts"
    estimator_a = model.fit(frame.iloc[:3000])
    a = artifact.save(estimator_a, {"note": "a"}, out)["model_version"]
    b = artifact.save(model.fit(frame.iloc[:4000]), {"note": "b"}, out)["model_version"]
    assert artifact.save(estimator_a, {"note": "a again"}, out)["model_version"] == a
    assert artifact.current_version(out) == a
    assert artifact.rollback(out) == b
    assert artifact.rollback(out) == a
    with pytest.raises(artifact.ArtifactError, match="no previous version"):
        artifact.rollback(out)
