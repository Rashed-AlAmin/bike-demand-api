"""Saving and loading the trained model, with versions and a `current` pointer.

A joblib file is a pickle, and unpickling runs code. The loader therefore
checks the file's SHA-256 against the value recorded at training time and
refuses to open anything else.

Layout of a model directory:

    artifacts/
        5d8a029e0318/        one directory per model version, never overwritten
            model.joblib
            metadata.json    frozen at first save
        current -> 5d8a029e0318
        history.json         every version `current` has pointed at, oldest first

`current` is a relative symlink, replaced with os.replace so a reader sees
either the old or the new target, never a missing one. Rollback walks back
through history.json, not through a version's metadata: a version can be saved
again later (training is deterministic), and its frozen metadata would then
name the wrong predecessor.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
CURRENT = "current"
HISTORY = "history.json"


class ArtifactError(RuntimeError):
    """The model artifact is missing, incomplete or does not match its checksum."""


@dataclass(frozen=True)
class LoadedModel:
    estimator: Any
    metadata: dict[str, Any]

    @property
    def version(self) -> str:
        return self.metadata["model_version"]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_version(directory: Path) -> str | None:
    """The version `current` points to, or None when there is no pointer."""
    pointer = directory / CURRENT
    return os.readlink(pointer) if pointer.is_symlink() else None


def history(directory: Path) -> list[str]:
    """Versions `current` has pointed at, oldest first; the last is the current one."""
    path = directory / HISTORY
    return json.loads(path.read_text()) if path.is_file() else []


def _write_history(directory: Path, versions: list[str]) -> None:
    temporary = directory / f".{HISTORY}.{os.getpid()}"
    temporary.write_text(json.dumps(versions, indent=1) + "\n")
    os.replace(temporary, directory / HISTORY)


def _switch(directory: Path, version: str) -> None:
    if not (directory / version / METADATA_FILE).is_file():
        raise ArtifactError(f"no model version {version} in {directory}")
    temporary = directory / f".{CURRENT}.{os.getpid()}"
    temporary.unlink(missing_ok=True)
    os.symlink(version, temporary)
    os.replace(temporary, directory / CURRENT)


def point_current(directory: Path, version: str) -> None:
    """Switch `current` to `version` atomically and record the switch."""
    _switch(directory, version)
    versions = history(directory)
    if not versions:  # a directory from before the history file: keep what was current
        versions = [v for v in [current_version(directory)] if v and v != version]
    if not versions or versions[-1] != version:
        _write_history(directory, [*versions, version])


def save(estimator: Any, metadata: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Write a new version directory and point `current` at it.

    A version that already exists (training is deterministic) is not
    rewritten; `current` is pointed at it. The saved files are read back
    through `load` (checksum included) before `current` moves, so a version
    that cannot be loaded never becomes current.
    """
    directory.mkdir(parents=True, exist_ok=True)
    previous = current_version(directory)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=directory))
    staging.chmod(0o755)  # mkdtemp makes it private; the service may run as another user
    try:
        joblib.dump(estimator, staging / MODEL_FILE)
        checksum = sha256_of(staging / MODEL_FILE)
        version = checksum[:12]
        metadata = {
            **metadata,
            "model_sha256": checksum,
            "model_version": version,
            "previous_version": previous if previous != version else None,
        }
        target = directory / version
        if target.exists():
            metadata = json.loads((target / METADATA_FILE).read_text())
        else:
            (staging / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n")
            os.rename(staging, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    load(target)
    point_current(directory, version)
    return {**metadata, "previous_version": previous if previous != version else None}


def rollback(directory: Path) -> str:
    """Point `current` back at the version the current one replaced.

    Repeated rollbacks keep walking back through the history.
    """
    version = current_version(directory)
    if version is None:
        raise ArtifactError(f"no current model in {directory}")
    versions = history(directory)
    if not versions or versions[-1] != version:  # pointer moved outside this module
        versions = [*versions, version]
    if len(versions) < 2:
        raise ArtifactError(f"model {version} has no previous version to roll back to")
    previous = versions[-2]
    _switch(directory, previous)
    _write_history(directory, versions[:-1])
    return previous


def load(directory: Path) -> LoadedModel:
    """Load `directory/current` if the pointer exists, else the files in `directory`."""
    if (directory / CURRENT).exists():
        directory = (directory / CURRENT).resolve()
    model_path = directory / MODEL_FILE
    metadata_path = directory / METADATA_FILE
    if not model_path.is_file() or not metadata_path.is_file():
        raise ArtifactError(f"no model artifact in {directory}")
    try:
        metadata = json.loads(metadata_path.read_text())
        expected = metadata["model_sha256"]
    except (json.JSONDecodeError, KeyError) as exc:
        raise ArtifactError(f"unreadable metadata in {directory}") from exc
    actual = sha256_of(model_path)
    if actual != expected:
        raise ArtifactError(
            f"checksum mismatch for {model_path}: expected {expected}, got {actual}"
        )
    return LoadedModel(estimator=joblib.load(model_path), metadata=metadata)
