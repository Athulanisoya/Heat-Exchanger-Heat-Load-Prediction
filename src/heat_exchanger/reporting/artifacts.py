"""Portable artifact metadata; no training imports."""

import hashlib
import importlib.metadata
import json
from pathlib import Path

RUNTIME_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "pyarrow")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def versions() -> dict:
    return {name: importlib.metadata.version(name) for name in RUNTIME_PACKAGES}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
