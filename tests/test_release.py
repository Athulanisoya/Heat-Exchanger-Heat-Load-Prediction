import hashlib
import io
from pathlib import Path
import zipfile

import pytest

from scripts import fetch_bundle
from scripts.package_bundle import package
from heat_exchanger.inference.service import InferenceService


def test_bundle_archive_roundtrip(bundle, tmp_path, monkeypatch):
    archive = tmp_path / "models.zip"
    package(bundle, archive)
    payload = archive.read_bytes()
    monkeypatch.setattr(fetch_bundle, "urlopen", lambda *args, **kwargs: io.BytesIO(payload))
    target = tmp_path / "downloaded"
    fetch_bundle.fetch(
        "https://github.com/owner/repo/releases/download/models-v1.0.0/models.zip",
        hashlib.sha256(payload).hexdigest(),
        target,
    )
    assert InferenceService(target).version == InferenceService(bundle).version
    with pytest.raises(FileExistsError):
        fetch_bundle.fetch(
            "https://github.com/owner/repo/releases/download/models-v1.0.0/models.zip",
            hashlib.sha256(payload).hexdigest(),
            target,
        )


@pytest.mark.parametrize("member", ["../escape.joblib", "folder/model.joblib", "C:\\model.joblib"])
def test_archive_paths_rejected(tmp_path, monkeypatch, member):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr(member, b"untrusted")
    payload = data.getvalue()
    monkeypatch.setattr(fetch_bundle, "urlopen", lambda *args, **kwargs: io.BytesIO(payload))
    with pytest.raises(ValueError, match="flat"):
        fetch_bundle.fetch(
            "https://github.com/owner/repo/releases/download/v1/model.zip",
            hashlib.sha256(payload).hexdigest(),
            tmp_path / "bundle",
        )
    assert not (tmp_path / "bundle").exists()


def test_archive_digest_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(
        fetch_bundle, "urlopen", lambda *args, **kwargs: io.BytesIO(b"wrong bundle")
    )
    with pytest.raises(ValueError, match="checksum"):
        fetch_bundle.fetch(
            "https://github.com/owner/repo/releases/download/v1/model.zip",
            "0" * 64,
            tmp_path / "bundle",
        )


def test_frontend_dependency_boundary():
    root = Path(__file__).resolve().parents[1]
    requirements = (root / "apps/streamlit/requirements.txt").read_text()
    assert "scikit-learn" not in requirements
    assert "jupyter" not in requirements
    assert "fastapi" not in requirements
