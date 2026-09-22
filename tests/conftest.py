from pathlib import Path
import subprocess
import sys
import pytest
from fastapi.testclient import TestClient
from apps.api.main import Settings, create_app
from heat_exchanger.inference.service import InferenceService
from heat_exchanger.reporting.artifacts import read_json

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts/legacy-v1"


@pytest.fixture(scope="session")
def reference(tmp_path_factory):
    """Run the hash-verified original on this runner; never overwrite golden fixtures."""
    output = tmp_path_factory.mktemp("platform-reference")
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/capture_baseline.py"), "--output", str(output)],
        check=True,
        capture_output=True,
        text=True,
    )
    return output, read_json(output / "baseline.json")


@pytest.fixture(scope="session")
def bundle():
    if not BUNDLE.exists():
        pytest.fail("Run python -m heat_exchanger.training before pytest")
    return BUNDLE


@pytest.fixture(scope="session")
def service(bundle):
    return InferenceService(bundle)


@pytest.fixture
def api(bundle):
    with TestClient(create_app(Settings(bundle, "test-only-key"))) as client:
        client.headers["X-API-Key"] = "test-only-key"
        yield client
