from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from apps.api.main import Settings, create_app
from heat_exchanger.inference.service import InferenceService

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts/legacy-v1"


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
