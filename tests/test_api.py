from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

import pytest
from fastapi.testclient import TestClient
from apps.api.main import Settings, create_app
from heat_exchanger.domain.catalog import SCENARIO_IDS, ALGORITHM_IDS
from heat_exchanger.inference.service import InferenceService


@pytest.mark.parametrize("sid", SCENARIO_IDS)
@pytest.mark.parametrize("aid", ALGORITHM_IDS)
def test_predict_all_models(api, sid, aid):
    sample = api.get("/api/v1/samples", params={"scenario": sid, "seed": 42}).json()
    response = api.post(
        "/api/v1/predictions", json={"scenario": sid, "algorithm": aid, "inputs": sample["inputs"]}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["bundle_version"] == sample["bundle_version"]
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert body["lmtd_k"] > 0


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "extra",
        "string",
        "bool",
        "nan",
        "infinity",
        "scenario",
        "algorithm",
        "bounds",
        "lmtd",
    ],
)
def test_invalid_requests(api, mutation):
    inputs = api.get("/api/v1/samples", params={"scenario": "clean", "seed": 42}).json()["inputs"]
    payload = {"scenario": "clean", "algorithm": "linear_regression", "inputs": inputs}
    if mutation == "missing":
        del inputs["hot_inlet_temperature_k"]
    elif mutation == "extra":
        inputs["heat_load"] = 10
    elif mutation in ("string", "bool", "nan", "infinity", "bounds"):
        inputs["hot_inlet_temperature_k"] = {
            "string": "400",
            "bool": True,
            "nan": float("nan"),
            "infinity": float("inf"),
            "bounds": 1000.0,
        }[mutation]
    elif mutation == "lmtd":
        inputs["cold_inlet_temperature_k"] = 400.0
    else:
        payload[mutation] = "unknown"
    response = api.post(
        "/api/v1/predictions",
        content=json.dumps(payload),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert "request_id" in response.json()


def test_auth_and_reports(api):
    for key in ("", "incorrect"):
        assert api.get("/api/v1/catalog", headers={"X-API-Key": key}).status_code == 401
    assert api.get("/health/live", headers={"X-API-Key": ""}).status_code == 200
    catalog = api.get("/api/v1/catalog").json()
    assert len(catalog["scenarios"]) == 3
    assert len(api.get("/api/v1/models/metrics").json()["records"]) == 12
    info = api.get("/api/v1/dataset/summary").json()
    assert (info["rows"], info["columns"], info["missing_values"]) == (10000, 20, 0)
    assert len(api.get("/api/v1/dataset/rows").json()["rows"]) == 20
    assert api.get("/api/v1/dataset/rows?limit=101").status_code == 422
    assert api.get("/api/v1/dataset/rows?offset=-1").status_code == 422
    assert api.get("/api/v1/dataset/rows?offset=10000").json()["rows"] == []
    distributions = api.get("/api/v1/dataset/distributions").json()
    assert all(sum(s["counts"]) == 10000 for s in distributions["series"].values())


def test_extreme_legacy_prediction_is_preserved_and_flagged(api):
    sample = api.get("/api/v1/samples", params={"scenario": "clean", "seed": 42}).json()
    result = api.post(
        "/api/v1/predictions",
        json={"scenario": "clean", "algorithm": "linear_regression", "inputs": sample["inputs"]},
    ).json()
    bounds = api.get("/api/v1/dataset/summary").json()["target_ranges"]["hx_1_heat_load_kw"]
    assert result["heat_load_kw"] > bounds["max"]
    assert any("outside the dataset" in warning for warning in result["warnings"])


@pytest.mark.parametrize("problem", ["missing", "corrupt", "incompatible", "incomplete", "path"])
def test_bad_artifacts_unready(bundle, tmp_path, problem):
    target = tmp_path / "bundle"
    if problem != "missing":
        shutil.copytree(bundle, target)
        if problem == "corrupt":
            (target / "clean--ridge.joblib").write_bytes(b"broken")
        else:
            manifest = json.loads((target / "manifest.json").read_text())
            if problem == "incompatible":
                manifest["dependencies"]["scikit-learn"] = "0.0"
            elif problem == "incomplete":
                manifest["models"].pop("clean--ridge")
            else:
                manifest["checksums"]["../outside"] = "0" * 64
            (target / "manifest.json").write_text(json.dumps(manifest))
    with TestClient(create_app(Settings(target, "key"))) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 503
        assert client.get("/api/v1/catalog", headers={"X-API-Key": "key"}).status_code == 503


def test_missing_key_unready(bundle):
    with TestClient(create_app(Settings(bundle, ""))) as client:
        assert client.get("/health/ready").status_code == 503


def test_bounded_concurrent_cache(bundle):
    service = InferenceService(bundle)
    keys = list(service.manifest["models"]) * 3
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(service._load, keys))
    assert all(set(pair) == {"model", "scaler"} for pair in results)
    assert len(service._cache) <= 4


def test_unexpected_errors_are_sanitized(api, monkeypatch):
    def failure(*args):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(api.app.state.service, "catalog", failure)
    response = api.get("/api/v1/catalog")
    assert response.status_code == 500
    assert "secret detail" not in response.text


def test_runtime_imports_do_not_train():
    import ast

    root = Path(__file__).resolve().parents[1]
    for folder in [
        root / "apps",
        root / "src/heat_exchanger/inference",
        root / "src/heat_exchanger/domain",
    ]:
        for path in folder.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    assert "training" not in (node.module or "")
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    assert node.func.id != "train_models"
