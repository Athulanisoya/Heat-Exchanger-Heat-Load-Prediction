import importlib.util
from pathlib import Path
import sys
import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from heat_exchanger.domain.catalog import SCENARIO_IDS, ALGORITHM_IDS, SCENARIOS
from heat_exchanger.domain.physics import calculate_lmtd
from heat_exchanger.reporting.artifacts import read_json, sha256, versions
from heat_exchanger.training.pipeline import remove_outliers_iqr

ROOT = Path(__file__).resolve().parents[1]
BASELINE = read_json(ROOT / "tests/fixtures/baseline.json")


@pytest.mark.parametrize("sid", SCENARIO_IDS)
@pytest.mark.parametrize("aid", ALGORITHM_IDS)
def test_model_parity(service, sid, aid, reference):
    reference_path, baseline = reference
    scenario, model = SCENARIO_IDS[sid], ALGORITHM_IDS[aid]
    expected = next(
        r for r in baseline["records"] if r["scenario"] == scenario and r["model"] == model
    )
    actual = next(r for r in service.metrics if r["scenario"] == sid and r["algorithm"] == aid)
    np.testing.assert_allclose(
        [actual["r2"], actual["rmse_kw"], actual["mae_kw"]],
        list(expected["metrics"].values()),
        rtol=1e-8,
        atol=1e-6,
    )
    sample = service.sample(sid, 42)["inputs"]
    assert sample == {k.removesuffix("_noisy"): v for k, v in baseline["samples"][scenario].items()}
    result = service.predict(sid, aid, sample)
    np.testing.assert_allclose(
        result["heat_load_kw"], expected["sample_prediction"], rtol=1e-8, atol=1e-6
    )
    manual = {
        **sample,
        "hot_inlet_temperature_k": 450.0,
        "hot_outlet_temperature_k": 370.0,
        "cold_inlet_temperature_k": 300.0,
        "cold_outlet_temperature_k": 320.0,
    }
    np.testing.assert_allclose(
        service.predict(sid, aid, manual)["heat_load_kw"],
        expected["manual_prediction"],
        rtol=1e-8,
        atol=1e-6,
    )
    evaluation = service.evaluation(sid, aid)
    with np.load(reference_path / "baseline.npz") as arrays:
        key = f"{scenario}--{model}"
        np.testing.assert_allclose(
            evaluation["actual"], arrays[key + "--actual"], rtol=1e-8, atol=1e-6
        )
        np.testing.assert_allclose(
            evaluation["predicted"], arrays[key + "--predicted"], rtol=1e-8, atol=1e-6
        )
    assert (
        service.manifest["models"][f"{sid}--{aid}"]["features"] == SCENARIOS[scenario]["features"]
    )


def test_data_and_splits(service, reference):
    reference_path, baseline = reference
    assert baseline["splits"] == BASELINE["splits"]
    with np.load(reference_path / "baseline.npz") as arrays:
        np.testing.assert_allclose(
            service.data.to_numpy(), arrays["processed"], rtol=1e-8, atol=1e-6
        )
    assert versions() == BASELINE["dependencies"]
    assert (
        sha256(ROOT / "data/raw/heat_exchanger_dataset_with_missing.csv")
        == BASELINE["dataset_sha256"]
    )
    assert service.data.columns.tolist() == BASELINE["columns"]
    assert service.ranges == BASELINE["feature_ranges"]
    with np.load(ROOT / "tests/fixtures/baseline.npz") as arrays:
        np.testing.assert_allclose(
            service.data.to_numpy(), arrays["processed"], rtol=1e-8, atol=1e-6
        )
    for sid, scenario in SCENARIO_IDS.items():
        target = "hx_1_heat_load_kw" if sid == "clean" else "hx_1_heat_load_kw_noisy"
        frame = remove_outliers_iqr(service.data, target)
        train, test = train_test_split(frame.index.to_numpy(), test_size=0.2, random_state=42)
        assert BASELINE["splits"][scenario] == {
            "train": train.tolist(),
            "test": test.tolist(),
            "filtered": len(frame),
        }


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Frozen fixture was captured on Windows; same-runner parity is tested on every platform",
)
def test_frozen_windows_reference_is_unchanged(reference):
    reference_path, baseline = reference
    assert baseline["dependencies"] == BASELINE["dependencies"]
    for actual, expected in zip(baseline["records"], BASELINE["records"], strict=True):
        assert (actual["scenario"], actual["model"]) == (expected["scenario"], expected["model"])
        for key in ("sample_prediction", "manual_prediction"):
            np.testing.assert_allclose(actual[key], expected[key], rtol=1e-8, atol=1e-6)
        np.testing.assert_allclose(
            list(actual["metrics"].values()),
            list(expected["metrics"].values()),
            rtol=1e-8,
            atol=1e-6,
        )
    with (
        np.load(reference_path / "baseline.npz") as current,
        np.load(ROOT / "tests/fixtures/baseline.npz") as frozen,
    ):
        assert current.files == frozen.files
        for key in frozen.files:
            np.testing.assert_allclose(current[key], frozen[key], rtol=1e-8, atol=1e-6)


@pytest.mark.parametrize(
    "temperatures",
    [
        (400.0, 380.0, 300.0, 320.0),
        (400.0, 380.0, 300.0, 320.0000000000001),
        (450.0, 370.0, 300.0, 320.0),
    ],
)
def test_lmtd_unchanged(temperatures):
    spec = importlib.util.spec_from_file_location(
        "reference_physics", ROOT / "tests/reference/legacy_pipeline.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert calculate_lmtd(*temperatures) == module.calculate_lmtd(*temperatures)


@pytest.mark.parametrize("temperatures", [(300, 350, 300, 320), (400, 300, 300, 320)])
def test_invalid_temperature_difference(temperatures):
    with pytest.raises(ValueError, match="positive"):
        calculate_lmtd(*temperatures)
