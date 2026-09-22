"""Run the untouched reference implementation, independently of the new trainer."""

import importlib.util
import argparse
import hashlib
import platform
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from heat_exchanger.reporting.artifacts import sha256, versions, write_json

ROOT = Path(__file__).resolve().parents[1]
reference_bytes = (ROOT / "tests/reference/legacy_pipeline.py").read_bytes()
reference_blob = hashlib.sha1(
    f"blob {len(reference_bytes)}\0".encode() + reference_bytes
).hexdigest()
if reference_blob != "d5e9555959db92bea54e72a65aff6b86b61798be":
    raise RuntimeError("Reference pipeline no longer matches the original Git blob")
spec = importlib.util.spec_from_file_location(
    "legacy_pipeline", ROOT / "tests/reference/legacy_pipeline.py"
)
legacy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = legacy
spec.loader.exec_module(legacy)


def capture(out=ROOT / "tests/fixtures"):
    data_path = ROOT / "data/raw/heat_exchanger_dataset_with_missing.csv"
    data = legacy.preprocess_dataset(data_path)
    artifacts = legacy.train_models(data)
    arrays = {"processed": data.to_numpy()}
    records = []
    samples = {}
    splits = {}
    for scenario in legacy.SCENARIOS:
        sample = legacy.get_sample_row(artifacts, scenario, seed=42)
        samples[scenario] = sample
        target = legacy.CLEAN_TARGET if scenario == "Clean Data" else legacy.NOISY_TARGET
        frame = legacy.remove_outliers_iqr(data, target)
        train, test = train_test_split(frame.index.to_numpy(), test_size=0.2, random_state=42)
        splits[scenario] = {"train": train.tolist(), "test": test.tolist(), "filtered": len(frame)}
        for model in legacy.MODEL_BUILDERS:
            fitted = artifacts.models[scenario, model]
            key = f"{scenario}--{model}"
            arrays[key + "--actual"] = fitted.y_test
            arrays[key + "--predicted"] = fitted.y_pred
            manual = dict(sample)
            temps = legacy.get_temperature_features(scenario)
            for name, value in zip(temps, [450.0, 370.0, 300.0, 320.0]):
                manual[name] = value
            records.append(
                {
                    "scenario": scenario,
                    "model": model,
                    "metrics": fitted.metrics,
                    "sample_prediction": legacy.predict_heat_load(
                        artifacts, scenario, model, sample
                    ),
                    "manual_prediction": legacy.predict_heat_load(
                        artifacts, scenario, model, manual
                    ),
                }
            )
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "baseline.npz", **arrays)
    write_json(
        out / "baseline.json",
        {
            "source_commit": "76dec22326e815f5d8a77d437f1aca551e512af7",
            "dataset_sha256": sha256(data_path),
            "dependencies": versions(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "reference_blob": reference_blob,
            "samples": samples,
            "splits": splits,
            "records": records,
            "columns": data.columns.tolist(),
            "feature_ranges": artifacts.feature_ranges,
        },
    )
    print(f"Captured {len(records)} reference models, {len(data)} processed rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "tests/fixtures")
    capture(parser.parse_args().output)
