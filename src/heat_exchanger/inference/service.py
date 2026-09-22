"""Read-only inference. Never imports the training package."""

from collections import OrderedDict
from pathlib import Path
from threading import RLock, BoundedSemaphore
from types import SimpleNamespace
import platform

import joblib
import numpy as np
import pandas as pd

from heat_exchanger.domain.catalog import (
    ALGORITHM_IDS,
    SCENARIO_IDS,
    SCENARIOS,
    FEATURE_LABELS,
    LEGACY_WARNING,
    SAMPLE_WARNINGS,
)
from heat_exchanger.domain.physics import (
    get_manual_input_features,
    get_sample_row,
    build_model_inputs,
    calculate_lmtd_from_inputs,
)
from heat_exchanger.reporting.artifacts import read_json, sha256, versions


class ArtifactError(RuntimeError):
    pass


class InferenceService:
    def __init__(self, directory: Path):
        self.directory = directory.resolve()
        self._lock = RLock()
        self._slots = BoundedSemaphore(1)
        self._cache = OrderedDict()
        self._validate()
        self.version = self.manifest["version"]
        self.ranges = read_json(self.directory / "ranges.json")
        self.metrics = read_json(self.directory / "metrics.json")
        self.data = pd.read_parquet(self.directory / "processed.parquet")
        self.target_ranges = {
            target: (float(self.data[target].min()), float(self.data[target].max()))
            for target in {config["target"] for config in SCENARIOS.values()}
        }
        self._load("clean--linear_regression")

    def _validate(self):
        try:
            self.manifest = read_json(self.directory / "manifest.json")
            manifest = self.manifest
            if manifest["schema_version"] != 1 or manifest["dependencies"] != versions():
                raise ValueError("Artifact schema or dependencies do not match")
            if manifest["python"].split(".")[:2] != platform.python_version().split(".")[:2]:
                raise ValueError("Python minor version does not match")
            expected = {f"{s}--{a}" for s in SCENARIO_IDS for a in ALGORITHM_IDS}
            if set(manifest["models"]) != expected:
                raise ValueError("Incomplete model catalog")
            required = {"processed.parquet", "ranges.json", "metrics.json"}
            for key, entry in manifest["models"].items():
                scenario = SCENARIO_IDS[key.split("--")[0]]
                if (
                    entry["features"] != SCENARIOS[scenario]["features"]
                    or entry["target"] != SCENARIOS[scenario]["target"]
                ):
                    raise ValueError("Model feature/target mismatch")
                required.update([entry["model"], entry["evaluation"]])
            if set(manifest["checksums"]) != required:
                raise ValueError("Incomplete checksum inventory")
            for filename, checksum in manifest["checksums"].items():
                path = (self.directory / filename).resolve()
                if path.parent != self.directory or sha256(path) != checksum:
                    raise ValueError("Artifact integrity check failed")
        except Exception as exc:
            raise ArtifactError("Artifact bundle is missing, incompatible, or corrupt") from exc

    def _load(self, key):
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            try:
                entry = self.manifest["models"][key]
                path = self.directory / entry["model"]
                if sha256(path) != self.manifest["checksums"][entry["model"]]:
                    raise ValueError("Checksum changed")
                pair = joblib.load(path)
                if pair["model"].n_features_in_ != 9 or pair["scaler"].n_features_in_ != 9:
                    raise ValueError("Invalid estimator shape")
                # One request at a time, with no nested forest thread pool.
                if hasattr(pair["model"], "n_jobs"):
                    pair["model"].n_jobs = 1
                if len(self._cache) >= 4:
                    self._cache.popitem(last=False)
                self._cache[key] = pair
                return pair
            except Exception as exc:
                raise ArtifactError("Selected model is unavailable") from exc

    def fields(self, scenario_id):
        scenario = SCENARIO_IDS[scenario_id]
        return [
            {
                "name": name.removesuffix("_noisy"),
                "label": FEATURE_LABELS[name.removesuffix("_noisy")],
                **self.ranges[scenario][name],
            }
            for name in get_manual_input_features(scenario)
        ]

    def catalog(self):
        return {
            "bundle_version": self.version,
            "warning": LEGACY_WARNING,
            "algorithms": [{"id": key, "label": value} for key, value in ALGORITHM_IDS.items()],
            "scenarios": [
                {
                    "id": key,
                    "label": name,
                    "description": SCENARIOS[name]["description"],
                    "target": SCENARIOS[name]["target"],
                    "default_algorithm": next(
                        a
                        for a, label in ALGORITHM_IDS.items()
                        if label == SCENARIOS[name]["default_model"]
                    ),
                    "fields": self.fields(key),
                }
                for key, name in SCENARIO_IDS.items()
            ],
        }

    def predict(self, scenario_id, algorithm_id, inputs):
        scenario = SCENARIO_IDS[scenario_id]
        for field in self.fields(scenario_id):
            value = inputs[field["name"]]
            if not np.isfinite(value) or not field["min"] <= value <= field["max"]:
                raise ValueError(
                    f"{field['name']} must be between {field['min']} and {field['max']}"
                )
        legacy = {
            name + ("_noisy" if scenario_id != "clean" else ""): value
            for name, value in inputs.items()
        }
        lmtd = calculate_lmtd_from_inputs(legacy, scenario)
        model_inputs = build_model_inputs(legacy, scenario)
        features = SCENARIOS[scenario]["features"]
        row = pd.DataFrame([[model_inputs[f] for f in features]], columns=features, dtype=float)
        with self._slots:
            pair = self._load(f"{scenario_id}--{algorithm_id}")
            prediction = float(pair["model"].predict(pair["scaler"].transform(row))[0])
        if not np.isfinite(prediction):
            raise ArtifactError("Model produced a non-finite prediction")
        target = SCENARIOS[scenario]["target"]
        bounds = self.target_ranges[target]
        warnings = [LEGACY_WARNING]
        if not bounds[0] <= prediction <= bounds[1]:
            warnings.append(
                f"Prediction is outside the dataset's observed target range "
                f"({bounds[0]:.2f}–{bounds[1]:.2f} kW). Legacy input substitutions can "
                "produce extreme extrapolation; this is not a validated operating estimate."
            )
        return {
            "heat_load_kw": prediction,
            "lmtd_k": lmtd["lmtd"],
            "delta_t1_k": lmtd["delta_t1"],
            "delta_t2_k": lmtd["delta_t2"],
            "scenario": scenario_id,
            "algorithm": algorithm_id,
            "target": SCENARIOS[scenario]["target"],
            "bundle_version": self.version,
            "warnings": warnings,
        }

    def sample(self, scenario_id, seed):
        sample = get_sample_row(
            SimpleNamespace(processed_data=self.data), SCENARIO_IDS[scenario_id], seed
        )
        return {
            "inputs": {k.removesuffix("_noisy"): v for k, v in sample.items()},
            "warnings": SAMPLE_WARNINGS,
            "bundle_version": self.version,
        }

    def evaluation(self, scenario_id, algorithm_id):
        entry = self.manifest["models"][f"{scenario_id}--{algorithm_id}"]
        frame = pd.read_parquet(self.directory / entry["evaluation"])
        return {
            "bundle_version": self.version,
            "scenario": scenario_id,
            "algorithm": algorithm_id,
            "actual": frame.actual.tolist(),
            "predicted": frame.predicted.tolist(),
        }
