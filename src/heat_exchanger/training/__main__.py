"""Explicit offline training and atomic artifact export."""

import argparse
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import joblib
import pandas as pd
import yaml

from heat_exchanger.domain.catalog import SCENARIOS, SCENARIO_IDS, ALGORITHM_IDS, LEGACY_WARNING
from heat_exchanger.reporting.artifacts import sha256, versions, write_json
from .pipeline import preprocess_dataset, train_models


def export_bundle(dataset: Path, output: Path, version: str):
    if output.exists():
        raise FileExistsError(f"Immutable bundle already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="bundle-", dir=output.parent))
    try:
        artifacts = train_models(preprocess_dataset(dataset))
        artifacts.processed_data.to_parquet(staging / "processed.parquet", index=False)
        write_json(staging / "ranges.json", artifacts.feature_ranges)
        metrics = []
        entries = {}
        for sid, scenario in SCENARIO_IDS.items():
            for aid, algorithm in ALGORITHM_IDS.items():
                trained = artifacts.models[scenario, algorithm]
                key = f"{sid}--{aid}"
                joblib.dump(
                    {"model": trained.model, "scaler": trained.scaler},
                    staging / f"{key}.joblib",
                    compress=3,
                )
                pd.DataFrame({"actual": trained.y_test, "predicted": trained.y_pred}).to_parquet(
                    staging / f"{key}.parquet", index=False
                )
                metrics.append(
                    {
                        "scenario": sid,
                        "algorithm": aid,
                        "scenario_label": scenario,
                        "algorithm_label": algorithm,
                        "r2": trained.metrics["R2"],
                        "rmse_kw": trained.metrics["RMSE (kW)"],
                        "mae_kw": trained.metrics["MAE (kW)"],
                    }
                )
                entries[key] = {
                    "model": f"{key}.joblib",
                    "evaluation": f"{key}.parquet",
                    "features": SCENARIOS[scenario]["features"],
                    "target": SCENARIOS[scenario]["target"],
                }
        write_json(staging / "metrics.json", metrics)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        manifest = {
            "schema_version": 1,
            "version": version,
            "source_commit": commit,
            "source_dirty": dirty,
            "reference_commit": "76dec22326e815f5d8a77d437f1aca551e512af7",
            "dataset_sha256": sha256(dataset),
            "python": platform.python_version(),
            "dependencies": versions(),
            "methodology": "legacy-compatibility",
            "warning": LEGACY_WARNING,
            "models": entries,
            "training": {
                "seed": 42,
                "test_size": 0.2,
                "iqr_multiplier": 1.5,
                "imputation": "full dataset including targets; LinearRegression clean, BayesianRidge noisy",
                "filter": "clean target for clean; noisy target for noisy and reconstruction",
                "scaler": "StandardScaler fit on training split",
                "estimators": 100,
                "ridge_alpha": 1.0,
            },
            "checksums": {p.name: sha256(p) for p in staging.iterdir()},
        }
        write_json(staging / "manifest.json", manifest)
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging)
        raise
    print(f"Exported 12 models to {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--version")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if config["methodology"] != "legacy-compatibility":
        raise ValueError("Only legacy-compatibility is supported")
    export_bundle(
        Path(config["dataset"]),
        args.output or Path(config["output"]),
        args.version or config["version"],
    )


if __name__ == "__main__":
    main()
