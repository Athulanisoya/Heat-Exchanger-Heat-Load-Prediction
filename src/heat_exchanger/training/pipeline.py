"""ML pipeline for heat exchanger heat load prediction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from heat_exchanger.domain.catalog import (
    CLEAN_FEATURES,
    CLEAN_TARGET,
    NOISY_FEATURES,
    NOISY_TARGET,
    SCENARIOS,
)
from heat_exchanger.domain.physics import (
    get_manual_input_features,
    get_temperature_features,
    get_ui_temperature_ranges,
)

MODEL_BUILDERS = {
    "Linear Regression": lambda: LinearRegression(),
    "Ridge": lambda: Ridge(alpha=1.0),
    "Random Forest": lambda: RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting": lambda: GradientBoostingRegressor(n_estimators=100, random_state=42),
}


@dataclass
class TrainedModel:
    scenario: str
    model_name: str
    model: Any
    scaler: StandardScaler
    metrics: dict[str, float]
    y_test: np.ndarray
    y_pred: np.ndarray


@dataclass
class PipelineArtifacts:
    processed_data: pd.DataFrame
    feature_ranges: dict[str, dict[str, dict[str, float]]]
    models: dict[tuple[str, str], TrainedModel]
    results_df: pd.DataFrame


def remove_outliers_iqr(data: pd.DataFrame, target_col: str) -> pd.DataFrame:
    q1 = data[target_col].quantile(0.25)
    q3 = data[target_col].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    return data[(data[target_col] >= lower_bound) & (data[target_col] <= upper_bound)].copy()


def preprocess_dataset(csv_path: Path | None = None) -> pd.DataFrame:
    csv_path = csv_path or Path("data/raw/heat_exchanger_dataset_with_missing.csv")
    df = pd.read_csv(csv_path)

    clean_cols = CLEAN_FEATURES + [CLEAN_TARGET]
    lr_imputer = IterativeImputer(estimator=LinearRegression(), random_state=42)
    df_clean_imputed = pd.DataFrame(lr_imputer.fit_transform(df[clean_cols]), columns=clean_cols)

    noisy_cols = NOISY_FEATURES + [NOISY_TARGET]
    iter_imputer = IterativeImputer(random_state=42)
    df_noisy_imputed = pd.DataFrame(iter_imputer.fit_transform(df[noisy_cols]), columns=noisy_cols)

    return pd.concat([df_clean_imputed, df_noisy_imputed], axis=1)


def get_feature_ranges(data: pd.DataFrame, features: list[str]) -> dict[str, dict[str, float]]:
    ranges: dict[str, dict[str, float]] = {}
    for feature in features:
        series = data[feature]
        ranges[feature] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "step": float(max((series.max() - series.min()) / 200, 0.001)),
        }
    return ranges


def train_models(data: pd.DataFrame | None = None) -> PipelineArtifacts:
    if data is None:
        data = preprocess_dataset()

    df_clean_filtered = remove_outliers_iqr(data, CLEAN_TARGET)
    df_noisy_filtered = remove_outliers_iqr(data, NOISY_TARGET)

    scenario_frames = {
        "Clean Data": df_clean_filtered,
        "Noisy Data": df_noisy_filtered,
        "Signal Reconstruction": df_noisy_filtered,
    }

    models: dict[tuple[str, str], TrainedModel] = {}
    result_rows: list[dict[str, Any]] = []

    for scenario_name, config in SCENARIOS.items():
        frame = scenario_frames[scenario_name]
        features = config["features"]
        target = config["target"]
        x = frame[features]
        y = frame[target]

        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(x_train)
        x_test_scaled = scaler.transform(x_test)

        for model_name, builder in MODEL_BUILDERS.items():
            model = builder()
            model.fit(x_train_scaled, y_train)
            preds = model.predict(x_test_scaled)

            metrics = {
                "R2": float(r2_score(y_test, preds)),
                "RMSE (kW)": float(np.sqrt(mean_squared_error(y_test, preds))),
                "MAE (kW)": float(mean_absolute_error(y_test, preds)),
            }

            models[(scenario_name, model_name)] = TrainedModel(
                scenario=scenario_name,
                model_name=model_name,
                model=model,
                scaler=scaler,
                metrics=metrics,
                y_test=y_test.to_numpy(),
                y_pred=preds,
            )

            result_rows.append(
                {
                    "Scenario": scenario_name,
                    "Model": model_name,
                    **metrics,
                }
            )

    feature_ranges: dict[str, dict[str, dict[str, float]]] = {}
    for scenario in SCENARIOS:
        manual_features = get_manual_input_features(scenario)
        temperature_features = set(get_temperature_features(scenario))
        existing_features = [
            feature
            for feature in manual_features
            if feature in data.columns and feature not in temperature_features
        ]
        ranges = get_feature_ranges(data, existing_features)
        ranges.update(get_ui_temperature_ranges(scenario))
        feature_ranges[scenario] = ranges

    return PipelineArtifacts(
        processed_data=data,
        feature_ranges=feature_ranges,
        models=models,
        results_df=pd.DataFrame(result_rows),
    )
