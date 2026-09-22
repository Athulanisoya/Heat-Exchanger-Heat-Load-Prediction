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

LMTD_FEATURE = "hx_1_logarithmic_mean_temperature_difference_lmtd_k"

CLEAN_TEMPERATURE_FEATURES = [
    "hot_inlet_temperature_k",
    "hot_outlet_temperature_k",
    "cold_inlet_temperature_k",
    "cold_outlet_temperature_k",
]

CLEAN_FEATURES = [
    "hot_inlet_temperature_k",
    "cold_inlet_mass_flow_kg_s",
    "hot_outlet_temperature_k",
    "cold_outlet_temperature_k",
    "hot_outlet_pressure_pa",
    "cold_outlet_pressure_pa",
    "hot_outlet_mass_flow_kg_s",
    "cold_outlet_mass_flow_kg_s",
    LMTD_FEATURE,
]

CLEAN_TARGET = "hx_1_heat_load_kw"
NOISY_FEATURES = [f"{col}_noisy" for col in CLEAN_FEATURES]
NOISY_TEMPERATURE_FEATURES = [f"{col}_noisy" for col in CLEAN_TEMPERATURE_FEATURES]
NOISY_TARGET = "hx_1_heat_load_kw_noisy"

FEATURE_LABELS = {
    "hot_inlet_temperature_k": "Hot Inlet Temperature (K)",
    "cold_inlet_mass_flow_kg_s": "Cold Inlet Mass Flow (kg/s)",
    "hot_outlet_temperature_k": "Hot Outlet Temperature (K)",
    "cold_inlet_temperature_k": "Cold Inlet Temperature (K)",
    "cold_outlet_temperature_k": "Cold Outlet Temperature (K)",
    "hot_outlet_pressure_pa": "Hot Outlet Pressure (Pa)",
    "cold_outlet_pressure_pa": "Cold Outlet Pressure (Pa)",
    "hot_outlet_mass_flow_kg_s": "Hot Outlet Mass Flow (kg/s)",
    "cold_outlet_mass_flow_kg_s": "Cold Outlet Mass Flow (kg/s)",
    LMTD_FEATURE: "LMTD (K)",
}

SCENARIOS = {
    "Clean Data": {
        "description": "Predict true heat load from clean sensor readings.",
        "features": CLEAN_FEATURES,
        "target": CLEAN_TARGET,
        "default_model": "Linear Regression",
    },
    "Noisy Data": {
        "description": "Predict noisy heat load from noisy sensor readings.",
        "features": NOISY_FEATURES,
        "target": NOISY_TARGET,
        "default_model": "Gradient Boosting",
    },
    "Signal Reconstruction": {
        "description": "Recover true heat load from noisy sensor readings.",
        "features": NOISY_FEATURES,
        "target": CLEAN_TARGET,
        "default_model": "Gradient Boosting",
    },
}

MODEL_BUILDERS = {
    "Linear Regression": lambda: LinearRegression(),
    "Ridge": lambda: Ridge(alpha=1.0),
    "Random Forest": lambda: RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": lambda: GradientBoostingRegressor(
        n_estimators=100, random_state=42
    ),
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
    feature_ranges: dict[str, dict[str, float]]
    models: dict[tuple[str, str], TrainedModel]
    results_df: pd.DataFrame


def get_project_root() -> Path:
    return Path(__file__).resolve().parent


def get_temperature_features(scenario: str) -> list[str]:
    if scenario == "Clean Data":
        return CLEAN_TEMPERATURE_FEATURES.copy()
    return NOISY_TEMPERATURE_FEATURES.copy()


def get_lmtd_feature(scenario: str) -> str:
    if scenario == "Clean Data":
        return LMTD_FEATURE
    return f"{LMTD_FEATURE}_noisy"


UI_TEMPERATURE_RANGES = {
    "hot_inlet_temperature_k": {
        "min": 350.0,
        "max": 600.0,
        "median": 373.15,
        "step": 0.1,
    },
    "hot_outlet_temperature_k": {
        "min": 350.0,
        "max": 400.0,
        "median": 367.0,
        "step": 0.1,
    },
    "cold_inlet_temperature_k": {
        "min": 250.0,
        "max": 400.0,
        "median": 300.25,
        "step": 0.1,
    },
    "cold_outlet_temperature_k": {
        "min": 250.0,
        "max": 400.0,
        "median": 303.29,
        "step": 0.1,
    },
}


def get_ui_temperature_ranges(scenario: str) -> dict[str, dict[str, float]]:
    if scenario == "Clean Data":
        return UI_TEMPERATURE_RANGES.copy()
    return {
        f"{feature}_noisy": values.copy()
        for feature, values in UI_TEMPERATURE_RANGES.items()
    }


def clamp_value(value: float, minimum: float, maximum: float) -> float:
    return float(max(minimum, min(maximum, value)))


def get_manual_input_features(scenario: str) -> list[str]:
    """Features entered by the user. LMTD is excluded and derived from temperatures."""
    clean_manual = [
        "hot_inlet_temperature_k",
        "hot_outlet_temperature_k",
        "cold_inlet_temperature_k",
        "cold_outlet_temperature_k",
        "cold_inlet_mass_flow_kg_s",
        "hot_outlet_pressure_pa",
        "cold_outlet_pressure_pa",
        "hot_outlet_mass_flow_kg_s",
        "cold_outlet_mass_flow_kg_s",
    ]
    if scenario == "Clean Data":
        return clean_manual
    return [f"{feature}_noisy" for feature in clean_manual]


def calculate_lmtd(
    hot_inlet_k: float,
    hot_outlet_k: float,
    cold_inlet_k: float,
    cold_outlet_k: float,
) -> float:
    """Counter-current LMTD: ΔT1 = Th,in - Tc,out, ΔT2 = Th,out - Tc,in."""
    delta_t1 = hot_inlet_k - cold_outlet_k
    delta_t2 = hot_outlet_k - cold_inlet_k

    if delta_t1 <= 0 or delta_t2 <= 0:
        raise ValueError(
            "Temperature differences must be positive for a counter-current heat exchanger. "
            "Check that hot inlet > cold outlet and hot outlet > cold inlet."
        )

    if abs(delta_t1 - delta_t2) < 1e-12:
        return float(delta_t1)

    return float((delta_t1 - delta_t2) / np.log(delta_t1 / delta_t2))


def calculate_lmtd_from_inputs(inputs: dict[str, float], scenario: str) -> dict[str, float]:
    temperature_features = get_temperature_features(scenario)
    hot_inlet, hot_outlet, cold_inlet, cold_outlet = (
        inputs[temperature_features[0]],
        inputs[temperature_features[1]],
        inputs[temperature_features[2]],
        inputs[temperature_features[3]],
    )
    lmtd_value = calculate_lmtd(hot_inlet, hot_outlet, cold_inlet, cold_outlet)
    return {
        "lmtd": lmtd_value,
        "delta_t1": hot_inlet - cold_outlet,
        "delta_t2": hot_outlet - cold_inlet,
    }


def build_model_inputs(inputs: dict[str, float], scenario: str) -> dict[str, float]:
    model_inputs = dict(inputs)
    lmtd_details = calculate_lmtd_from_inputs(inputs, scenario)
    model_inputs[get_lmtd_feature(scenario)] = lmtd_details["lmtd"]
    return model_inputs


def infer_cold_inlet_temperature(
    hot_inlet_k: float,
    hot_outlet_k: float,
    cold_outlet_k: float,
    target_lmtd_k: float,
    search_min: float = 250.0,
    search_max: float = 400.0,
) -> float | None:
    """Infer cold inlet temperature that reproduces a target LMTD."""

    def objective(cold_inlet_k: float) -> float:
        try:
            return calculate_lmtd(
                hot_inlet_k, hot_outlet_k, cold_inlet_k, cold_outlet_k
            )
        except ValueError:
            return float("nan")

    cold_inlet_values = np.linspace(search_min, search_max, 4000)
    lmtd_values = np.array([objective(value) for value in cold_inlet_values])
    valid = ~np.isnan(lmtd_values)
    if not valid.any():
        return None

    errors = np.abs(lmtd_values[valid] - target_lmtd_k)
    best_index = int(np.argmin(errors))
    return float(cold_inlet_values[valid][best_index])


def remove_outliers_iqr(data: pd.DataFrame, target_col: str) -> pd.DataFrame:
    q1 = data[target_col].quantile(0.25)
    q3 = data[target_col].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    return data[
        (data[target_col] >= lower_bound) & (data[target_col] <= upper_bound)
    ].copy()


def preprocess_dataset(csv_path: Path | None = None) -> pd.DataFrame:
    csv_path = csv_path or get_project_root() / "heat_exchanger_dataset_with_missing.csv"
    df = pd.read_csv(csv_path)

    clean_cols = CLEAN_FEATURES + [CLEAN_TARGET]
    lr_imputer = IterativeImputer(estimator=LinearRegression(), random_state=42)
    df_clean_imputed = pd.DataFrame(
        lr_imputer.fit_transform(df[clean_cols]), columns=clean_cols
    )

    noisy_cols = NOISY_FEATURES + [NOISY_TARGET]
    iter_imputer = IterativeImputer(random_state=42)
    df_noisy_imputed = pd.DataFrame(
        iter_imputer.fit_transform(df[noisy_cols]), columns=noisy_cols
    )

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

        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, random_state=42
        )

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


def predict_heat_load(
    artifacts: PipelineArtifacts,
    scenario: str,
    model_name: str,
    inputs: dict[str, float],
) -> float:
    trained = artifacts.models[(scenario, model_name)]
    features = SCENARIOS[scenario]["features"]
    model_inputs = build_model_inputs(inputs, scenario)
    row = np.array([[model_inputs[feature] for feature in features]], dtype=float)
    scaled = trained.scaler.transform(row)
    return float(trained.model.predict(scaled)[0])


def get_sample_row(
    artifacts: PipelineArtifacts, scenario: str, seed: int | None = None
) -> dict[str, float]:
    manual_features = get_manual_input_features(scenario)
    temperature_features = get_temperature_features(scenario)
    lmtd_feature = get_lmtd_feature(scenario)
    sample = artifacts.processed_data[SCENARIOS[scenario]["features"]].sample(
        1, random_state=seed
    )
    row = sample.iloc[0]

    values = {
        feature: float(row[feature])
        for feature in manual_features
        if feature in row.index
    }

    hot_inlet = float(row[temperature_features[0]])
    hot_outlet = float(row[temperature_features[1]])
    cold_outlet = float(row[temperature_features[3]])
    target_lmtd = float(row[lmtd_feature])

    temp_ranges = get_ui_temperature_ranges(scenario)
    cold_outlet_key = temperature_features[3]
    cold_inlet_key = temperature_features[2]

    if cold_outlet < temp_ranges[cold_outlet_key]["min"] or cold_outlet > temp_ranges[cold_outlet_key]["max"]:
        cold_outlet = temp_ranges[cold_outlet_key]["median"]

    cold_inlet = infer_cold_inlet_temperature(
        hot_inlet, hot_outlet, cold_outlet, target_lmtd
    )
    if cold_inlet is None:
        cold_inlet = temp_ranges[cold_inlet_key]["median"]

    values[temperature_features[0]] = clamp_value(
        hot_inlet,
        temp_ranges[temperature_features[0]]["min"],
        temp_ranges[temperature_features[0]]["max"],
    )
    values[temperature_features[1]] = clamp_value(
        hot_outlet,
        temp_ranges[temperature_features[1]]["min"],
        temp_ranges[temperature_features[1]]["max"],
    )
    values[cold_inlet_key] = clamp_value(
        cold_inlet,
        temp_ranges[cold_inlet_key]["min"],
        temp_ranges[cold_inlet_key]["max"],
    )
    values[cold_outlet_key] = clamp_value(
        cold_outlet,
        temp_ranges[cold_outlet_key]["min"],
        temp_ranges[cold_outlet_key]["max"],
    )

    return values