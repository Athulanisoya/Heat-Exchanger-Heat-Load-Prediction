from __future__ import annotations
import numpy as np
from .catalog import (
    CLEAN_TEMPERATURE_FEATURES,
    NOISY_TEMPERATURE_FEATURES,
    LMTD_FEATURE,
    UI_TEMPERATURE_RANGES,
    SCENARIOS,
)


def get_temperature_features(scenario: str) -> list[str]:
    if scenario == "Clean Data":
        return CLEAN_TEMPERATURE_FEATURES.copy()
    return NOISY_TEMPERATURE_FEATURES.copy()


def get_lmtd_feature(scenario: str) -> str:
    if scenario == "Clean Data":
        return LMTD_FEATURE
    return f"{LMTD_FEATURE}_noisy"


def get_ui_temperature_ranges(scenario: str) -> dict[str, dict[str, float]]:
    if scenario == "Clean Data":
        return UI_TEMPERATURE_RANGES.copy()
    return {f"{feature}_noisy": values.copy() for feature, values in UI_TEMPERATURE_RANGES.items()}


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
            return calculate_lmtd(hot_inlet_k, hot_outlet_k, cold_inlet_k, cold_outlet_k)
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


def get_sample_row(artifacts, scenario: str, seed: int | None = None) -> dict[str, float]:
    manual_features = get_manual_input_features(scenario)
    temperature_features = get_temperature_features(scenario)
    lmtd_feature = get_lmtd_feature(scenario)
    sample = artifacts.processed_data[SCENARIOS[scenario]["features"]].sample(1, random_state=seed)
    row = sample.iloc[0]

    values = {feature: float(row[feature]) for feature in manual_features if feature in row.index}

    hot_inlet = float(row[temperature_features[0]])
    hot_outlet = float(row[temperature_features[1]])
    cold_outlet = float(row[temperature_features[3]])
    target_lmtd = float(row[lmtd_feature])

    temp_ranges = get_ui_temperature_ranges(scenario)
    cold_outlet_key = temperature_features[3]
    cold_inlet_key = temperature_features[2]

    if (
        cold_outlet < temp_ranges[cold_outlet_key]["min"]
        or cold_outlet > temp_ranges[cold_outlet_key]["max"]
    ):
        cold_outlet = temp_ranges[cold_outlet_key]["median"]

    cold_inlet = infer_cold_inlet_temperature(hot_inlet, hot_outlet, cold_outlet, target_lmtd)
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
