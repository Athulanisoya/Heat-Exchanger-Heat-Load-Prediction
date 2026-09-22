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

SCENARIO_IDS = {
    "clean": "Clean Data",
    "noisy": "Noisy Data",
    "reconstruction": "Signal Reconstruction",
}
ALGORITHM_IDS = {
    "linear_regression": "Linear Regression",
    "ridge": "Ridge",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}
LEGACY_WARNING = "Legacy benchmark: full-dataset imputation includes targets before splitting; interactive LMTD inputs differ from training data."
SAMPLE_WARNINGS = [
    "Cold inlet temperature is inferred because the dataset has no measured cold inlet temperature.",
    "Cold outlet temperature may be substituted and temperature inputs clamped to the legacy UI ranges.",
]
