from enum import Enum
from pydantic import BaseModel, ConfigDict, Field


class Scenario(str, Enum):
    clean = "clean"
    noisy = "noisy"
    reconstruction = "reconstruction"


class Algorithm(str, Enum):
    linear_regression = "linear_regression"
    ridge = "ridge"
    random_forest = "random_forest"
    gradient_boosting = "gradient_boosting"


class Sensors(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    hot_inlet_temperature_k: float
    hot_outlet_temperature_k: float
    cold_inlet_temperature_k: float
    cold_outlet_temperature_k: float
    cold_inlet_mass_flow_kg_s: float
    hot_outlet_pressure_pa: float
    cold_outlet_pressure_pa: float
    hot_outlet_mass_flow_kg_s: float
    cold_outlet_mass_flow_kg_s: float


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario: Scenario
    algorithm: Algorithm
    inputs: Sensors


class PredictionResponse(BaseModel):
    heat_load_kw: float
    lmtd_k: float
    delta_t1_k: float
    delta_t2_k: float
    scenario: Scenario
    algorithm: Algorithm
    target: str
    bundle_version: str
    request_id: str
    warnings: list[str] = Field(default_factory=list)
