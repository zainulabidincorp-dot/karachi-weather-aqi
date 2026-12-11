from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# Six metric groups requested by the system specification.
# Wind direction is modeled via sin/cos components and reconstructed to 0-360 degrees.
METRIC_GROUPS: dict[str, list[str]] = {
    "aqi": ["aqi"],
    "temperature": ["temperature_c"],
    "precipitation": ["precipitation_mm", "rain_probability_pct"],
    "humidity": ["humidity_pct"],
    "uv_index": ["uv_index"],
    "wind": ["wind_speed_kmh", "wind_direction_deg"],
}

PRIMARY_TARGETS: list[str] = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "rain_probability_pct",
    "humidity_pct",
    "uv_index",
    "wind_speed_kmh",
    "wind_direction_deg",
]

ALL_TARGET_COLUMNS: list[str] = [f"target_{col}" for col in PRIMARY_TARGETS]

TARGET_BOUNDS: dict[str, tuple[float, float]] = {
    "aqi": (0.0, 500.0),
    "temperature_c": (-5.0, 55.0),
    "precipitation_mm": (0.0, 200.0),
    "rain_probability_pct": (0.0, 100.0),
    "humidity_pct": (0.0, 100.0),
    "uv_index": (0.0, 16.0),
    "wind_speed_kmh": (0.0, 150.0),
    "wind_direction_deg": (0.0, 360.0),
}


@dataclass
class ForecastRecord:
    run_id: str
    issued_at_utc: str
    target_timestamp_utc: str
    horizon_h: int
    metric: str
    model_name: str
    model_version: str
    predicted_value: float
    actual_value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentCallRecord:
    call_id: str
    timestamp_utc: str
    agent_name: str
    provider: str
    model_id: str
    prompt: str
    response: str
    latency_ms: float
    status: str  # "success" | "fallback" | "error"
    error_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DriftEventRecord:
    event_id: str
    timestamp_utc: str
    metric: str
    drift_type: str  # "data_drift" | "model_drift"
    score: float
    threshold: float
    is_drifted: bool
    action_taken: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
