from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class AlertFinding:
    metric: str
    severity: str  # "info" | "advisory" | "warning" | "emergency"
    observed_peak: float
    threshold: float
    summary: str


# Severity rank used for choosing highest escalation level
SEVERITY_ORDER = {"info": 0, "advisory": 1, "warning": 2, "emergency": 3}


def evaluate_metric_hazards(forecast_summary: Mapping[str, Mapping[str, float]]) -> list[AlertFinding]:
    """Evaluate fixed meteorological and EPA AQI thresholds across all six metric groups.

    `forecast_summary` maps target column names to {"max": ..., "min": ..., "mean": ...}.
    """
    findings: list[AlertFinding] = []

    aqi_peak = forecast_summary.get("aqi", {}).get("max")
    if aqi_peak is not None:
        if aqi_peak >= 301:
            findings.append(AlertFinding("aqi", "emergency", aqi_peak, 301.0, f"Hazardous US-EPA AQI ({aqi_peak:.0f})"))
        elif aqi_peak >= 201:
            findings.append(AlertFinding("aqi", "warning", aqi_peak, 201.0, f"Very Unhealthy AQI ({aqi_peak:.0f})"))
        elif aqi_peak >= 151:
            findings.append(AlertFinding("aqi", "warning", aqi_peak, 151.0, f"Unhealthy AQI ({aqi_peak:.0f})"))
        elif aqi_peak >= 101:
            findings.append(AlertFinding("aqi", "advisory", aqi_peak, 101.0, f"AQI unhealthy for sensitive groups ({aqi_peak:.0f})"))

    temp_peak = forecast_summary.get("temperature_c", {}).get("max")
    temp_min = forecast_summary.get("temperature_c", {}).get("min")
    if temp_peak is not None:
        if temp_peak >= 42.0:
            findings.append(AlertFinding("temperature_c", "emergency", temp_peak, 42.0, f"Extreme heat peak ({temp_peak:.1f} C)"))
        elif temp_peak >= 38.0:
            findings.append(AlertFinding("temperature_c", "warning", temp_peak, 38.0, f"High heat stress risk ({temp_peak:.1f} C)"))
        elif temp_peak >= 35.0:
            findings.append(AlertFinding("temperature_c", "advisory", temp_peak, 35.0, f"Elevated afternoon heat ({temp_peak:.1f} C)"))
    if temp_min is not None and temp_min <= 8.0:
        findings.append(AlertFinding("temperature_c", "advisory", temp_min, 8.0, f"Unusually cool overnight low ({temp_min:.1f} C)"))

    precip_peak = forecast_summary.get("precipitation_mm", {}).get("max")
    rain_prob_peak = forecast_summary.get("rain_probability_pct", {}).get("max")
    if precip_peak is not None and precip_peak >= 10.0:
        findings.append(AlertFinding("precipitation_mm", "warning", precip_peak, 10.0, f"Heavy rainfall burst ({precip_peak:.1f} mm/h)"))
    elif precip_peak is not None and precip_peak >= 2.5:
        findings.append(AlertFinding("precipitation_mm", "advisory", precip_peak, 2.5, f"Moderate rain expected ({precip_peak:.1f} mm/h)"))
    elif rain_prob_peak is not None and rain_prob_peak >= 70.0:
        findings.append(AlertFinding("rain_probability_pct", "advisory", rain_prob_peak, 70.0, f"High precipitation likelihood ({rain_prob_peak:.0f}%)"))

    humidity_peak = forecast_summary.get("humidity_pct", {}).get("max")
    humidity_min = forecast_summary.get("humidity_pct", {}).get("min")
    if humidity_peak is not None and humidity_peak >= 85.0:
        findings.append(AlertFinding("humidity_pct", "advisory", humidity_peak, 85.0, f"Oppressive coastal humidity ({humidity_peak:.0f}%)"))
    if humidity_min is not None and humidity_min <= 15.0:
        findings.append(AlertFinding("humidity_pct", "advisory", humidity_min, 15.0, f"Very dry air conditions ({humidity_min:.0f}%)"))

    uv_peak = forecast_summary.get("uv_index", {}).get("max")
    if uv_peak is not None:
        if uv_peak >= 11.0:
            findings.append(AlertFinding("uv_index", "emergency", uv_peak, 11.0, f"Extreme UV exposure ({uv_peak:.1f})"))
        elif uv_peak >= 8.0:
            findings.append(AlertFinding("uv_index", "warning", uv_peak, 8.0, f"Very high UV index ({uv_peak:.1f})"))
        elif uv_peak >= 6.0:
            findings.append(AlertFinding("uv_index", "advisory", uv_peak, 6.0, f"High midday UV ({uv_peak:.1f})"))

    wind_peak = forecast_summary.get("wind_speed_kmh", {}).get("max")
    if wind_peak is not None:
        if wind_peak >= 50.0:
            findings.append(AlertFinding("wind_speed_kmh", "warning", wind_peak, 50.0, f"Strong coastal gusts ({wind_peak:.1f} km/h)"))
        elif wind_peak >= 35.0:
            findings.append(AlertFinding("wind_speed_kmh", "advisory", wind_peak, 35.0, f"Breezy conditions ({wind_peak:.1f} km/h)"))

    findings.sort(key=lambda item: SEVERITY_ORDER.get(item.severity, 0), reverse=True)
    return findings
