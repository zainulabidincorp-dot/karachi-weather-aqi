from __future__ import annotations

import json
from typing import Mapping, Sequence

from karachi_forecast.domain.epa_aqi import aqi_category
from karachi_forecast.domain.hazards import AlertFinding


def fallback_alerts_json(
    findings: Sequence[AlertFinding],
    summary: Mapping[str, Mapping[str, float]],
) -> str:
    """Deterministic audience-specific advisories when LLM synthesis is unavailable."""
    aqi_max = summary.get("aqi", {}).get("max", 0.0)
    temp_max = summary.get("temperature_c", {}).get("max", 0.0)
    uv_max = summary.get("uv_index", {}).get("max", 0.0)
    wind_max = summary.get("wind_speed_kmh", {}).get("max", 0.0)
    rain_max = summary.get("precipitation_mm", {}).get("max", 0.0)
    aqi_label, _ = aqi_category(aqi_max)

    if not findings:
        payload = {
            "overall_level": "normal",
            "general_public": (
                f"Karachi conditions over the next 24 hours stay within routine bounds "
                f"(peak US-EPA AQI {aqi_max:.0f} [{aqi_label}], max temperature {temp_max:.1f} C)."
            ),
            "sensitive_groups": (
                "No special respiratory or thermal restrictions; keep routine asthma/allergy medication handy if AQI approaches Moderate."
            ),
            "outdoor_workers": (
                f"Normal shift scheduling; maintain standard hydration and midday sun shade around peak UV {uv_max:.1f}."
            ),
        }
        return json.dumps(payload, indent=2)

    highest = findings[0].severity
    reasons = "; ".join(f.summary for f in findings[:4])
    payload = {
        "overall_level": highest,
        "general_public": (
            f"[{highest.upper()}] Active Karachi hazards: {reasons}. "
            f"Limit prolonged outdoor exertion during peak afternoon heat ({temp_max:.1f} C) and elevated AQI ({aqi_max:.0f}, {aqi_label})."
        ),
        "sensitive_groups": (
            f"Children, older adults, and residents with asthma or cardiovascular conditions should stay indoors with windows closed "
            f"when AQI nears {aqi_max:.0f}, and avoid midday sun (UV {uv_max:.1f})."
        ),
        "outdoor_workers": (
            f"Schedule heavy labor before 11:00 PKT or after 16:30 PKT. Enforce 15-minute hydration breaks, "
            f"use N95/KN95 respirators if AQI exceeds 150, and secure loose equipment if gusts reach {wind_max:.0f} km/h "
            f"or rain reaches {rain_max:.1f} mm/h."
        ),
    }
    return json.dumps(payload, indent=2)


def fallback_weather_report(
    summary: Mapping[str, Mapping[str, float]],
    findings: Sequence[AlertFinding],
    issued_at_pkt: str,
) -> str:
    """Deterministic news-style Karachi bulletin fallback."""
    aqi_mean = summary.get("aqi", {}).get("mean", 0.0)
    aqi_max = summary.get("aqi", {}).get("max", 0.0)
    aqi_label, _ = aqi_category(aqi_max)
    t_min = summary.get("temperature_c", {}).get("min", 0.0)
    t_max = summary.get("temperature_c", {}).get("max", 0.0)
    hum_mean = summary.get("humidity_pct", {}).get("mean", 0.0)
    uv_max = summary.get("uv_index", {}).get("max", 0.0)
    wind_mean = summary.get("wind_speed_kmh", {}).get("mean", 0.0)
    wind_max = summary.get("wind_speed_kmh", {}).get("max", 0.0)
    rain_prob = summary.get("rain_probability_pct", {}).get("max", 0.0)
    precip_max = summary.get("precipitation_mm", {}).get("max", 0.0)

    headline = (
        f"Karachi 24-Hour Outlook ({issued_at_pkt}): {aqi_label} Air Quality, Highs Near {t_max:.0f} C"
    )
    body_p1 = (
        f"Karachi faces temperatures ranging between {t_min:.1f} C overnight and {t_max:.1f} C during peak afternoon hours, "
        f"with average relative humidity around {hum_mean:.0f}%. Winds are forecast to average {wind_mean:.1f} km/h "
        f"(gusting up to {wind_max:.1f} km/h), while midday UV levels peak at {uv_max:.1f}. "
        f"Precipitation chances peak near {rain_prob:.0f}% (up to {precip_max:.1f} mm/h)."
    )
    body_p2 = (
        f"On air quality, the 24-hour US-EPA AQI is projected to average {aqi_mean:.0f} and peak near {aqi_max:.0f} ({aqi_label}). "
    )
    if findings:
        alert_str = ", ".join(f.summary for f in findings[:3])
        body_p2 += f"Active advisories cover: {alert_str}. Sensitive residents and outdoor crews should follow mitigation guidance."
    else:
        body_p2 += "No severe threshold breaches are projected across the six monitored metrics."

    return f"{headline}\n\n{body_p1}\n\n{body_p2}"
