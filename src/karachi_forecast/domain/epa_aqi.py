from __future__ import annotations

import math
from typing import Mapping

# US EPA AQI breakpoints (2024 PM2.5 revision, 0-500 scale).
# Each tuple: (c_low, c_high, i_low, i_high)
_PM25_BREAKPOINTS = (
    (0.0, 9.0, 0, 50),
    (9.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200),
    (125.5, 225.4, 201, 300),
    (225.5, 325.4, 301, 400),
    (325.5, 500.4, 401, 500),
)

_PM10_BREAKPOINTS = (
    (0.0, 54.0, 0, 50),
    (55.0, 154.0, 51, 100),
    (155.0, 254.0, 101, 150),
    (255.0, 354.0, 151, 200),
    (355.0, 424.0, 201, 300),
    (425.0, 504.0, 301, 400),
    (505.0, 604.0, 401, 500),
)

# Ozone 8-hour concentration in ppb (converted from ug/m3 via * 0.509 at 25C, 1 atm)
_O3_8H_PPB_BREAKPOINTS = (
    (0.0, 54.0, 0, 50),
    (55.0, 70.0, 51, 100),
    (71.0, 85.0, 101, 150),
    (86.0, 105.0, 151, 200),
    (106.0, 200.0, 201, 300),
)

# NO2 1-hour in ppb (ug/m3 * 0.532)
_NO2_PPB_BREAKPOINTS = (
    (0.0, 53.0, 0, 50),
    (54.0, 100.0, 51, 100),
    (101.0, 360.0, 101, 150),
    (361.0, 649.0, 151, 200),
    (650.0, 1249.0, 201, 300),
    (1250.0, 1649.0, 301, 400),
    (1650.0, 2049.0, 401, 500),
)

# SO2 1-hour in ppb (ug/m3 * 0.382)
_SO2_PPB_BREAKPOINTS = (
    (0.0, 35.0, 0, 50),
    (36.0, 75.0, 51, 100),
    (76.0, 185.0, 101, 150),
    (186.0, 304.0, 151, 200),
    (305.0, 604.0, 201, 300),
    (605.0, 804.0, 301, 400),
    (805.0, 1004.0, 401, 500),
)

# CO 8-hour in ppm (ug/m3 / 1145.0)
_CO_PPM_BREAKPOINTS = (
    (0.0, 4.4, 0, 50),
    (4.5, 9.4, 51, 100),
    (9.5, 12.4, 101, 150),
    (12.5, 15.4, 151, 200),
    (15.5, 30.4, 201, 300),
    (30.5, 40.4, 301, 400),
    (40.5, 50.4, 401, 500),
)

EPA_CATEGORIES = (
    (0, 50, "Good", "#2E7D32"),
    (51, 100, "Moderate", "#C9A227"),
    (101, 150, "Unhealthy for Sensitive Groups", "#E67E22"),
    (151, 200, "Unhealthy", "#C0392B"),
    (201, 300, "Very Unhealthy", "#7D3C98"),
    (301, 500, "Hazardous", "#641E16"),
)


def _linear_aqi(conc: float, breakpoints: tuple[tuple[float, float, int, int], ...], decimals: int = 1) -> float | None:
    if conc is None or not math.isfinite(conc) or conc < 0:
        return None
    val = round(float(conc), decimals)
    for c_low, c_high, i_low, i_high in breakpoints:
        if c_low <= val <= c_high:
            return ((i_high - i_low) / (c_high - c_low)) * (val - c_low) + i_low
    if val > breakpoints[-1][1]:
        return 500.0
    # Handle tiny rounding gaps between c_high and next c_low (e.g., 9.04 -> 9.0)
    for idx in range(len(breakpoints) - 1):
        if breakpoints[idx][1] < val < breakpoints[idx + 1][0]:
            return float(breakpoints[idx][3])
    return 0.0


def pollutant_subindex(pollutant: str, value_ugm3: float | None) -> float | None:
    """Convert raw concentration in ug/m3 to US EPA 0-500 sub-index."""
    if value_ugm3 is None or not math.isfinite(value_ugm3) or value_ugm3 < 0:
        return None

    name = pollutant.lower()
    if name in ("pm2_5", "pm25"):
        return _linear_aqi(value_ugm3, _PM25_BREAKPOINTS, decimals=1)
    if name == "pm10":
        return _linear_aqi(value_ugm3, _PM10_BREAKPOINTS, decimals=0)
    if name == "o3":
        return _linear_aqi(value_ugm3 * 0.509, _O3_8H_PPB_BREAKPOINTS, decimals=0)
    if name == "no2":
        return _linear_aqi(value_ugm3 * 0.532, _NO2_PPB_BREAKPOINTS, decimals=0)
    if name == "so2":
        return _linear_aqi(value_ugm3 * 0.382, _SO2_PPB_BREAKPOINTS, decimals=0)
    if name == "co":
        return _linear_aqi(value_ugm3 / 1145.0, _CO_PPM_BREAKPOINTS, decimals=1)
    return None


def compute_us_epa_aqi(pollutants_ugm3: Mapping[str, float | None]) -> float | None:
    """Compute composite US EPA AQI (0-500) as max across available pollutant sub-indices."""
    subindices: list[float] = []
    for key, val in pollutants_ugm3.items():
        idx = pollutant_subindex(key, val)
        if idx is not None:
            subindices.append(idx)
    if not subindices:
        return None
    return float(min(500.0, max(0.0, round(max(subindices), 1))))


def aqi_category(aqi_value: float | None) -> tuple[str, str]:
    """Return (category_label, hex_color) for a 0-500 US EPA AQI score."""
    if aqi_value is None or not math.isfinite(aqi_value):
        return ("Unknown", "#667085")
    clamped = max(0, min(500, int(round(aqi_value))))
    for low, high, label, color in EPA_CATEGORIES:
        if low <= clamped <= high:
            return (label, color)
    return ("Hazardous", "#641E16")
