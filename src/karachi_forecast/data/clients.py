from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from karachi_forecast.domain.epa_aqi import compute_us_epa_aqi

logger = logging.getLogger(__name__)


def _build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _floor_hour_utc(ts: datetime | pd.Timestamp | int | float) -> pd.Timestamp:
    if isinstance(ts, (int, float)):
        parsed = pd.to_datetime(ts, unit="s", utc=True)
    else:
        parsed = pd.to_datetime(ts, utc=True)
    return parsed.floor("h")


class OpenWeatherClient:
    """Client for OpenWeather 2.5 Weather, Forecast, and Air Pollution APIs."""

    BASE_URL = "https://api.openweathermap.org/data/2.5"

    def __init__(self, api_key: str, lat: float, lon: float, timeout: int = 15) -> None:
        self.api_key = api_key.strip()
        self.lat = lat
        self.lon = lon
        self.timeout = timeout
        self.session = _build_session()

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def fetch_current_hourly(self) -> pd.DataFrame:
        """Fetch current weather + rain probability + EPA-converted air quality."""
        if not self.configured:
            return pd.DataFrame()

        try:
            w_resp = self.session.get(
                f"{self.BASE_URL}/weather",
                params={"lat": self.lat, "lon": self.lon, "appid": self.api_key, "units": "metric"},
                timeout=self.timeout,
            )
            w_resp.raise_for_status()
            w_data = w_resp.json()

            aq_resp = self.session.get(
                f"{self.BASE_URL}/air_pollution",
                params={"lat": self.lat, "lon": self.lon, "appid": self.api_key},
                timeout=self.timeout,
            )
            aq_resp.raise_for_status()
            aq_data = aq_resp.json()

            rain_prob_pct = None
            try:
                fc_resp = self.session.get(
                    f"{self.BASE_URL}/forecast",
                    params={"lat": self.lat, "lon": self.lon, "appid": self.api_key, "units": "metric", "cnt": 2},
                    timeout=self.timeout,
                )
                if fc_resp.ok:
                    items = fc_resp.json().get("list", [])
                    if items and "pop" in items[0]:
                        rain_prob_pct = float(items[0]["pop"]) * 100.0
            except Exception as exc:
                logger.debug("OpenWeather forecast pop lookup skipped: %s", exc)

            ts = _floor_hour_utc(w_data.get("dt", datetime.now(timezone.utc).timestamp()))
            main = w_data.get("main", {})
            wind = w_data.get("wind", {})
            rain = w_data.get("rain", {})
            clouds = w_data.get("clouds", {})

            components: dict[str, float | None] = {}
            aq_list = aq_data.get("list", [])
            if aq_list:
                components = aq_list[0].get("components", {})

            owm_epa_aqi = compute_us_epa_aqi(
                {
                    "pm2_5": components.get("pm2_5"),
                    "pm10": components.get("pm10"),
                    "o3": components.get("o3"),
                    "no2": components.get("no2"),
                    "so2": components.get("so2"),
                    "co": components.get("co"),
                }
            )

            wind_speed_ms = wind.get("speed")
            record = {
                "timestamp_utc": ts,
                "owm_temp_c": main.get("temp"),
                "owm_humidity_pct": main.get("humidity"),
                "owm_pressure_hpa": main.get("pressure"),
                "owm_wind_speed_kmh": float(wind_speed_ms) * 3.6 if wind_speed_ms is not None else None,
                "owm_wind_dir_deg": wind.get("deg"),
                "owm_precip_mm": float(rain.get("1h", rain.get("3h", 0.0) / 3.0 if "3h" in rain else 0.0)),
                "owm_rain_prob_pct": rain_prob_pct,
                "owm_cloud_cover_pct": clouds.get("all"),
                "owm_pm2_5": components.get("pm2_5"),
                "owm_pm10": components.get("pm10"),
                "owm_no2": components.get("no2"),
                "owm_o3": components.get("o3"),
                "owm_so2": components.get("so2"),
                "owm_co": components.get("co"),
                "owm_aqi_epa": owm_epa_aqi,
            }
            return pd.DataFrame([record])
        except Exception as exc:
            logger.warning("OpenWeather current fetch failed: %s", exc)
            return pd.DataFrame()

    def fetch_air_pollution_history(self, start_utc: datetime, end_utc: datetime) -> pd.DataFrame:
        """Fetch historical hourly pollutants from OpenWeather and convert to US EPA AQI."""
        if not self.configured:
            return pd.DataFrame()
        try:
            resp = self.session.get(
                f"{self.BASE_URL}/air_pollution/history",
                params={
                    "lat": self.lat,
                    "lon": self.lon,
                    "start": int(start_utc.timestamp()),
                    "end": int(end_utc.timestamp()),
                    "appid": self.api_key,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            rows: list[dict[str, Any]] = []
            for item in resp.json().get("list", []):
                comp = item.get("components", {})
                rows.append(
                    {
                        "timestamp_utc": _floor_hour_utc(item["dt"]),
                        "owm_pm2_5": comp.get("pm2_5"),
                        "owm_pm10": comp.get("pm10"),
                        "owm_no2": comp.get("no2"),
                        "owm_o3": comp.get("o3"),
                        "owm_so2": comp.get("so2"),
                        "owm_co": comp.get("co"),
                        "owm_aqi_epa": compute_us_epa_aqi(comp),
                    }
                )
            if not rows:
                return pd.DataFrame()
            return pd.DataFrame(rows).drop_duplicates(subset=["timestamp_utc"]).sort_values("timestamp_utc")
        except Exception as exc:
            logger.warning("OpenWeather history fetch failed: %s", exc)
            return pd.DataFrame()


class AQICNClient:
    """Client for AQICN / WAQI ground station feed (returns 0-500 US EPA AQI)."""

    BASE_URL = "https://api.waqi.info"

    def __init__(self, token: str, lat: float, lon: float, timeout: int = 15) -> None:
        self.token = token.strip()
        self.lat = lat
        self.lon = lon
        self.timeout = timeout
        self.session = _build_session()

    @property
    def configured(self) -> bool:
        return bool(self.token)

    def fetch_current_hourly(self) -> pd.DataFrame:
        if not self.configured:
            return pd.DataFrame()
        try:
            resp = self.session.get(
                f"{self.BASE_URL}/feed/geo:{self.lat};{self.lon}/",
                params={"token": self.token},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("status") != "ok":
                logger.warning("AQICN returned non-ok status: %s", payload.get("data"))
                return pd.DataFrame()

            data = payload["data"]
            raw_aqi = data.get("aqi")
            aqi_val = float(raw_aqi) if isinstance(raw_aqi, (int, float)) else None
            if aqi_val is not None:
                aqi_val = max(0.0, min(500.0, aqi_val))

            iaqi = data.get("iaqi", {})
            time_iso = data.get("time", {}).get("iso")
            ts = _floor_hour_utc(time_iso) if time_iso else _floor_hour_utc(datetime.now(timezone.utc))

            def _val(key: str) -> float | None:
                entry = iaqi.get(key)
                if isinstance(entry, dict) and isinstance(entry.get("v"), (int, float)):
                    return float(entry["v"])
                return None

            row = {
                "timestamp_utc": ts,
                "aqicn_aqi": aqi_val,
                "aqicn_pm25_subindex": _val("pm25"),
                "aqicn_pm10_subindex": _val("pm10"),
                "aqicn_temp_c": _val("t"),
                "aqicn_humidity_pct": _val("h"),
                "aqicn_pressure_hpa": _val("p"),
                "aqicn_wind_speed_kmh": (_val("w") * 3.6) if _val("w") is not None else None,
            }
            return pd.DataFrame([row])
        except Exception as exc:
            logger.warning("AQICN fetch failed: %s", exc)
            return pd.DataFrame()


class OpenMeteoClient:
    """Free hourly weather + air-quality client used for UV/rain-prob fusion and backfill."""

    FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
    ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
    AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

    def __init__(self, lat: float, lon: float, timeout: int = 20) -> None:
        self.lat = lat
        self.lon = lon
        self.timeout = timeout
        self.session = _build_session()

    def fetch_recent_and_current(self, past_days: int = 2) -> pd.DataFrame:
        """Fetch recent hourly weather and air quality up to current UTC hour."""
        now_hour = pd.Timestamp.now(tz="UTC").floor("h")
        start_date = (now_hour - timedelta(days=past_days)).strftime("%Y-%m-%d")
        end_date = now_hour.strftime("%Y-%m-%d")
        return self._fetch_range(
            weather_url=self.FORECAST_URL,
            start_date=start_date,
            end_date=end_date,
            max_timestamp=now_hour,
            include_forecast_prob=True,
        )

    def fetch_history(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Fetch historical hourly weather and air-quality series for backfill."""
        end_ts = pd.Timestamp(end_date, tz="UTC") + timedelta(hours=23)
        now_hour = pd.Timestamp.now(tz="UTC").floor("h")
        cutoff = min(end_ts, now_hour)
        return self._fetch_range(
            weather_url=self.ARCHIVE_URL,
            start_date=start_date,
            end_date=end_date,
            max_timestamp=cutoff,
            include_forecast_prob=False,
        )

    def _fetch_range(
        self,
        weather_url: str,
        start_date: str,
        end_date: str,
        max_timestamp: pd.Timestamp,
        include_forecast_prob: bool,
    ) -> pd.DataFrame:
        hourly_vars = [
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "wind_speed_10m",
            "wind_direction_10m",
            "surface_pressure",
            "cloud_cover",
            "uv_index",
        ]
        if include_forecast_prob:
            hourly_vars.append("precipitation_probability")
        else:
            hourly_vars.append("rain")

        try:
            w_params: dict[str, Any] = {
                "latitude": self.lat,
                "longitude": self.lon,
                "start_date": start_date,
                "end_date": end_date,
                "hourly": ",".join(hourly_vars),
                "timezone": "UTC",
            }
            if weather_url == self.ARCHIVE_URL:
                # Open-Meteo archive exposes shortwave_radiation; uv_index is approximated if missing
                archive_vars = [v for v in hourly_vars if v != "uv_index"] + ["shortwave_radiation"]
                w_params["hourly"] = ",".join(archive_vars)

            w_resp = self.session.get(weather_url, params=w_params, timeout=self.timeout)
            w_resp.raise_for_status()
            w_hourly = w_resp.json().get("hourly", {})
            if not w_hourly.get("time"):
                return pd.DataFrame()

            def _num_series(source: dict[str, Any], key: str, idx: pd.Index) -> pd.Series:
                raw = source.get(key)
                if raw is None:
                    return pd.Series(float("nan"), index=idx, dtype="float64")
                return pd.to_numeric(pd.Series(raw, index=idx), errors="coerce")

            w_df = pd.DataFrame({"timestamp_utc": pd.to_datetime(w_hourly["time"], utc=True)})
            w_df["openmeteo_temp_c"] = _num_series(w_hourly, "temperature_2m", w_df.index)
            w_df["openmeteo_humidity_pct"] = _num_series(w_hourly, "relative_humidity_2m", w_df.index)
            w_df["openmeteo_precip_mm"] = _num_series(w_hourly, "precipitation", w_df.index)
            w_df["openmeteo_wind_speed_kmh"] = _num_series(w_hourly, "wind_speed_10m", w_df.index)
            w_df["openmeteo_wind_dir_deg"] = _num_series(w_hourly, "wind_direction_10m", w_df.index)
            w_df["openmeteo_pressure_hpa"] = _num_series(w_hourly, "surface_pressure", w_df.index)
            w_df["openmeteo_cloud_cover_pct"] = _num_series(w_hourly, "cloud_cover", w_df.index)

            if "uv_index" in w_hourly:
                w_df["openmeteo_uv_index"] = _num_series(w_hourly, "uv_index", w_df.index)
            elif "shortwave_radiation" in w_hourly:
                # Clear-sky irradiance to UV index approximation (~0.04 * W/m2 / 2.5 -> W/m2 * 0.0115)
                rad = _num_series(w_hourly, "shortwave_radiation", w_df.index).fillna(0.0)
                w_df["openmeteo_uv_index"] = (rad * 0.0115).clip(lower=0.0, upper=14.0).round(2)
            else:
                w_df["openmeteo_uv_index"] = pd.NA

            if "precipitation_probability" in w_hourly:
                w_df["openmeteo_rain_prob_pct"] = _num_series(w_hourly, "precipitation_probability", w_df.index)
            else:
                # Derive calibrated hourly rain probability proxy from realized rainfall + cloud cover in archive
                precip = w_df["openmeteo_precip_mm"].fillna(0.0)
                cloud = w_df["openmeteo_cloud_cover_pct"].fillna(0.0)
                prob = (precip > 0.05).astype(float) * 85.0 + (precip <= 0.05).astype(float) * (cloud * 0.25)
                w_df["openmeteo_rain_prob_pct"] = prob.clip(0.0, 100.0).round(1)

            # Air quality archive/forecast
            aq_df = pd.DataFrame()
            try:
                aq_resp = self.session.get(
                    self.AQ_URL,
                    params={
                        "latitude": self.lat,
                        "longitude": self.lon,
                        "start_date": start_date,
                        "end_date": end_date,
                        "hourly": "pm2_5,pm10,nitrogen_dioxide,ozone,sulphur_dioxide,carbon_monoxide,us_aqi",
                        "timezone": "UTC",
                    },
                    timeout=self.timeout,
                )
                if aq_resp.ok:
                    aq_h = aq_resp.json().get("hourly", {})
                    if aq_h.get("time"):
                        aq_df = pd.DataFrame({"timestamp_utc": pd.to_datetime(aq_h["time"], utc=True)})
                        aq_df["openmeteo_pm2_5"] = _num_series(aq_h, "pm2_5", aq_df.index)
                        aq_df["openmeteo_pm10"] = _num_series(aq_h, "pm10", aq_df.index)
                        aq_df["openmeteo_no2"] = _num_series(aq_h, "nitrogen_dioxide", aq_df.index)
                        aq_df["openmeteo_o3"] = _num_series(aq_h, "ozone", aq_df.index)
                        aq_df["openmeteo_so2"] = _num_series(aq_h, "sulphur_dioxide", aq_df.index)
                        aq_df["openmeteo_co"] = _num_series(aq_h, "carbon_monoxide", aq_df.index)
                        us_aqi_direct = _num_series(aq_h, "us_aqi", aq_df.index)
                        computed_aqi = aq_df.apply(
                            lambda r: compute_us_epa_aqi(
                                {
                                    "pm2_5": r["openmeteo_pm2_5"],
                                    "pm10": r["openmeteo_pm10"],
                                    "no2": r["openmeteo_no2"],
                                    "o3": r["openmeteo_o3"],
                                    "so2": r["openmeteo_so2"],
                                    "co": r["openmeteo_co"],
                                }
                            ),
                            axis=1,
                        )
                        aq_df["openmeteo_aqi_epa"] = us_aqi_direct.combine_first(computed_aqi).clip(0.0, 500.0)
            except Exception as exc:
                logger.warning("Open-Meteo AQ fetch failed: %s", exc)

            merged = w_df if aq_df.empty else w_df.merge(aq_df, on="timestamp_utc", how="left")
            merged = merged[merged["timestamp_utc"] <= max_timestamp]
            return merged.drop_duplicates(subset=["timestamp_utc"]).sort_values("timestamp_utc").reset_index(drop=True)
        except Exception as exc:
            logger.warning("Open-Meteo fetch failed: %s", exc)
            return pd.DataFrame()
