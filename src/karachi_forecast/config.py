from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_or_secret(key: str, default: str = "") -> str:
    val = os.getenv(key)
    if val is not None and val != "":
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


@dataclass(frozen=True)
class Settings:
    city_name: str = _env_or_secret("CITY_NAME", "Karachi")
    country_code: str = _env_or_secret("COUNTRY_CODE", "PK")
    city_lat: float = float(_env_or_secret("CITY_LAT", "24.8607"))
    city_lon: float = float(_env_or_secret("CITY_LON", "67.0011"))
    timezone: str = _env_or_secret("TIMEZONE", "Asia/Karachi")

    openweather_api_key: str = _env_or_secret("OPENWEATHER_API_KEY", "")
    aqicn_api_token: str = _env_or_secret("AQICN_API_TOKEN", "")

    hopsworks_api_key: str = _env_or_secret("HOPSWORKS_API_KEY", "")
    hopsworks_project: str = _env_or_secret("HOPSWORKS_PROJECT", "Karachi_agent_weather")
    hopsworks_host: str = _env_or_secret("HOPSWORKS_HOST", "eu-west.cloud.hopsworks.ai")

    groq_api_key: str = _env_or_secret("GROQ_API_KEY", "")
    groq_model: str = _env_or_secret("GROQ_MODEL", "openai/gpt-oss-120b")

    storage_backend: str = _env_or_secret("STORAGE_BACKEND", "auto")
    local_data_dir: Path = PROJECT_ROOT / _env_or_secret("LOCAL_DATA_DIR", "data")
    artifacts_dir: Path = PROJECT_ROOT / _env_or_secret("ARTIFACTS_DIR", "artifacts")

    github_token: str = _env_or_secret("GITHUB_TOKEN", "")
    github_repository: str = _env_or_secret("GITHUB_REPOSITORY", "")

    @property
    def use_hopsworks(self) -> bool:
        if self.storage_backend == "local":
            return False
        if self.storage_backend == "hopsworks":
            return True
        return bool(self.hopsworks_api_key.strip())


def get_settings() -> Settings:
    return Settings()
