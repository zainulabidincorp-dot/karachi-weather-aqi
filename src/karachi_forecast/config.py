from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    city_name: str = os.getenv("CITY_NAME", "Karachi")
    country_code: str = os.getenv("COUNTRY_CODE", "PK")
    city_lat: float = float(os.getenv("CITY_LAT", "24.8607"))
    city_lon: float = float(os.getenv("CITY_LON", "67.0011"))
    timezone: str = os.getenv("TIMEZONE", "Asia/Karachi")

    openweather_api_key: str = os.getenv("OPENWEATHER_API_KEY", "")
    aqicn_api_token: str = os.getenv("AQICN_API_TOKEN", "")

    hopsworks_api_key: str = os.getenv("HOPSWORKS_API_KEY", "")
    hopsworks_project: str = os.getenv("HOPSWORKS_PROJECT", "karachi_air_weather")
    hopsworks_host: str = os.getenv("HOPSWORKS_HOST", "c.app.hopsworks.ai")

    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    storage_backend: str = os.getenv("STORAGE_BACKEND", "auto")
    local_data_dir: Path = PROJECT_ROOT / os.getenv("LOCAL_DATA_DIR", "data")
    artifacts_dir: Path = PROJECT_ROOT / os.getenv("ARTIFACTS_DIR", "artifacts")

    github_token: str = os.getenv("GITHUB_TOKEN", "")
    github_repository: str = os.getenv("GITHUB_REPOSITORY", "")

    @property
    def use_hopsworks(self) -> bool:
        if self.storage_backend == "local":
            return False
        if self.storage_backend == "hopsworks":
            return True
        return bool(self.hopsworks_api_key.strip())


def get_settings() -> Settings:
    return Settings()
