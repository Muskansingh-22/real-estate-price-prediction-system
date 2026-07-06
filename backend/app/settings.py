from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Real Estate Price Predictor"
    app_version: str = "1.0.0"
    environment: str = "local"
    model_path: Path = Path("models/production_model.joblib")
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_prefix="REAL_ESTATE_")


settings = Settings()