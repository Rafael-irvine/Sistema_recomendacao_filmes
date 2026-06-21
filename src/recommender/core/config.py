"""Configuração da aplicação via variáveis de ambiente (pydantic-settings)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Sistema de Recomendação"
    api_v1_prefix: str = "/api/v1"
    environment: str = "development"

    database_url: str = "sqlite:///./recommender.db"

    models_dir: Path = BASE_DIR / "models"
    data_dir: Path = BASE_DIR / "data"

    # Pesos do modelo híbrido e limiar de cold-start.
    hybrid_collaborative_weight: float = 0.7
    cold_start_rating_threshold: int = 5
    svd_n_components: int = 50

    default_top_n: int = 10


@lru_cache
def get_settings() -> Settings:
    return Settings()
