"""Fixtures compartilhadas pelos testes.

Define `DATABASE_URL` para um SQLite local de teste *antes* de importar qualquer módulo da
aplicação — `recommender.db.session` cria a engine na importação, então a variável de ambiente
precisa existir antes desse primeiro import.
"""

from __future__ import annotations

import os
from pathlib import Path

TEST_DB_PATH = Path(__file__).parent / "test_recommender.db"
TEST_MODELS_DIR = Path(__file__).parent / "test_models"
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB_PATH}"
os.environ["MODELS_DIR"] = str(TEST_MODELS_DIR)

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from recommender.db.models import Base  # noqa: E402
from recommender.db.session import engine  # noqa: E402
from recommender.main import app  # noqa: E402
from recommender.ml.collaborative import CollaborativeModel  # noqa: E402
from recommender.ml.content_based import ContentBasedModel  # noqa: E402
from recommender.ml.hybrid import HybridModel, PopularityModel  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_db():
    """Garante um schema limpo a cada teste, isolando os dados entre os casos."""
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def _synthetic_items() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": [1, 2, 3, 4],
            "genres": ["Action|Sci-Fi", "Action|Adventure", "Comedy|Romance", "Drama"],
        }
    )


def _synthetic_ratings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 3, 3, 3, 3],
            "item_id": [1, 2, 3, 1, 4, 1, 2, 3, 4],
            "score": [5.0, 4.5, 2.0, 4.0, 3.0, 5.0, 4.0, 1.0, 3.5],
        }
    )


def build_synthetic_hybrid_model(cold_start_threshold: int = 2) -> HybridModel:
    """Modelo híbrido pequeno e determinístico para testes, sem depender do MovieLens completo."""
    ratings = _synthetic_ratings()
    return HybridModel(
        collaborative=CollaborativeModel.fit(ratings, n_components=2),
        content_based=ContentBasedModel.fit(_synthetic_items()),
        popularity=PopularityModel.fit(ratings),
        collaborative_weight=0.7,
        cold_start_threshold=cold_start_threshold,
    )


@pytest.fixture
def trained_model() -> HybridModel:
    return build_synthetic_hybrid_model()
