"""Pipeline de treino: lê dados do banco, treina o modelo híbrido e persiste os artefatos."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from recommender.core.config import Settings
from recommender.db.models import Item, Rating
from recommender.ml.artifacts import save_model
from recommender.ml.collaborative import CollaborativeModel
from recommender.ml.content_based import ContentBasedModel
from recommender.ml.hybrid import HybridModel, PopularityModel


def load_training_data(db: Session) -> tuple[pd.DataFrame, pd.DataFrame]:
    items_rows = db.execute(select(Item.id, Item.genres)).all()
    ratings_rows = db.execute(select(Rating.user_id, Rating.item_id, Rating.score)).all()

    items = pd.DataFrame(items_rows, columns=["item_id", "genres"])
    ratings = pd.DataFrame(ratings_rows, columns=["user_id", "item_id", "score"])
    return items, ratings


def train_hybrid_model(
    items: pd.DataFrame, ratings: pd.DataFrame, settings: Settings
) -> HybridModel:
    if items.empty:
        raise ValueError("Não há itens cadastrados para treinar o modelo.")
    if ratings.empty:
        raise ValueError("Não há avaliações (ratings) cadastradas para treinar o modelo.")

    content_based = ContentBasedModel.fit(items)
    collaborative = CollaborativeModel.fit(ratings, n_components=settings.svd_n_components)
    popularity = PopularityModel.fit(ratings)

    return HybridModel(
        collaborative=collaborative,
        content_based=content_based,
        popularity=popularity,
        collaborative_weight=settings.hybrid_collaborative_weight,
        cold_start_threshold=settings.cold_start_rating_threshold,
    )


def train_and_persist(db: Session, settings: Settings) -> HybridModel:
    items, ratings = load_training_data(db)
    model = train_hybrid_model(items, ratings, settings)
    save_model(model, settings.models_dir)
    return model
