"""Popula o banco com o dataset MovieLens: filmes, usuários sintéticos e ratings.

Os IDs de filme/usuário do MovieLens são preservados como chave primária para que o catálogo
do banco corresponda exatamente ao CSV usado no treino (`scripts/train_model.py`). Idempotente:
pode ser executado várias vezes sem duplicar registros.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import select, text

from recommender.core.config import get_settings
from recommender.db.models import Base, Item, Rating, User
from recommender.db.session import SessionLocal, engine

logger = logging.getLogger(__name__)


def _reset_pg_sequence(table: str, column: str) -> None:
    """Realinha a sequence do Postgres após inserts com PK explícita (no-op em outros dialetos)."""
    if engine.dialect.name != "postgresql":
        return
    with engine.begin() as conn:
        conn.execute(
            text(
                f"SELECT setval(pg_get_serial_sequence('{table}', '{column}'), "
                f"COALESCE((SELECT MAX({column}) FROM {table}), 1))"
            )
        )


def seed(data_dir: Path) -> None:
    movies = pd.read_csv(data_dir / "movies.csv")
    ratings = pd.read_csv(data_dir / "ratings.csv")

    db = SessionLocal()
    try:
        existing_items = set(db.execute(select(Item.id)).scalars().all())
        new_items = [
            Item(id=int(row.movieId), title=row.title, genres=row.genres)
            for row in movies.itertuples()
            if int(row.movieId) not in existing_items
        ]
        db.bulk_save_objects(new_items)
        db.commit()
        logger.info("Itens inseridos: %d", len(new_items))

        existing_users = set(db.execute(select(User.id)).scalars().all())
        new_users = [
            User(
                id=int(uid), name=f"MovieLens User {uid}", email=f"movielens_user_{uid}@example.com"
            )
            for uid in ratings["userId"].unique()
            if int(uid) not in existing_users
        ]
        db.bulk_save_objects(new_users)
        db.commit()
        logger.info("Usuários inseridos: %d", len(new_users))

        existing_ratings = set(db.execute(select(Rating.user_id, Rating.item_id)).all())
        new_ratings = [
            Rating(user_id=int(row.userId), item_id=int(row.movieId), score=float(row.rating))
            for row in ratings.itertuples()
            if (int(row.userId), int(row.movieId)) not in existing_ratings
        ]
        db.bulk_save_objects(new_ratings)
        db.commit()
        logger.info("Ratings inseridos: %d", len(new_ratings))
    finally:
        db.close()

    _reset_pg_sequence("items", "id")
    _reset_pg_sequence("users", "id")
    _reset_pg_sequence("ratings", "id")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    data_dir = settings.data_dir / "ml-latest-small"
    if not (data_dir / "movies.csv").exists():
        raise FileNotFoundError(
            f"Dataset não encontrado em {data_dir}. "
            "Execute primeiro: poetry run python scripts/download_data.py"
        )

    Base.metadata.create_all(bind=engine)
    seed(data_dir)


if __name__ == "__main__":
    main()
