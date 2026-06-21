"""Treina o modelo híbrido a partir dos dados do banco e persiste os artefatos em `models/`."""

from __future__ import annotations

import logging

from recommender.core.config import get_settings
from recommender.db.session import SessionLocal
from recommender.ml.training import train_and_persist

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    db = SessionLocal()
    try:
        model = train_and_persist(db, settings)
        logger.info(
            "Modelo treinado: %d usuários, %d itens (SVD k=%d) — artefato salvo em %s",
            len(model.collaborative.user_index),
            len(model.collaborative.item_index),
            model.collaborative.user_factors.shape[1],
            settings.models_dir,
        )
    finally:
        db.close()


if __name__ == "__main__":
    main()
