"""Orquestra repositórios + modelo híbrido para servir recomendações via API."""

from __future__ import annotations

from sqlalchemy.orm import Session

from recommender.db.models import User
from recommender.ml.hybrid import HybridModel
from recommender.repositories import item_repository, rating_repository
from recommender.schemas.recommendation import RecommendationItem


class ModelNotTrainedError(RuntimeError):
    """Levantado quando ainda não existe um modelo treinado disponível."""


def get_recommendations(
    db: Session,
    model: HybridModel | None,
    user: User,
    top_n: int,
) -> list[RecommendationItem]:
    if model is None:
        raise ModelNotTrainedError(
            "Nenhum modelo treinado disponível. "
            "Rode scripts/train_model.py ou chame POST /api/v1/admin/retrain."
        )

    ratings = rating_repository.list_by_user(db, user.id)
    rated_items = {r.item_id: r.score for r in ratings}

    ranked = model.recommend(user_id=user.id, rated_items=rated_items, top_n=top_n)

    results = []
    for item_id, score in ranked:
        item = item_repository.get_by_id(db, item_id)
        if item is None:
            continue
        results.append(RecommendationItem(item_id=item_id, title=item.title, score=round(score, 4)))
    return results
