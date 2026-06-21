"""Endpoint de recomendações para um usuário específico."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, status

from recommender.api.deps import DbSession, ModelDep
from recommender.core.config import get_settings
from recommender.repositories import user_repository
from recommender.schemas.recommendation import RecommendationResponse
from recommender.services import recommendation_service
from recommender.services.recommendation_service import ModelNotTrainedError

router = APIRouter(prefix="/users/{user_id}/recommendations", tags=["recommendations"])

settings = get_settings()


@router.get("", response_model=RecommendationResponse)
def get_recommendations(
    user_id: int,
    db: DbSession,
    model: ModelDep,
    top_n: int = Query(default=settings.default_top_n, ge=1, le=100),
) -> RecommendationResponse:
    user = user_repository.get_by_id(db, user_id)
    if user is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Usuário não encontrado.")

    try:
        items = recommendation_service.get_recommendations(db, model, user, top_n)
    except ModelNotTrainedError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    return RecommendationResponse(user_id=user_id, items=items)
