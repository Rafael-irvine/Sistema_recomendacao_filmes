"""Endpoints de preferências (ratings) — cobre 'atualizar preferências de um usuário'."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from recommender.api.deps import DbSession
from recommender.repositories import item_repository, rating_repository, user_repository
from recommender.schemas.rating import RatingCreate, RatingRead

router = APIRouter(prefix="/users/{user_id}/ratings", tags=["ratings"])


@router.put("", response_model=RatingRead)
def upsert_rating(user_id: int, payload: RatingCreate, db: DbSession) -> RatingRead:
    """Adiciona uma nova preferência ou atualiza a nota se o usuário já avaliou esse item."""
    if user_repository.get_by_id(db, user_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Usuário não encontrado.")
    if item_repository.get_by_id(db, payload.item_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Item não encontrado.")

    rating = rating_repository.upsert(
        db, user_id=user_id, item_id=payload.item_id, score=payload.score
    )
    return RatingRead.model_validate(rating)


@router.get("", response_model=list[RatingRead])
def list_ratings(user_id: int, db: DbSession) -> list[RatingRead]:
    if user_repository.get_by_id(db, user_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Usuário não encontrado.")
    ratings = rating_repository.list_by_user(db, user_id)
    return [RatingRead.model_validate(r) for r in ratings]
