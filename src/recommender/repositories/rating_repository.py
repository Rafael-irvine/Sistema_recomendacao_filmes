"""Acesso a dados para Rating (preferências do usuário)."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from recommender.db.models import Rating


def upsert(db: Session, *, user_id: int, item_id: int, score: float) -> Rating:
    """Cria a avaliação ou atualiza a nota se o usuário já avaliou esse item antes."""
    rating = db.execute(
        select(Rating).where(Rating.user_id == user_id, Rating.item_id == item_id)
    ).scalar_one_or_none()
    if rating is None:
        rating = Rating(user_id=user_id, item_id=item_id, score=score)
        db.add(rating)
    else:
        rating.score = score
    db.commit()
    db.refresh(rating)
    return rating


def list_by_user(db: Session, user_id: int) -> list[Rating]:
    return list(db.execute(select(Rating).where(Rating.user_id == user_id)).scalars().all())
