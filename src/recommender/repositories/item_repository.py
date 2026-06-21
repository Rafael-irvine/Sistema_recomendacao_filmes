"""Acesso a dados para Item, incluindo a conversão entre lista de gêneros (API) e a
string separada por '|' usada para armazenamento (mesmo formato do MovieLens)."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from recommender.db.models import Item


def genres_to_list(genres: str) -> list[str]:
    return [g for g in genres.split("|") if g]


def genres_to_str(genres: list[str]) -> str:
    return "|".join(genres)


def create(db: Session, *, title: str, genres: list[str]) -> Item:
    item = Item(title=title, genres=genres_to_str(genres))
    db.add(item)
    db.commit()
    db.refresh(item)
    return item


def get_by_id(db: Session, item_id: int) -> Item | None:
    return db.get(Item, item_id)


def list_all(db: Session, *, limit: int = 100, offset: int = 0) -> list[Item]:
    return list(db.execute(select(Item).offset(offset).limit(limit)).scalars().all())
