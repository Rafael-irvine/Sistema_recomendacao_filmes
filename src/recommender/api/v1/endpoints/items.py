"""Endpoints para gestão de itens (filmes)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from recommender.api.deps import DbSession
from recommender.db.models import Item
from recommender.repositories import item_repository
from recommender.schemas.item import ItemCreate, ItemRead

router = APIRouter(prefix="/items", tags=["items"])


def _to_read(item: Item) -> ItemRead:
    return ItemRead(
        id=item.id, title=item.title, genres=item_repository.genres_to_list(item.genres)
    )


@router.post("", response_model=ItemRead, status_code=status.HTTP_201_CREATED)
def create_item(payload: ItemCreate, db: DbSession) -> ItemRead:
    item = item_repository.create(db, title=payload.title, genres=payload.genres)
    return _to_read(item)


@router.get("", response_model=list[ItemRead])
def list_items(db: DbSession, limit: int = 100, offset: int = 0) -> list[ItemRead]:
    items = item_repository.list_all(db, limit=limit, offset=offset)
    return [_to_read(i) for i in items]


@router.get("/{item_id}", response_model=ItemRead)
def get_item(item_id: int, db: DbSession) -> ItemRead:
    item = item_repository.get_by_id(db, item_id)
    if item is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Item não encontrado.")
    return _to_read(item)
