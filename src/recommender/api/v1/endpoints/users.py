"""Endpoints para gestão de usuários."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from recommender.api.deps import DbSession
from recommender.repositories import user_repository
from recommender.schemas.user import UserCreate, UserRead

router = APIRouter(prefix="/users", tags=["users"])


@router.post("", response_model=UserRead, status_code=status.HTTP_201_CREATED)
def create_user(payload: UserCreate, db: DbSession) -> UserRead:
    if user_repository.get_by_email(db, payload.email):
        raise HTTPException(status.HTTP_409_CONFLICT, detail="Já existe um usuário com esse email.")
    user = user_repository.create(db, name=payload.name, email=payload.email)
    return UserRead.model_validate(user)


@router.get("", response_model=list[UserRead])
def list_users(db: DbSession, limit: int = 100, offset: int = 0) -> list[UserRead]:
    users = user_repository.list_all(db, limit=limit, offset=offset)
    return [UserRead.model_validate(u) for u in users]


@router.get("/{user_id}", response_model=UserRead)
def get_user(user_id: int, db: DbSession) -> UserRead:
    user = user_repository.get_by_id(db, user_id)
    if user is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Usuário não encontrado.")
    return UserRead.model_validate(user)
