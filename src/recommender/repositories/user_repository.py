"""Acesso a dados para User."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from recommender.db.models import User


def create(db: Session, *, name: str, email: str) -> User:
    user = User(name=name, email=email)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def get_by_id(db: Session, user_id: int) -> User | None:
    return db.get(User, user_id)


def get_by_email(db: Session, email: str) -> User | None:
    return db.execute(select(User).where(User.email == email)).scalar_one_or_none()


def list_all(db: Session, *, limit: int = 100, offset: int = 0) -> list[User]:
    return list(db.execute(select(User).offset(offset).limit(limit)).scalars().all())
