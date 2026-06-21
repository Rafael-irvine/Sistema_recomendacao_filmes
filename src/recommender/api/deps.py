"""Dependencies compartilhadas pelos endpoints (sessão de DB e modelo treinado)."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from recommender.db.session import get_db
from recommender.ml.hybrid import HybridModel

DbSession = Annotated[Session, Depends(get_db)]


def get_model(request: Request) -> HybridModel | None:
    """Modelo híbrido carregado no startup da aplicação (`app.state.model`)."""
    return request.app.state.model


ModelDep = Annotated[HybridModel | None, Depends(get_model)]
