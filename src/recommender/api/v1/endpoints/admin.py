"""Endpoints administrativos: healthcheck e retreino do modelo."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from recommender.api.deps import DbSession
from recommender.core.config import get_settings
from recommender.ml.training import train_and_persist

router = APIRouter(tags=["admin"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/admin/retrain")
def retrain(request: Request, db: DbSession) -> dict[str, str]:
    """Retreina o modelo híbrido com os dados atuais do banco e recarrega o artefato em memória."""
    settings = get_settings()
    try:
        model = train_and_persist(db, settings)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    request.app.state.model = model
    return {
        "status": "retrained",
        "users": str(len(model.collaborative.user_index)),
        "items": str(len(model.collaborative.item_index)),
    }
