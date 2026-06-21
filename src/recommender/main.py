"""Ponto de entrada da aplicação FastAPI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from recommender.api.v1.router import api_router
from recommender.core.config import get_settings
from recommender.core.logging import configure_logging
from recommender.db.models import Base
from recommender.db.session import engine
from recommender.ml.artifacts import load_model

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    Base.metadata.create_all(bind=engine)
    app.state.model = load_model(settings.models_dir)
    yield


def create_app() -> FastAPI:
    app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
    app.include_router(api_router, prefix=settings.api_v1_prefix)
    return app


app = create_app()
