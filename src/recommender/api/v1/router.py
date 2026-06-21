"""Agrega os routers de cada domínio sob o prefixo /api/v1."""

from __future__ import annotations

from fastapi import APIRouter

from recommender.api.v1.endpoints import admin, items, ratings, recommendations, users

api_router = APIRouter()
api_router.include_router(users.router)
api_router.include_router(items.router)
api_router.include_router(ratings.router)
api_router.include_router(recommendations.router)
api_router.include_router(admin.router)
