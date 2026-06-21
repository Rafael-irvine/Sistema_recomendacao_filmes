"""Persistência (save/load) dos artefatos do modelo híbrido treinado, via joblib."""

from __future__ import annotations

from pathlib import Path

import joblib

from recommender.ml.hybrid import HybridModel

ARTIFACT_FILENAME = "hybrid_model.joblib"


def save_model(model: HybridModel, models_dir: Path) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / ARTIFACT_FILENAME
    joblib.dump(model, path)
    return path


def load_model(models_dir: Path) -> HybridModel | None:
    path = models_dir / ARTIFACT_FILENAME
    if not path.exists():
        return None
    return joblib.load(path)
