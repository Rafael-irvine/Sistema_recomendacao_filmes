"""Baixa e extrai o dataset MovieLens ml-latest-small (GroupLens) para `data/ml-latest-small/`."""

from __future__ import annotations

import io
import logging
import zipfile

import requests

from recommender.core.config import get_settings

logger = logging.getLogger(__name__)

DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def download_and_extract() -> None:
    settings = get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    target_dir = settings.data_dir / "ml-latest-small"

    if (target_dir / "movies.csv").exists() and (target_dir / "ratings.csv").exists():
        logger.info("Dataset já presente em %s — pulando download.", target_dir)
        return

    logger.info("Baixando dataset de %s ...", DATASET_URL)
    response = requests.get(DATASET_URL, timeout=60)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        zf.extractall(settings.data_dir)

    logger.info("Dataset extraído em %s", target_dir)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    download_and_extract()


if __name__ == "__main__":
    main()
