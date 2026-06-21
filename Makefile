.PHONY: install run test lint format download-data seed-db train docker-up docker-down docker-train

install:
	poetry install

run:
	poetry run uvicorn recommender.main:app --reload

test:
	poetry run pytest

lint:
	poetry run ruff check src tests scripts
	poetry run mypy src

format:
	poetry run black src tests scripts
	poetry run ruff check --fix src tests scripts

download-data:
	poetry run python scripts/download_data.py

seed-db:
	poetry run python scripts/seed_db.py

train:
	poetry run python scripts/train_model.py

docker-up:
	docker compose up --build

docker-down:
	docker compose down

docker-train:
	docker compose run --rm trainer
