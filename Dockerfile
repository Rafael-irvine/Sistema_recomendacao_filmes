# syntax=docker/dockerfile:1
FROM python:3.12-slim AS builder

ENV POETRY_VERSION=2.3.2 \
    POETRY_VIRTUALENVS_IN_PROJECT=true \
    POETRY_NO_INTERACTION=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN pip install "poetry==${POETRY_VERSION}"

# Camada de dependências: fica em cache enquanto pyproject.toml/poetry.lock não mudarem.
COPY pyproject.toml poetry.lock README.md ./
RUN poetry install --only main --no-root

# Instala o próprio pacote (rápido — as dependências já foram resolvidas acima).
COPY src ./src
RUN poetry install --only main


FROM python:3.12-slim AS runtime

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src ./src
COPY scripts ./scripts

RUN mkdir -p /app/models /app/data && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "recommender.main:app", "--host", "0.0.0.0", "--port", "8000"]
