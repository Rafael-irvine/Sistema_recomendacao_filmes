# Sistema de Recomendação de Filmes — MovieLens

Sistema de recomendação híbrido (filtragem colaborativa + baseada em conteúdo) exposto via
API REST com **FastAPI**, persistido em **PostgreSQL** e containerizado com **Docker**.
Ambiente gerenciado com **Poetry**. Dataset: [MovieLens `ml-latest-small`](https://grouplens.org/datasets/movielens/latest/)
(~100k avaliações, ~9k filmes, ~600 usuários).

> Atividade da disciplina de Inteligência Artificial — CEUB, 7º semestre.

## Sumário

- [Arquitetura](#arquitetura)
- [Modelo de recomendação](#modelo-de-recomendação)
- [Como executar](#como-executar)
- [Endpoints da API](#endpoints-da-api)
- [Testes](#testes)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Decisões de design](#decisões-de-design)

## Arquitetura

```
Cliente HTTP
     │
     ▼
FastAPI (src/recommender/api)        ── valida request, delega para repositories/services
     │
     ├──► repositories  ──► SQLAlchemy ──► PostgreSQL (users, items, ratings)
     │
     └──► services/recommendation_service ──► ml/hybrid.HybridModel (em memória, app.state)
                                                     │
                                          carregado de models/hybrid_model.joblib
                                          (treinado offline por scripts/train_model.py)
```

A API nunca treina o modelo na requisição — ela apenas o **consulta**. O treino é um processo
offline (`scripts/train_model.py` ou `POST /api/v1/admin/retrain`) que lê o estado atual do
banco, ajusta o modelo híbrido e persiste os artefatos em `models/`. Mais detalhes em
[`docs/architecture.md`](docs/architecture.md).

## Modelo de recomendação

Abordagem **híbrida**, combinando três sinais:

1. **Filtragem colaborativa** — fatoração de matriz (`TruncatedSVD`, scikit-learn) sobre a
   matriz usuário-item de ratings, com viés de usuário/item e média global.
2. **Filtragem baseada em conteúdo** — TF-IDF sobre os gêneros dos filmes + similaridade de
   cosseno, agregada pelas notas que o usuário já deu.
3. **Popularidade (fallback)** — média bayesiana de avaliações, usada quando não há sinal
   suficiente de CF/CB (usuário novo, "cold-start").

O peso entre CF e CB é configurável (`HYBRID_COLLABORATIVE_WEIGHT`, padrão 0.7/0.3). Usuários
com menos de `COLD_START_RATING_THRESHOLD` avaliações (padrão 5) recebem recomendações
baseadas inteiramente em conteúdo + popularidade, já que o componente colaborativo não é
confiável com tão pouco histórico. Veja [`docs/architecture.md`](docs/architecture.md) para a
justificativa completa de cada escolha.

## Como executar

### Opção A — Docker (recomendado)

Requer Docker e Docker Compose.

```bash
cp .env.example .env

# Sobe Postgres + API
docker compose up --build -d

# Baixa o MovieLens, popula o banco e treina o modelo (roda uma vez)
docker compose run --rm trainer

# Recarrega o modelo recém-treinado na API em execução
curl -X POST http://localhost:8000/api/v1/admin/retrain
```

A API estará em `http://localhost:8000` e a documentação interativa (Swagger UI) em
`http://localhost:8000/docs`.

### Opção B — Poetry (ambiente local)

Requer Python 3.12 e [Poetry](https://python-poetry.org/) instalados. Requer também um
PostgreSQL acessível (ajuste `DATABASE_URL` no `.env`), ou aponte para um SQLite local para
testar rapidamente sem subir banco algum.

```bash
poetry install

cp .env.example .env
# Para testar sem Postgres, troque no .env:
#   DATABASE_URL=sqlite:///./recommender.db

poetry run python scripts/download_data.py   # baixa o MovieLens em data/
poetry run python scripts/seed_db.py         # popula o banco
poetry run python scripts/train_model.py     # treina e salva o modelo em models/

poetry run uvicorn recommender.main:app --reload
```

Atalhos equivalentes estão disponíveis no `Makefile` (`make install`, `make run`, `make train`,
`make docker-up`, etc.) para quem tiver `make` disponível.

## Endpoints da API

Todos sob o prefixo `/api/v1`. Documentação interativa completa em `/docs` (Swagger) e
`/redoc` (ReDoc).

| Método | Rota                                  | Descrição                                   |
|--------|----------------------------------------|----------------------------------------------|
| POST   | `/users`                               | Cria um usuário                               |
| GET    | `/users/{user_id}`                     | Detalhe de um usuário                         |
| POST   | `/items`                               | Cria um item (filme)                          |
| GET    | `/items/{item_id}`                     | Detalhe de um item                            |
| GET    | `/items`                               | Lista itens (paginado)                        |
| PUT    | `/users/{user_id}/ratings`             | Adiciona/atualiza a preferência de um usuário |
| GET    | `/users/{user_id}/ratings`             | Lista as preferências de um usuário           |
| GET    | `/users/{user_id}/recommendations`     | Recomendações híbridas para o usuário         |
| POST   | `/admin/retrain`                       | Retreina o modelo com os dados atuais do banco|
| GET    | `/health`                              | Healthcheck                                   |

Exemplo de fluxo completo:

```bash
# Cria usuário
curl -X POST localhost:8000/api/v1/users \
  -H "Content-Type: application/json" \
  -d '{"name": "Ana", "email": "ana@example.com"}'

# Avalia um filme (item_id=1 já existe após o seed do MovieLens)
curl -X PUT localhost:8000/api/v1/users/1/ratings \
  -H "Content-Type: application/json" \
  -d '{"item_id": 1, "score": 5.0}'

# Pede recomendações
curl localhost:8000/api/v1/users/1/recommendations?top_n=5
```

## Testes

```bash
poetry run pytest          # roda toda a suíte com cobertura (configurado em pyproject.toml)
```

- Testes de API usam um SQLite isolado por execução (`tests/conftest.py`), sem depender de um
  Postgres rodando.
- Testes de ML usam um dataset sintético pequeno e determinístico (não o MovieLens completo),
  para serem rápidos e não-flaky.
- Qualidade de código verificada com `ruff` (lint), `black` (formatação) e `mypy` (tipos):
  `make lint` / `make format`.

## Estrutura do projeto

```
src/recommender/
├── main.py            # app FastAPI + lifespan (carrega modelo, cria schema)
├── core/               # configuração (Settings) e logging
├── db/                 # engine/sessão SQLAlchemy + modelos ORM (User, Item, Rating)
├── schemas/            # contratos Pydantic da API
├── api/v1/endpoints/   # rotas HTTP (users, items, ratings, recommendations, admin)
├── repositories/       # acesso a dados (CRUD sobre os modelos ORM)
├── ml/                 # content_based, collaborative, hybrid, training, artifacts
└── services/           # orquestra repositories + ml para servir a API
scripts/                # download_data.py, seed_db.py, train_model.py
tests/                  # testes de API (httpx/TestClient) e de ML (pytest)
```

## Decisões de design

Resumo — justificativas completas em [`docs/architecture.md`](docs/architecture.md):

- **`TruncatedSVD` (scikit-learn) em vez de `implicit`/`scikit-surprise`** para a filtragem
  colaborativa: essas libs exigem compilação C e têm histórico de problemas de build em
  Windows; scikit-learn já é citado no enunciado e não tem essa fragilidade.
- **SQLAlchemy síncrono** em vez de async: FastAPI já executa `def` síncronos em threadpool,
  evitando a complexidade de sessões assíncronas sem necessidade real neste escopo.
- **Sem Alembic**: o schema é criado via `Base.metadata.create_all()` no startup. Migrações
  formais são overkill para o escopo da atividade (sem histórico de alterações de schema em
  produção a versionar).
- **Treino offline, não on-request**: treinar a cada chamada seria caro e não-determinístico
  sob carga; o modelo é treinado por script/endpoint administrativo e servido como artefato
  em memória.
