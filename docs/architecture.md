# Arquitetura e decisões de design

## Fluxo de dados

```
                    ┌─────────────────────────┐
                    │  MovieLens ml-latest-    │
                    │  small (movies/ratings)  │
                    └────────────┬─────────────┘
                                  │ scripts/download_data.py
                                  ▼
                    ┌─────────────────────────┐
                    │   data/ml-latest-small/  │
                    └────────────┬─────────────┘
                                  │ scripts/seed_db.py
                                  ▼
┌──────────────┐    ┌─────────────────────────┐    ┌──────────────────┐
│  Clientes    │───►│  FastAPI (api/v1)        │───►│  PostgreSQL       │
│  HTTP        │◄───│  repositories + services │◄───│  (users/items/    │
└──────────────┘    └────────────┬─────────────┘    │   ratings)        │
                                  │                   └──────────────────┘
                     consulta em memória (app.state.model)
                                  ▲
                                  │ scripts/train_model.py
                                  │ ou POST /api/v1/admin/retrain
                    ┌─────────────┴─────────────┐
                    │  ml/training.py            │
                    │  → ContentBasedModel       │
                    │  → CollaborativeModel      │
                    │  → PopularityModel         │
                    │  → HybridModel             │
                    └────────────┬───────────────┘
                                  │ joblib.dump
                                  ▼
                    ┌─────────────────────────┐
                    │   models/hybrid_model    │
                    │        .joblib           │
                    └─────────────────────────┘
```

A API **nunca treina sob a requisição**: ela carrega o artefato `models/hybrid_model.joblib`
no startup (`main.py`, lifespan) e o mantém em memória (`app.state.model`). Treinar é uma
operação offline, disparada manualmente via script ou via `POST /api/v1/admin/retrain` (que
recarrega o artefato em memória após persistir).

## Modelo de recomendação

### 1. Filtragem colaborativa (`ml/collaborative.py`)

- Constrói a matriz esparsa usuário-item a partir dos ratings (`scipy.sparse.csr_matrix`).
- Centraliza os scores subtraindo a média global e os viéses de usuário/item
  (`score - global_mean - user_bias - item_bias`) antes de fatorar — isola o sinal de
  "preferência relativa" do nível médio de cada usuário/item.
- Aplica `TruncatedSVD` (scikit-learn) com `k` componentes (`SVD_N_COMPONENTS`, padrão 50) para
  obter fatores latentes de usuário e item.
- Previsão: `score = global_mean + user_bias + item_bias + user_factors · item_factors`.
- **Caso degenerado**: se há menos de 2 itens distintos no catálogo de ratings, `TruncatedSVD`
  não consegue fatorar (exige ≥2 features) — o modelo cai para "bias-only" (fatores latentes
  zerados), mantendo apenas média global + viéses. Isso evita crash em bases muito pequenas
  (ex.: ambiente recém-inicializado, com 1 usuário e 1 item) sem afetar o caso real (MovieLens
  tem milhares de itens).

### 2. Filtragem baseada em conteúdo (`ml/content_based.py`)

- Vetoriza os gêneros de cada filme com `TfidfVectorizer` (cada gênero é um "token", separados
  por `|` no dado bruto do MovieLens).
- Calcula similaridade de cosseno item-a-item (`cosine_similarity`).
- Para recomendar a um usuário: agrega a linha de similaridade de cada item que ele avaliou,
  ponderada pela nota dada, e normaliza pela soma dos pesos — itens parecidos com filmes que o
  usuário avaliou bem sobem no score; parecidos com filmes mal avaliados, descem.

### 3. Popularidade (`ml/hybrid.py::PopularityModel`)

- Média bayesiana por item: `(count·mean + k·global_mean) / (count + k)`, com `k=5` avaliações
  de "prior" — itens com poucas avaliações regridem para a média global em vez de aparecerem
  artificialmente no topo (ou no fundo) do ranking por causa de uma amostra pequena.
- Usado como **fallback** sempre que CF+CB não produzem candidatos suficientes para preencher
  `top_n` (ex.: usuário sem nenhuma avaliação e nenhum sinal de conteúdo).

### 4. Combinação híbrida (`ml/hybrid.py::HybridModel.recommend`)

```
score_final = α · score_CF_normalizado + (1 - α) · score_CB_normalizado
```

- `α = HYBRID_COLLABORATIVE_WEIGHT` (padrão 0.7) quando o usuário é conhecido pelo modelo de CF
  **e** tem pelo menos `COLD_START_RATING_THRESHOLD` avaliações (padrão 5).
- **Cold-start** (usuário novo ou com poucas avaliações): `α = 0`, ou seja, a recomendação vem
  inteiramente do componente de conteúdo — o modelo de CF não é confiável para esses casos,
  pois seus fatores latentes não foram ajustados (ou foram ajustados com pouquíssimo sinal)
  para aquele usuário.
- Os dois scores são normalizados via min-max antes de combinar, já que CF (escala de rating,
  ~0.5–5.0) e CB (similaridade de cosseno ponderada, escala arbitrária) não são comparáveis em
  valor absoluto.
- Itens já avaliados pelo usuário são sempre excluídos do resultado.
- Se ainda assim não há candidatos suficientes para preencher `top_n` (ex.: usuário 100% novo,
  sem ratings, sem sinal de conteúdo), completa com o ranking de popularidade.

## Decisões de design e trade-offs

| Decisão | Alternativas consideradas | Por que esta opção |
|---|---|---|
| `TruncatedSVD` (scikit-learn) para CF | `implicit` (ALS), `scikit-surprise` (SVD++) | Ambas exigem compilação C/Cython na instalação e têm histórico de problemas de build no Windows; `scikit-learn` é puro Python/wheels pré-compiladas e já é citado no enunciado da atividade. |
| SQLAlchemy síncrono | SQLAlchemy 2.0 async + `asyncpg` | FastAPI já roda `def` síncronos em threadpool; sessões async adicionam complexidade (engine/session async, await em toda chamada ao banco) sem ganho de performance relevante para o volume de dados do MovieLens small. |
| Sem Alembic | Alembic com migrações versionadas | Não há histórico de schema evoluindo em produção a versionar nesta atividade; `Base.metadata.create_all()` no startup é suficiente e reduz a superfície de configuração. Ressalva: para um sistema real em produção, Alembic seria a escolha correta. |
| Treino offline (script/endpoint admin) | Treinar a cada request | Treinar a cada chamada seria caro (segundos) e não-determinístico sob carga concorrente; o padrão da indústria para sistemas de recomendação é justamente desacoplar o ciclo de treino (batch/offline) do ciclo de serving (online, baixa latência). |
| IDs do MovieLens preservados como PK no seed | Gerar novos IDs autoincrementados e mapear | Mantém o catálogo do banco idêntico ao CSV de origem, simplificando depuração e cross-referência; exige apenas realinhar a sequence do Postgres após o insert (`scripts/seed_db.py::_reset_pg_sequence`). |
| Testes de API com SQLite em memória/arquivo | Testcontainers com Postgres real | Mais rápido e sem dependência de Docker rodando para `pytest`; aceitável porque o schema não usa nenhum recurso específico do Postgres (sem JSONB, arrays, etc.). |
| Testes de ML com dataset sintético pequeno | Rodar contra o MovieLens completo | Determinístico, rápido (~ms) e não exige baixar ~1MB de dados só para rodar a suíte; o pipeline real é validado manualmente via `scripts/train_model.py` contra os dados completos. |

## Limitações conhecidas e possíveis extensões

- **Sem invalidação incremental**: novas avaliações só entram no modelo após um retrain
  completo (`POST /api/v1/admin/retrain`). Uma extensão natural seria um "fold-in" incremental
  para usuários novos entre retrains completos.
- **TF-IDF apenas sobre gêneros**: o MovieLens `ml-latest-small` não traz sinopse/tags por
  padrão; um dataset com mais metadados (ex.: `ml-latest` completo, com tags) enriqueceria o
  componente de conteúdo.
- **Sem cache de recomendações**: cada chamada a `/recommendations` recalcula o ranking; para
  um catálogo muito maior, valeria cachear por usuário com invalidação no retrain.
