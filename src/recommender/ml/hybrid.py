"""Recomendador híbrido: combina filtragem colaborativa e baseada em conteúdo, com
fallback de popularidade para usuários em cold-start."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from recommender.ml.collaborative import CollaborativeModel
from recommender.ml.content_based import ContentBasedModel


def _min_max_normalize(scores: dict[int, float]) -> dict[int, float]:
    if not scores:
        return {}
    values = np.array(list(scores.values()))
    lo, hi = values.min(), values.max()
    if hi - lo < 1e-12:
        return dict.fromkeys(scores, 0.5)
    return {k: float((v - lo) / (hi - lo)) for k, v in scores.items()}


@dataclass
class PopularityModel:
    """Ranking de popularidade: média bayesiana (shrinkage p/ a média global) por nº de avaliações.

    Usado como fallback quando não há sinal suficiente de CF/CB (usuário ou item novo).
    """

    scores: dict[int, float]
    ranking: list[int]

    @classmethod
    def fit(cls, ratings: pd.DataFrame, min_ratings_prior: int = 5) -> PopularityModel:
        global_mean = ratings["score"].mean()
        stats = ratings.groupby("item_id")["score"].agg(["mean", "count"])
        stats["bayesian_score"] = (
            stats["count"] * stats["mean"] + min_ratings_prior * global_mean
        ) / (stats["count"] + min_ratings_prior)
        ranking = stats.sort_values("bayesian_score", ascending=False).index.tolist()
        return cls(
            scores={int(k): float(v) for k, v in stats["bayesian_score"].items()},
            ranking=[int(i) for i in ranking],
        )

    def top_items(self, top_n: int, exclude: set[int] | None = None) -> list[tuple[int, float]]:
        exclude = exclude or set()
        results = []
        for item_id in self.ranking:
            if item_id in exclude:
                continue
            results.append((item_id, self.scores[item_id]))
            if len(results) >= top_n:
                break
        return results


@dataclass
class HybridModel:
    collaborative: CollaborativeModel
    content_based: ContentBasedModel
    popularity: PopularityModel
    collaborative_weight: float = 0.7
    cold_start_threshold: int = 5

    def recommend(
        self,
        user_id: int,
        rated_items: dict[int, float],
        top_n: int = 10,
    ) -> list[tuple[int, float]]:
        """Gera recomendações para um usuário, combinando CF + CB com fallback de popularidade.

        `rated_items` é o histórico de ratings do usuário (item_id -> nota): usado para montar o
        componente de conteúdo e para excluir itens já avaliados do resultado final.
        """
        already_rated = set(rated_items.keys())
        n_ratings = len(rated_items)

        is_known_to_cf = (
            self.collaborative.is_known_user(user_id) and n_ratings >= self.cold_start_threshold
        )
        cb_scores = _min_max_normalize(self.content_based.score_items_for_user(rated_items))

        if is_known_to_cf:
            cf_scores = _min_max_normalize(self.collaborative.score_items_for_user(user_id))
            alpha = self.collaborative_weight
        else:
            # Cold-start: sem histórico suficiente para confiar nos fatores colaborativos,
            # o peso vai inteiro para conteúdo (e popularidade, se necessário).
            cf_scores = {}
            alpha = 0.0

        all_item_ids = set(cf_scores) | set(cb_scores)
        combined = {
            item_id: alpha * cf_scores.get(item_id, 0.0) + (1 - alpha) * cb_scores.get(item_id, 0.0)
            for item_id in all_item_ids
        }

        ranked = sorted(
            (item for item in combined.items() if item[0] not in already_rated),
            key=lambda kv: kv[1],
            reverse=True,
        )

        if len(ranked) < top_n:
            seen = already_rated | {item_id for item_id, _ in ranked}
            ranked.extend(self.popularity.top_items(top_n - len(ranked), exclude=seen))

        return ranked[:top_n]
