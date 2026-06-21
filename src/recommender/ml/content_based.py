"""Filtragem baseada em conteúdo: similaridade de cosseno sobre TF-IDF dos gêneros dos itens."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class ContentBasedModel:
    """Modelo de conteúdo: similaridade item-item a partir dos gêneros (TF-IDF)."""

    item_ids: np.ndarray
    similarity_matrix: np.ndarray
    _index_by_item_id: dict[int, int]

    @classmethod
    def fit(cls, items: pd.DataFrame) -> ContentBasedModel:
        """`items` precisa ter as colunas `item_id` e `genres` (string, gêneros sep. por '|')."""
        genres_corpus = items["genres"].fillna("").str.replace("|", " ", regex=False)
        vectorizer = TfidfVectorizer(token_pattern=r"[^\s]+")
        tfidf_matrix = vectorizer.fit_transform(genres_corpus)
        similarity_matrix = cosine_similarity(tfidf_matrix)

        item_ids = items["item_id"].to_numpy()
        index_by_item_id = {int(item_id): idx for idx, item_id in enumerate(item_ids)}
        return cls(
            item_ids=item_ids,
            similarity_matrix=similarity_matrix,
            _index_by_item_id=index_by_item_id,
        )

    def similar_items(self, item_id: int, top_n: int = 10) -> list[tuple[int, float]]:
        """Retorna os `top_n` itens mais similares ao item informado, ordenados por similaridade."""
        idx = self._index_by_item_id.get(item_id)
        if idx is None:
            return []
        scores = self.similarity_matrix[idx]
        ranked_indices = np.argsort(scores)[::-1]
        results = []
        for ranked_idx in ranked_indices:
            candidate_id = int(self.item_ids[ranked_idx])
            if candidate_id == item_id:
                continue
            results.append((candidate_id, float(scores[ranked_idx])))
            if len(results) >= top_n:
                break
        return results

    def score_items_for_user(self, rated_items: dict[int, float]) -> dict[int, float]:
        """Agrega a similaridade dos itens conhecidos do usuário, ponderada pela nota dada.

        Retorna um score de conteúdo (não normalizado) para todo item do catálogo.
        """
        if not rated_items:
            return {}

        scores = np.zeros(len(self.item_ids))
        weight_sum = 0.0
        for item_id, rating in rated_items.items():
            idx = self._index_by_item_id.get(item_id)
            if idx is None:
                continue
            scores += self.similarity_matrix[idx] * rating
            weight_sum += abs(rating)

        if weight_sum == 0:
            return {}

        scores /= weight_sum
        return {int(item_id): float(scores[i]) for i, item_id in enumerate(self.item_ids)}
