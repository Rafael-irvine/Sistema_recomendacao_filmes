"""Filtragem colaborativa via fatoração de matriz (TruncatedSVD) sobre a matriz usuário-item."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


@dataclass
class CollaborativeModel:
    """Modelo latente: prevê rating = global_mean + viés_usuário + viés_item + u·v."""

    user_factors: np.ndarray
    item_factors: np.ndarray
    user_bias: np.ndarray
    item_bias: np.ndarray
    global_mean: float
    user_index: dict[int, int]
    item_index: dict[int, int]
    item_ids: np.ndarray

    @classmethod
    def fit(
        cls, ratings: pd.DataFrame, n_components: int = 50, random_state: int = 42
    ) -> CollaborativeModel:
        """`ratings` precisa ter as colunas `user_id`, `item_id`, `score`."""
        user_ids = np.sort(ratings["user_id"].unique())
        item_ids = np.sort(ratings["item_id"].unique())
        user_index = {int(uid): idx for idx, uid in enumerate(user_ids)}
        item_index = {int(iid): idx for idx, iid in enumerate(item_ids)}

        rows = ratings["user_id"].map(user_index).to_numpy()
        cols = ratings["item_id"].map(item_index).to_numpy()
        global_mean = float(ratings["score"].mean())

        user_bias = (
            ratings.groupby("user_id")["score"].mean().reindex(user_ids).to_numpy() - global_mean
        )
        item_bias = (
            ratings.groupby("item_id")["score"].mean().reindex(item_ids).to_numpy() - global_mean
        )

        centered_scores = (
            ratings["score"].to_numpy() - global_mean - user_bias[rows] - item_bias[cols]
        )

        matrix = csr_matrix((centered_scores, (rows, cols)), shape=(len(user_ids), len(item_ids)))

        n_users, n_items = matrix.shape
        if n_items < 2:
            # TruncatedSVD exige ao menos 2 features (itens); com menos que isso não há o que
            # fatorar — modelo cai para "bias-only" (apenas média global + viés usuário/item).
            user_factors = np.zeros((n_users, 1))
            item_factors = np.zeros((n_items, 1))
        else:
            n_components = max(1, min(n_components, n_items - 1))
            svd = TruncatedSVD(n_components=n_components, random_state=random_state)
            user_factors = svd.fit_transform(matrix)
            item_factors = svd.components_.T

        return cls(
            user_factors=user_factors,
            item_factors=item_factors,
            user_bias=user_bias,
            item_bias=item_bias,
            global_mean=global_mean,
            user_index=user_index,
            item_index=item_index,
            item_ids=item_ids,
        )

    def predict(self, user_id: int, item_id: int) -> float | None:
        u_idx = self.user_index.get(user_id)
        i_idx = self.item_index.get(item_id)
        if u_idx is None or i_idx is None:
            return None
        score = (
            self.global_mean
            + self.user_bias[u_idx]
            + self.item_bias[i_idx]
            + float(np.dot(self.user_factors[u_idx], self.item_factors[i_idx]))
        )
        return float(score)

    def score_items_for_user(self, user_id: int) -> dict[int, float]:
        """Score previsto para todos os itens conhecidos pelo modelo, para um usuário conhecido."""
        u_idx = self.user_index.get(user_id)
        if u_idx is None:
            return {}
        scores = (
            self.global_mean
            + self.user_bias[u_idx]
            + self.item_bias
            + self.item_factors @ self.user_factors[u_idx]
        )
        return {int(item_id): float(scores[i]) for i, item_id in enumerate(self.item_ids)}

    def is_known_user(self, user_id: int) -> bool:
        return user_id in self.user_index
