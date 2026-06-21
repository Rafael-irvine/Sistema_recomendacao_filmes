import pandas as pd

from recommender.ml.content_based import ContentBasedModel


def _items() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": [1, 2, 3],
            "genres": ["Action|Sci-Fi", "Action|Adventure", "Comedy|Romance"],
        }
    )


def test_similar_items_ranks_shared_genre_higher():
    model = ContentBasedModel.fit(_items())
    similar_ids = [item_id for item_id, _score in model.similar_items(1, top_n=2)]
    assert similar_ids[0] == 2  # compartilha "Action" com o item 1
    assert 3 in similar_ids


def test_score_items_for_user_weights_by_shared_genres():
    model = ContentBasedModel.fit(_items())
    scores = model.score_items_for_user({1: 5.0})
    assert scores[2] > scores[3]  # item 2 compartilha gênero com o item 1; item 3 não


def test_score_items_for_user_without_history_is_empty():
    model = ContentBasedModel.fit(_items())
    assert model.score_items_for_user({}) == {}


def test_similar_items_for_unknown_item_is_empty():
    model = ContentBasedModel.fit(_items())
    assert model.similar_items(9999) == []
