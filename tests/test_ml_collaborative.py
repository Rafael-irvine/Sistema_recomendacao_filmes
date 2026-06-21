import pandas as pd

from recommender.ml.collaborative import CollaborativeModel


def _ratings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2, 3, 3],
            "item_id": [1, 2, 1, 3, 2, 3],
            "score": [5.0, 1.0, 4.5, 2.0, 5.0, 1.5],
        }
    )


def test_fit_recognizes_known_users_and_items():
    model = CollaborativeModel.fit(_ratings(), n_components=2)
    assert model.is_known_user(1)
    assert not model.is_known_user(999)
    assert model.predict(1, 1) is not None


def test_predict_unknown_user_or_item_returns_none():
    model = CollaborativeModel.fit(_ratings(), n_components=2)
    assert model.predict(999, 1) is None
    assert model.predict(1, 999) is None


def test_score_items_for_user_covers_all_known_items():
    model = CollaborativeModel.fit(_ratings(), n_components=2)
    scores = model.score_items_for_user(1)
    assert set(scores.keys()) == {1, 2, 3}


def test_score_items_for_unknown_user_is_empty():
    model = CollaborativeModel.fit(_ratings(), n_components=2)
    assert model.score_items_for_user(999) == {}
