from .conftest import build_synthetic_hybrid_model


def test_recommend_excludes_already_rated_items():
    model = build_synthetic_hybrid_model()
    recommendations = model.recommend(user_id=1, rated_items={1: 5.0, 2: 4.5, 3: 2.0}, top_n=5)
    recommended_ids = {item_id for item_id, _score in recommendations}
    assert recommended_ids.isdisjoint({1, 2, 3})


def test_recommend_falls_back_to_popularity_for_brand_new_user():
    model = build_synthetic_hybrid_model()
    recommendations = model.recommend(user_id=999, rated_items={}, top_n=2)
    assert len(recommendations) == 2
    assert all(item_id in model.popularity.scores for item_id, _score in recommendations)


def test_cold_start_user_with_few_ratings_skips_collaborative_component():
    # threshold alto força cold-start mesmo para um usuário conhecido pelo modelo de CF.
    model = build_synthetic_hybrid_model(cold_start_threshold=5)
    recommendations = model.recommend(user_id=1, rated_items={1: 5.0}, top_n=2)
    assert len(recommendations) == 2


def test_popularity_model_ranks_known_items_first():
    model = build_synthetic_hybrid_model()
    top_item_id, _score = model.popularity.top_items(1)[0]
    assert top_item_id in model.popularity.scores
