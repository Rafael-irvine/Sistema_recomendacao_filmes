def _seed_items_matching_model(client):
    """Cria 4 itens via API; como o schema acabou de ser recriado, eles recebem os ids 1-4,
    os mesmos usados pelo `trained_model` sintético (ver conftest.build_synthetic_hybrid_model)."""
    titles_and_genres = [
        ("Movie A", ["Action", "Sci-Fi"]),
        ("Movie B", ["Action", "Adventure"]),
        ("Movie C", ["Comedy", "Romance"]),
        ("Movie D", ["Drama"]),
    ]
    for title, genres in titles_and_genres:
        client.post("/api/v1/items", json={"title": title, "genres": genres})


def test_recommendations_for_user_with_trained_model(client, trained_model):
    client.app.state.model = trained_model
    _seed_items_matching_model(client)

    user = client.post("/api/v1/users", json={"name": "Ana", "email": "ana@example.com"}).json()

    response = client.get(f"/api/v1/users/{user['id']}/recommendations?top_n=3")
    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] == user["id"]
    assert 0 < len(body["items"]) <= 3
    assert all({"item_id", "title", "score"} <= item.keys() for item in body["items"])


def test_recommendations_without_trained_model_returns_503(client):
    client.app.state.model = None
    user = client.post("/api/v1/users", json={"name": "Ana", "email": "ana@example.com"}).json()

    response = client.get(f"/api/v1/users/{user['id']}/recommendations")
    assert response.status_code == 503


def test_recommendations_for_unknown_user_returns_404(client, trained_model):
    client.app.state.model = trained_model
    response = client.get("/api/v1/users/9999/recommendations")
    assert response.status_code == 404
