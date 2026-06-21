def _create_user(client):
    return client.post("/api/v1/users", json={"name": "Ana", "email": "ana@example.com"}).json()


def _create_item(client):
    return client.post("/api/v1/items", json={"title": "Test Movie", "genres": ["Drama"]}).json()


def test_upsert_rating_creates_then_updates(client):
    user = _create_user(client)
    item = _create_item(client)

    response = client.put(
        f"/api/v1/users/{user['id']}/ratings", json={"item_id": item["id"], "score": 4.0}
    )
    assert response.status_code == 200
    assert response.json()["score"] == 4.0

    response = client.put(
        f"/api/v1/users/{user['id']}/ratings", json={"item_id": item["id"], "score": 5.0}
    )
    assert response.status_code == 200
    assert response.json()["score"] == 5.0

    ratings = client.get(f"/api/v1/users/{user['id']}/ratings").json()
    assert len(ratings) == 1  # atualizou em vez de duplicar


def test_rating_score_out_of_range_is_rejected(client):
    user = _create_user(client)
    item = _create_item(client)

    response = client.put(
        f"/api/v1/users/{user['id']}/ratings", json={"item_id": item["id"], "score": 6.0}
    )
    assert response.status_code == 422


def test_rating_unknown_user_returns_404(client):
    item = _create_item(client)
    response = client.put("/api/v1/users/9999/ratings", json={"item_id": item["id"], "score": 4.0})
    assert response.status_code == 404


def test_rating_unknown_item_returns_404(client):
    user = _create_user(client)
    response = client.put(
        f"/api/v1/users/{user['id']}/ratings", json={"item_id": 9999, "score": 4.0}
    )
    assert response.status_code == 404
