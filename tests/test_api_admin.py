def test_health_check(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_retrain_without_data_returns_400(client):
    response = client.post("/api/v1/admin/retrain")
    assert response.status_code == 400


def test_retrain_with_data_updates_model(client):
    user = client.post("/api/v1/users", json={"name": "Ana", "email": "ana@example.com"}).json()
    item = client.post("/api/v1/items", json={"title": "Test Movie", "genres": ["Drama"]}).json()
    client.put(f"/api/v1/users/{user['id']}/ratings", json={"item_id": item["id"], "score": 4.0})

    response = client.post("/api/v1/admin/retrain")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "retrained"
    assert body["users"] == "1"
    assert body["items"] == "1"

    recommendations = client.get(f"/api/v1/users/{user['id']}/recommendations")
    assert recommendations.status_code == 200
