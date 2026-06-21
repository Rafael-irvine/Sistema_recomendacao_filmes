def test_create_and_get_item(client):
    response = client.post(
        "/api/v1/items", json={"title": "Test Movie", "genres": ["Action", "Sci-Fi"]}
    )
    assert response.status_code == 201
    body = response.json()
    assert body["genres"] == ["Action", "Sci-Fi"]

    response = client.get(f"/api/v1/items/{body['id']}")
    assert response.status_code == 200
    assert response.json()["title"] == "Test Movie"


def test_create_item_without_genres_defaults_to_empty_list(client):
    response = client.post("/api/v1/items", json={"title": "Mystery Movie"})
    assert response.status_code == 201
    assert response.json()["genres"] == []


def test_list_items(client):
    client.post("/api/v1/items", json={"title": "A", "genres": ["Drama"]})
    client.post("/api/v1/items", json={"title": "B", "genres": ["Comedy"]})

    response = client.get("/api/v1/items")
    assert response.status_code == 200
    assert len(response.json()) == 2


def test_get_unknown_item_returns_404(client):
    response = client.get("/api/v1/items/9999")
    assert response.status_code == 404
