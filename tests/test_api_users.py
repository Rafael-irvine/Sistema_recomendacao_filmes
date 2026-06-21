def test_create_and_get_user(client):
    response = client.post("/api/v1/users", json={"name": "Ana", "email": "ana@example.com"})
    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "Ana"

    response = client.get(f"/api/v1/users/{body['id']}")
    assert response.status_code == 200
    assert response.json()["email"] == "ana@example.com"


def test_create_user_with_duplicate_email_conflicts(client):
    client.post("/api/v1/users", json={"name": "Ana", "email": "ana@example.com"})
    response = client.post("/api/v1/users", json={"name": "Outra Ana", "email": "ana@example.com"})
    assert response.status_code == 409


def test_get_unknown_user_returns_404(client):
    response = client.get("/api/v1/users/9999")
    assert response.status_code == 404


def test_list_users(client):
    client.post("/api/v1/users", json={"name": "Ana", "email": "ana@example.com"})
    client.post("/api/v1/users", json={"name": "Bruno", "email": "bruno@example.com"})

    response = client.get("/api/v1/users")
    assert response.status_code == 200
    assert len(response.json()) == 2
