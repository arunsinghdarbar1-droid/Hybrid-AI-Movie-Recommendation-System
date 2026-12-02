"""Exercise HTTP contracts without downloading MovieLens."""
import pytest
from fastapi.testclient import TestClient
import api

client = TestClient(api.app)


@pytest.fixture
def fake_model(monkeypatch):
    class FakeModel:
        def recommend(self, user_id, movie_id, weight, limit, genre):
            assert (user_id, movie_id, weight, limit, genre) == (7, 3, 0.25, 2, "Drama")
            return [{"movieId": 9, "title": "Example", "genres": "Drama", "score": 0.8}]
    monkeypatch.setattr(api, "model", lambda: FakeModel())


def test_recommendation_contract(fake_model):
    response = client.get("/recommend", params={
        "user_id": 7, "movie_id": 3, "weight": 0.25, "limit": 2, "genre": "Drama"
    })
    assert response.status_code == 200
    assert response.json() == [{"movieId": 9, "title": "Example", "genres": "Drama", "score": 0.8}]


@pytest.mark.parametrize("params", [{"weight": -0.1}, {"weight": 1.1}, {"limit": 0}, {"limit": 101}])
def test_invalid_query_rejected_before_model(monkeypatch, params):
    def unexpected():
        pytest.fail("Invalid request must not load the model")
    monkeypatch.setattr(api, "model", unexpected)
    assert client.get("/recommend", params=params).status_code == 422


@pytest.mark.parametrize("path", ["/movies", "/recommend"])
def test_missing_dataset(monkeypatch, path):
    def missing():
        raise FileNotFoundError("synthetic missing data")
    monkeypatch.setattr(api, "model", missing)
    response = client.get(path)
    assert response.status_code == 503
    assert response.json()["detail"] == "Place MovieLens CSVs in data/"


def test_unknown_movie(monkeypatch):
    class FakeModel:
        def recommend(self, *args):
            raise ValueError("Unknown movie ID")
    monkeypatch.setattr(api, "model", lambda: FakeModel())
    response = client.get("/recommend", params={"movie_id": 999})
    assert response.status_code == 400
    assert response.json()["detail"] == "Unknown movie ID"


@pytest.mark.parametrize("query,limit,expected", [
    ("ALPHA", 30, [1, 2]),
    ("alpha", 1, [1]),
    (".", 30, [3]),
    ("missing", 30, []),
])
def test_movie_search_contract(monkeypatch, query, limit, expected):
    import pandas as pd

    class FakeModel:
        movies = pd.DataFrame([
            {"movieId": 1, "title": "Alpha", "genres": "Drama"},
            {"movieId": 2, "title": "alpha sequel", "genres": "Comedy"},
            {"movieId": 3, "title": "Mr. Example", "genres": "Drama"},
        ])

    monkeypatch.setattr(api, "model", lambda: FakeModel())
    response = client.get("/movies", params={"q": query, "limit": limit})
    assert response.status_code == 200
    assert [row["movieId"] for row in response.json()] == expected


@pytest.mark.parametrize("limit", [0, 101])
def test_movie_search_invalid_limit(monkeypatch, limit):
    def unexpected():
        pytest.fail("Invalid search must not load the model")

    monkeypatch.setattr(api, "model", unexpected)
    assert client.get("/movies", params={"limit": limit}).status_code == 422
