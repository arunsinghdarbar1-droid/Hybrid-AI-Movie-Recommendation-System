"""Dataset-independent checks for service monitoring endpoints."""
from fastapi.testclient import TestClient
import api

client = TestClient(api.app)


def test_ready_when_model_available(monkeypatch):
    monkeypatch.setattr(api, "model", lambda: object())
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_not_ready_when_dataset_missing(monkeypatch):
    def missing():
        raise FileNotFoundError("synthetic missing data")

    monkeypatch.setattr(api, "model", missing)
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json() == {"detail": "Place MovieLens CSVs in data/"}


def test_health_does_not_load_model(monkeypatch):
    def unexpected():
        raise AssertionError("Liveness must not load the model")

    monkeypatch.setattr(api, "model", unexpected)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
