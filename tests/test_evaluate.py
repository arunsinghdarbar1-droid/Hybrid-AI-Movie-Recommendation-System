"""Dataset-independent checks for ranking metrics and holdout isolation."""
import pandas as pd
import pytest
import evaluate as evaluation


def test_holdout_and_ranking_metrics(monkeypatch):
    movies = pd.DataFrame({"movieId": [1, 2, 3, 4, 5]})
    ratings = pd.DataFrame({
        "userId": [1, 1, 2, 2, 3, 3],
        "movieId": [1, 2, 3, 4, 1, 5],
        "rating": [5, 4, 4, 5, 5, 2],
        "timestamp": [10, 20, 10, 30, 10, 40],
    })
    calls = []

    class FakeRecommender:
        def __init__(self, catalog, training):
            assert catalog.equals(movies)
            assert set(training.index) == {0, 2, 4, 5}

        def recommend(self, user_id, weight, limit):
            calls.append((user_id, weight, limit))
            ranked = {1: [5, 2], 2: [1, 5]}[user_id]
            return [{"movieId": mid} for mid in ranked[:limit]]

        def most_rated(self, user_id, limit):
            return [5, 4][:limit]

    monkeypatch.setattr(evaluation, "Recommender", FakeRecommender)
    result = evaluation.evaluate(movies, ratings, k=2)
    assert set(result) == {"most_rated", 0.0, 0.5, 1.0}
    assert result["most_rated"]["hit_rate"] == pytest.approx(0.5)
    assert result["most_rated"]["ndcg"] == pytest.approx(0.3154648768)
    for metrics in result.values():
        assert metrics["users"] == 2
        assert metrics["hit_rate"] == pytest.approx(0.5)
        assert metrics["ndcg"] == pytest.approx(0.3154648768)
    assert set(calls) == {(user, weight, 2) for user in (1, 2) for weight in (0.0, 0.5, 1.0)}
    assert len(calls) == 6


def test_no_eligible_users():
    ratings = pd.DataFrame({"userId": [1], "movieId": [1], "rating": [5], "timestamp": [10]})
    with pytest.raises(ValueError, match="No eligible users"):
        evaluation.evaluate(pd.DataFrame({"movieId": [1]}), ratings)


@pytest.mark.parametrize("invalid_k", [0, -1, 1.5, True, "10", None])
def test_rejects_invalid_k(invalid_k):
    with pytest.raises(ValueError, match="k must be a positive integer"):
        evaluation.evaluate(pd.DataFrame(), pd.DataFrame(), k=invalid_k)


def test_accepts_positive_integer_k(monkeypatch):
    movies = pd.DataFrame({"movieId": [1, 2]})
    ratings = pd.DataFrame({
        "userId": [1, 1], "movieId": [1, 2],
        "rating": [5, 5], "timestamp": [1, 2],
    })

    class EmptyRecommender:
        def __init__(self, catalog, training):
            pass
        def most_rated(self, user_id, limit):
            return []
        def recommend(self, user_id, weight, limit):
            return []

    monkeypatch.setattr(evaluation, "Recommender", EmptyRecommender)
    assert evaluation.evaluate(movies, ratings, k=1)["most_rated"]["users"] == 1
