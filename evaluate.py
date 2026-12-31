"""Leave-one-out ranking evaluation: only users with >=2 positive ratings."""
import numpy as np
from data_utils import load_data
from recommender import Recommender


def evaluate(movies, ratings, k=10):
    """Compare hybrid ranking weights with a popularity baseline at top-k."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")

    eligible = ratings[ratings.rating >= 4].sort_values("timestamp")
    eligible = eligible.groupby("userId").filter(lambda group: len(group) >= 2)
    held = eligible.groupby("userId").tail(1)
    if held.empty:
        raise ValueError("No eligible users")

    model = Recommender(movies, ratings.drop(index=held.index))
    results = {}
    for name in ("most_rated", 0.0, 0.5, 1.0):
        ranks = []
        for row in held.itertuples():
            if name == "most_rated":
                ids = model.most_rated(user_id=int(row.userId), limit=k)
            else:
                ids = [
                    movie["movieId"]
                    for movie in model.recommend(
                        user_id=int(row.userId), weight=name, limit=k
                    )
                ]
            ranks.append(ids.index(row.movieId) + 1 if row.movieId in ids else 0)

        results[name] = {
            "hit_rate": float(np.mean([rank > 0 for rank in ranks])),
            "ndcg": float(
                np.mean([1 / np.log2(rank + 1) if rank else 0 for rank in ranks])
            ),
            "users": len(ranks),
        }
    return results


if __name__ == "__main__":
    print(evaluate(*load_data()))
