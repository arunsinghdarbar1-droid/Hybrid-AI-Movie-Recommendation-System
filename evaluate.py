"""Leave-one-out ranking evaluation: only users with >=2 positive ratings."""
import numpy as np
from data_utils import load_data
from recommender import Recommender

def evaluate(movies, ratings, k=10):
    eligible = ratings[ratings.rating >= 4].sort_values('timestamp')
    eligible = eligible.groupby('userId').filter(lambda g: len(g)>=2)
    held = eligible.groupby('userId').tail(1)
    if held.empty:
        raise ValueError('No eligible users')
    model = Recommender(movies, ratings.drop(index=held.index))
    results = {}
    for weight in (0.0, 0.5, 1.0):
        ranks = []
        for row in held.itertuples():
            ids = [m['movieId'] for m in model.recommend(user_id=int(row.userId), weight=weight, limit=k)]
            ranks.append(ids.index(row.movieId)+1 if row.movieId in ids else 0)
        results[weight] = {'hit_rate': float(np.mean([r>0 for r in ranks])),
                           'ndcg': float(np.mean([1/np.log2(r+1) if r else 0 for r in ranks])),
                           'users': len(ranks)}
    return results

if __name__ == '__main__':
    print(evaluate(*load_data()))
