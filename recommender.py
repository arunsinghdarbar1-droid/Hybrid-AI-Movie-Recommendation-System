"""Sparse hybrid recommender for MovieLens-format CSV files."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class Recommender:
    def __init__(self, movies, ratings):
        self.movies = movies.reset_index(drop=True).copy()
        self.ids = {int(m): i for i, m in enumerate(self.movies.movieId)}
        ratings = ratings[ratings.movieId.isin(self.ids)].copy()
        self.users = {int(u): i for i, u in enumerate(sorted(ratings.userId.unique()))}
        rows = ratings.userId.map(self.users).to_numpy(dtype=int)
        cols = ratings.movieId.map(self.ids).to_numpy(dtype=int)
        self.matrix = csr_matrix((ratings.rating.to_numpy(float), (rows, cols)),
                                 shape=(len(self.users), len(self.ids)))
        text = self.movies.title.fillna('') + ' ' + self.movies.genres.fillna('').str.replace('|', ' ', regex=False)
        self.content = TfidfVectorizer().fit_transform(text)
        counts = np.asarray((self.matrix != 0).sum(axis=0)).ravel()
        sums = np.asarray(self.matrix.sum(axis=0)).ravel()
        self.popularity = (sums + 10 * 3.5) / (counts + 10)
        self.popularity[counts == 0] = 0
        self.svd = None
        k = min(40, len(self.users)-1, len(self.ids)-1)
        if k >= 1:
            self.svd = TruncatedSVD(n_components=k, random_state=42)
            self.factors = self.svd.fit_transform(self.matrix)
    @staticmethod
    def scale(scores):
        scores = np.asarray(scores).ravel()
        span = scores.max() - scores.min()
        return (scores - scores.min()) / span if span > 0 else np.zeros_like(scores)
    def most_rated(self, user_id=None, limit=10):
        """Baseline: unseen movie IDs ordered by number of ratings."""
        counts = np.asarray((self.matrix != 0).sum(axis=0)).ravel()
        u = self.users.get(user_id)
        seen = set(self.matrix[u].indices) if u is not None else set()
        order = np.argsort(-counts, kind='stable')
        return [int(self.movies.movieId.iloc[i]) for i in order if i not in seen][:limit]
    def recommend(self, user_id=None, movie_id=None, weight=0.5, limit=10, genre=None):
        if not 0 <= weight <= 1 or not 1 <= limit <= 100:
            raise ValueError('Invalid weight or limit')
        if movie_id is not None and movie_id not in self.ids:
            raise ValueError('Unknown movie ID')
        u = self.users.get(user_id)
        seen = self.matrix[u].indices if u is not None else np.array([], dtype=int)
        content = None
        if movie_id is not None:
            content = cosine_similarity(self.content[self.ids[movie_id]], self.content).ravel()
        elif u is not None:
            liked = seen[self.matrix[u, seen].toarray().ravel() >= 4]
            if len(liked):
                # TF-IDF rows are L2-normalized by default. Averaging their
                # dot products is equivalent to scoring their mean vector.
                # Do not normalize the mean again: that changes raw scores.
                profile = csr_matrix(self.content[liked].mean(axis=0))
                content = (self.content @ profile.T).toarray().ravel()
        collaborative = self.factors[u] @ self.svd.components_ if u is not None and self.svd is not None else None
        if content is not None and collaborative is not None:
            scores = weight*self.scale(content) + (1-weight)*self.scale(collaborative)
        elif content is not None:
            scores = self.scale(content)
        elif collaborative is not None:
            scores = self.scale(collaborative)
        else:
            scores = self.scale(self.popularity)
        eligible = np.ones(len(self.ids), dtype=bool)
        eligible[seen] = False
        if movie_id is not None:
            eligible[self.ids[movie_id]] = False
        if genre:
            wanted = genre.strip().lower()
            eligible &= self.movies.genres.fillna('').str.lower().str.split('|').map(lambda g: wanted in g).to_numpy()
        order = np.argsort(-scores, kind='stable')
        return [{'movieId': int(self.movies.iloc[i].movieId), 'title': str(self.movies.iloc[i].title),
                 'genres': str(self.movies.iloc[i].genres), 'score': round(float(scores[i]), 5)}
                for i in order[eligible[order]][:limit]]
