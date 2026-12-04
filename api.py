from functools import lru_cache
from fastapi import FastAPI, HTTPException, Query
from data_utils import load_data
from recommender import Recommender

app = FastAPI(title='Hybrid Movie Recommender', version='1.0.0')

@lru_cache
def model():
    return Recommender(*load_data())

@app.get('/health')
def health():
    return {'status': 'ok'}

@app.get('/ready')
def readiness():
    """Check whether the recommendation model can be loaded."""
    try:
        model()
    except FileNotFoundError as exc:
        raise HTTPException(503, 'Place MovieLens CSVs in data/') from exc
    return {'status': 'ready'}

@app.get('/movies')
def movies(q: str = '', limit: int = Query(30, ge=1, le=100)):
    try:
        data = model().movies
    except FileNotFoundError as exc:
        raise HTTPException(503, 'Place MovieLens CSVs in data/') from exc
    return data[data.title.str.contains(q, case=False, regex=False, na=False)].head(limit).to_dict('records')

@app.get('/recommend')
def recommend(user_id: int | None = None, movie_id: int | None = None,
              weight: float = Query(0.5, ge=0, le=1), limit: int = Query(10, ge=1, le=100),
              genre: str | None = None):
    try:
        return model().recommend(user_id, movie_id, weight, limit, genre)
    except FileNotFoundError as exc:
        raise HTTPException(503, 'Place MovieLens CSVs in data/') from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
