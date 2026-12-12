import pandas as pd
import pytest
from recommender import Recommender

@pytest.fixture
def model():
    movies = pd.DataFrame({'movieId':[1,2,3,4], 'title':['Space One','Space Two','Love Story','Other Film'], 'genres':['Sci-Fi','Sci-Fi','Romance','Comedy']})
    ratings = pd.DataFrame({'userId':[1,1,2,2,3,3], 'movieId':[1,3,1,2,3,4], 'rating':[5,2,5,5,4,4]})
    return Recommender(movies, ratings)

def test_content(model):
    assert model.recommend(movie_id=1, limit=1)[0]['movieId']==2

def test_excludes_seen(model):
    assert not {1,3}.intersection(x['movieId'] for x in model.recommend(user_id=1))

def test_genre(model):
    assert all(x['genres']=='Comedy' for x in model.recommend(genre='Comedy'))

@pytest.mark.parametrize('genre', ['comedy', 'COMEDY', ' Comedy '])
def test_genre_ignores_case_and_spaces(model, genre):
    assert [x['movieId'] for x in model.recommend(genre=genre)] == [4]

def test_most_rated_orders_by_count_and_skips_seen(model):
    # Rating counts: movie 1 = 2, movie 3 = 2, movies 2 and 4 = 1.
    assert model.most_rated(limit=4) == [1, 3, 2, 4]
    assert model.most_rated(user_id=1, limit=4) == [2, 4]
    assert model.most_rated(user_id=999, limit=1) == [1]

def test_invalid(model):
    with pytest.raises(ValueError):
        model.recommend(movie_id=999)

def test_hybrid(model):
    result=model.recommend(user_id=1, movie_id=1, weight=.5)
    assert result and all(0<=x['score']<=1 for x in result)

@pytest.mark.parametrize('weight', [0.0, 0.5, 1.0])
def test_profile_matches_pairwise_reference(model, weight):
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    u = model.users[2]
    liked = model.matrix[u].indices
    reference = cosine_similarity(model.content[liked], model.content).mean(axis=0)
    collaborative = model.factors[u] @ model.svd.components_
    expected = weight * model.scale(reference) + (1-weight) * model.scale(collaborative)
    result = model.recommend(user_id=2, weight=weight)
    assert {m['movieId'] for m in result} == {3, 4}
    for movie in result:
        assert movie['score'] == pytest.approx(expected[model.ids[movie['movieId']]], abs=1e-5)
