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

def test_invalid(model):
    with pytest.raises(ValueError):
        model.recommend(movie_id=999)

def test_hybrid(model):
    result=model.recommend(user_id=1, movie_id=1, weight=.5)
    assert result and all(0<=x['score']<=1 for x in result)
