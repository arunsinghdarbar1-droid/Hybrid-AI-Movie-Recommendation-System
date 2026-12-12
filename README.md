# Hybrid AI Movie Recommendation System

[![Python tests](https://github.com/arunsinghdarbar1-droid/Hybrid-AI-Movie-Recommendation-System/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/arunsinghdarbar1-droid/Hybrid-AI-Movie-Recommendation-System/actions/workflows/ci.yml)

AI-assisted educational portfolio project combining content-based and collaborative recommendation.

## Architecture
Streamlit → FastAPI → sparse hybrid recommender → MovieLens CSVs.

- TF-IDF on movie titles and genres; cosine similarity to seed movies or liked titles.
- Collaborative filtering using truncated SVD of the sparse user-item rating matrix.
- Min-max normalized scores blended with an adjustable weight.
- Bayesian-style popularity fallback for new users without a seed.
- Excludes previously rated movies; supports genre filtering.
- Leave-one-out ranking evaluation with Hit Rate@10 and NDCG@10.

## Setup (Python 3.10+)
```bash
python -m pip install -r requirements.txt
```
Download latest-small from https://grouplens.org/datasets/movielens/latest/ and extract movies.csv and ratings.csv into data/. Follow MovieLens license terms and cite GroupLens. No dataset is bundled.

Run in separate terminals:
```bash
python -m uvicorn api:app --reload
python -m streamlit run dashboard.py
```
Swagger: http://127.0.0.1:8000/docs

## Tests and evaluation
```bash
python -m pytest -q
python evaluate.py
```
Evaluation holds out the latest positive rating per eligible user, trains without those held-out rows, and compares blend weights 0, 0.5 and 1 (the weight is the content-based share) against a `most_rated` baseline that recommends the unseen movies with the most ratings. A blend is only worth using if it beats that baseline. This is a per-user holdout, not a global temporal split; future interactions from other users can remain in training. No benchmark metrics are claimed until the real dataset has been evaluated.

The evaluation unit tests use synthetic ratings and a controlled recommender to verify holdout isolation, Hit Rate and NDCG without downloading MovieLens. They do not measure real recommendation quality.

## Interview guide
See [INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md).

## Limitations
Not production ready. SVD treats missing ratings as zeros; it is not explicit-feedback matrix factorization optimized only on observed entries. Metadata is limited to titles and genres. Scores are relative rankings, not calibrated probabilities. No authentication, persistent user profiles or hosted deployment. MovieLens user IDs are dataset identifiers, not live accounts.
