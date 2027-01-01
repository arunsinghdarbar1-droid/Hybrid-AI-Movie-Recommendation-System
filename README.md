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
Download the **MovieLens latest-small** dataset from [GroupLens](https://grouplens.org/datasets/movielens/latest/). Extract the archive and place these two files at the paths below (create the `data/` folder if needed):

```text
data/
├── movies.csv
└── ratings.csv
```

The loader expects the filenames and columns from the MovieLens CSV files. No dataset is bundled in this repository. Follow the dataset's license/usage terms and cite GroupLens when using it.

Run the API and dashboard in separate terminals from the repository root:
```bash
python -m uvicorn api:app --reload
python -m streamlit run dashboard.py
```
Open the dashboard at the local Streamlit URL printed in its terminal. The FastAPI interactive docs are at http://127.0.0.1:8000/docs.

## Tests and evaluation

Run the evaluation-specific unit tests without downloading MovieLens:
```bash
python -m pytest -q tests/test_evaluate.py
```

Run the complete automated test suite:
```bash
python -m pytest -q
```

The evaluation tests use a small synthetic dataset and a controlled recommender. They verify metric calculations, positive-user eligibility, invalid `k` handling, and exclusion of held-out rows from training data. These are correctness checks for the evaluation code—not evidence of real-world recommendation quality.

After placing the two MovieLens CSV files in `data/`, run the real-data ranking evaluation:
```bash
python evaluate.py
```

The script prints a Python dictionary with one result for each candidate: `most_rated`, `0.0`, `0.5`, and `1.0`. The numeric value is the content-based share of the hybrid score: 0.0 is collaborative-only, 1.0 is content-only, and 0.5 gives both equal weight. Each result reports:
- `hit_rate`: fraction of eligible users whose held-out movie appears in the top 10.
- `ndcg`: mean discounted gain for that one held-out movie; a hit at rank 1 scores 1, lower ranks score less, and a miss scores 0.
- `users`: number of eligible users included in the evaluation.

For each user with at least two ratings of 4 stars or higher, evaluation holds out that user's latest such rating and builds the recommender without the held-out rows. It compares the three hybrid weights with a `most_rated` baseline that recommends unseen movies with the most ratings. Treat the baseline as a meaningful reference: a more complex blend is not automatically better.

**Evaluation caveat:** this is a per-user leave-one-out split, not a single global time-based split. Ratings from other users can be later than a user's held-out interaction, so this protocol does not establish strict real-world future prediction. The test suite uses synthetic ratings and a controlled recommender to check metric calculations and holdout isolation; those tests do not measure recommendation quality on MovieLens. No benchmark metrics are claimed here—run the evaluation on the real dataset before reporting performance.

## Interview guide
See [INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md).

## Limitations
Not production ready. SVD treats missing ratings as zeros; it is not explicit-feedback matrix factorization optimized only on observed entries. Metadata is limited to titles and genres. Scores are relative rankings, not calibrated probabilities. No authentication, persistent user profiles or hosted deployment. MovieLens user IDs are dataset identifiers, not live accounts.
