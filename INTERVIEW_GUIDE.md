# Interview guide: Hybrid Movie Recommendation System

## In simple English
The app suggests movies. It looks at two things: what a movie is like (title and genres) and how MovieLens users rated movies. It mixes both scores and hides movies the user has already rated.

## Problem
A large catalogue is hard to browse. Rating-based methods struggle when there is little rating history; description-based methods only find similar things. Combining them lets each cover part of the other's weakness.

## Architecture
```mermaid
flowchart LR
    D[Streamlit dashboard] -->|HTTP| A[FastAPI]
    A --> R[Recommender, cached in memory]
    C[movies.csv and ratings.csv] --> R
    R --> T[TF-IDF content scores]
    R --> S[Truncated SVD scores]
    T --> B[Scale, blend, filter, sort]
    S --> B
```
- `data_utils.py` reads the CSV files.
- `recommender.py` builds the model and ranks movies.
- `api.py` validates requests. The model loads on the first request that needs it.
- `dashboard.py` calls the API.
- `evaluate.py` measures ranking quality.

## Algorithms
- **TF-IDF**: turns each movie's title and genres into a weighted word vector. Rare words weigh more.
- **Cosine similarity**: compares the direction of two vectors. With a seed movie, every movie is compared with it. With only a user, movies are compared with the average of the movies they rated 4 or higher.
- **Truncated SVD**: compresses the user-movie rating matrix into at most 40 hidden factors and rebuilds a score for every movie. Unrated cells count as zero.
- **Blending**: both score lists are min-max scaled to 0-1, then `weight * content + (1 - weight) * collaborative`.
- **Cold start**: with no usable history and no seed, movies are ranked by a damped average rating `(sum + 10 * 3.5) / (count + 10)`, so one 5-star rating cannot win.
- **Baseline**: `most_rated` recommends the unseen movies with the most ratings.

## Why these tools
- Sparse matrices: most users rate very few movies, so storing only real ratings saves memory.
- scikit-learn: tested TF-IDF and SVD implementations.
- FastAPI: typed query parameters are validated automatically.
- Streamlit: a dashboard without writing frontend code.

## A technical challenge
Scoring a user profile by computing similarity for every liked movie builds a matrix of (liked movies x all movies). Because TF-IDF rows already have length 1, the average of those similarities equals one dot product with the average liked vector. A test compares the two methods.

## Limitations
- Zero means "not rated" but SVD treats it as a low value.
- Content features are only titles and genres.
- The holdout is per user, not a single cut in time, so other users' later ratings stay in training.
- The model is rebuilt in memory at startup; there is no saved model file or retraining job.
- No authentication or deployment.

## Questions and answers
**Why hybrid?** Each method has a different blind spot. Whether the blend actually helps must be checked with `evaluate.py`.

**What does the weight mean?** The share given to the content score. 1 is content only, 0 is SVD only.

**What is Hit Rate@10?** The fraction of users whose hidden liked movie appears in the top 10.

**What is NDCG@10 here?** With one hidden movie per user it is `1 / log2(rank + 1)`, or 0 if missed, averaged over users. Higher ranks score more.

**Why not accuracy or RMSE?** The product is a ranked list, and SVD on a zero-filled matrix does not predict star ratings.

**Why compare with most-rated?** It is simple and often strong. A model that cannot beat it is not earning its complexity.

**How is leakage avoided?** The held-out rows are removed before the model is built.

**What about a brand-new movie?** It can appear in seed-movie results through its title and genres, but it has no rating signal.

**How would you scale it?** Train offline, save the factors, precompute or index nearest neighbours, and serve from that.

**What would you improve next?** Matrix factorization fitted only on observed ratings (for example ALS), a time-based split, and richer metadata.

## Explain it
**30 seconds:** "I built a movie recommender that blends content similarity from titles and genres with collaborative filtering from ratings. It has a FastAPI backend, a Streamlit dashboard, automated tests and ranking evaluation against a most-rated baseline."

**2 minutes:** Add the problem, how TF-IDF and SVD each score movies, scaling and blending, cold start, and the leave-one-out evaluation.

**5 minutes:** Walk through the diagram, the profile optimisation, one limitation (zero-filled SVD) and how you would fix it.

Before quoting any performance, run `python evaluate.py` on MovieLens and use your own numbers. If you used AI help to build this, say so, and explain the parts you have studied and changed yourself.
