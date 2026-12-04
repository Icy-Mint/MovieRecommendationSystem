# Movie Recommendation System

Exploration and comparison of several recommender approaches on the
[MovieLens `ml-latest-small`](https://grouplens.org/datasets/movielens/latest/)
dataset (~100k ratings, 610 users, 9,700 movies).

## Approaches

1. **Popularity baseline** — recommend the globally highest-rated movies to every user.
2. **ALS (Spark `pyspark.ml.recommendation.ALS`)** — collaborative-filtering matrix
   factorization, with a hyperparameter search over `rank`, `maxIter` and `regParam`.
3. **Movie content embeddings** — genre one-hot vectors, normalized release year, and
   Word2Vec title embeddings, combined into a per-movie metadata embedding.
4. **Implicit ALS + autoencoder** — collaborative user/movie factors from
   [`implicit`](https://github.com/benfred/implicit), compressed with a small
   autoencoder so they can be combined with other embeddings.
5. **DNN rating predictor** — a feed-forward network over concatenated user/movie
   embeddings, trained to predict the rating directly (several activation/
   regularization variants are shown as they were explored during development).
6. **Item-based KNN** — planned but not yet implemented (see Future Work in the notebook).

## Results

| Model | Metric | Validation | Test |
|---|---|---|---|
| Popularity baseline | RMSE | 1.124 | 1.060 |
| Popularity baseline | MAP@100 | 8.0e-07 | 1.6e-05 |
| ALS (rank=75, maxIter=10, regParam=0.15) | MAP@100 / NDCG@100 | 4.5e-04 / 4.8e-03 | 5.4e-04 / 7.8e-03 |
| ALS (tuned, rank=200, maxIter=15, regParam=0.15) | MSE | 0.891 | 0.769 |
| DNN on learned embeddings | Loss (MSE) | ~0.87–0.92 (final epoch) | 0.802 |

The tuned ALS model and the DNN trained on its embeddings both substantially
outperform the popularity baseline on rating-prediction error. Ranking metrics
(MAP@100, NDCG@100) stay low across the board at this dataset size.

![DNN training, validation, and test loss over epochs](assets/training_curves.png)

## Setup

```bash
pip install -r requirements.txt
```

ALS requires a local Spark + Java 8 environment; the notebook includes the
`apt-get`/`wget` setup cell for running on Google Colab. Download
`ratings.csv` and `movies.csv` from the MovieLens `ml-latest-small` dataset
and place them in the working directory (or upload them via the first cell
when running in Colab).

## Notebook

See [`MovieRecommendationSystem.ipynb`](MovieRecommendationSystem.ipynb) for
the full, consolidated walkthrough.
