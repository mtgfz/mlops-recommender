import json
import os

import pandas as pd

df = pd.read_csv("data/processed/train.csv")

# 1. One row per user
users = df.groupby("user_id").agg(
    n_ratings=("rating", "count"), avg_rating=("rating", "mean"),
    std_rating=("rating", "std"), min_rating=("rating", "min"),
    max_rating=("rating", "max"), first_rating=("timestamp", "min"),
    last_rating=("timestamp", "max"), n_unique_movies=("movie_id", "nunique"),
).reset_index()
users["rating_range"] = users["max_rating"] - users["min_rating"]
users["activity_span_days"] = (users["last_rating"] - users["first_rating"]) / 86400
users["datetime"] = pd.to_datetime(users["last_rating"], unit="s", utc=True)
users = users.fillna(0)

# 2. One row per movie
movies = df.groupby("movie_id").agg(
    n_ratings=("rating", "count"), avg_rating=("rating", "mean"),
    std_rating=("rating", "std"),
    pct_high_rating=("rating", lambda x: (x >= 4).mean()),
    pct_low_rating=("rating", lambda x: (x <= 2).mean()),
).reset_index()
spread = movies["n_ratings"].max() - movies["n_ratings"].min()
movies["popularity_score"] = (
    (movies["n_ratings"] - movies["n_ratings"].min()) / spread if spread else 0.0)
movies["created_timestamp"] = pd.Timestamp.now(tz="UTC")
movies = movies.fillna(0)

# 3. One row per (user, movie) pair
inter = df[["user_id", "movie_id", "rating", "timestamp"]].copy()
inter["rating_centered"] = df["rating"] - df.groupby("user_id")["rating"].transform("mean")
inter["rating_vs_movie_avg"] = df["rating"] - df.groupby("movie_id")["rating"].transform("mean")

os.makedirs("data/features", exist_ok=True)
users.to_parquet("data/features/user_features.parquet", index=False)
movies.to_parquet("data/features/movie_features.parquet", index=False)
inter.to_parquet("data/features/interaction_features.parquet", index=False)
metrics = {"n_user_features": len(users.columns) - 1,
           "n_movie_features": len(movies.columns) - 1,
           "n_interactions": len(inter)}
with open("data/features/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(metrics)
