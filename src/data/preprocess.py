"""TP2 - DVC preprocess stage: clean, temporal split, quality metrics."""
import json
import logging
import os

import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(path="configs/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def load_and_preprocess(config):
    """Load and preprocess MovieLens data."""
    logger.info("Chargement des ratings...")
    ratings = pd.read_csv(
        "data/raw/ml-1m/ratings.dat",
        sep="::",
        names=["user_id", "movie_id", "rating", "timestamp"],
        engine="python",
    )

    logger.info("Chargement des films...")
    movies = pd.read_csv(
        "data/raw/ml-1m/movies.dat",
        sep="::",
        names=["movie_id", "title", "genres"],
        engine="python",
        encoding="latin-1",
    )

    logger.info("Preprocessing...")
    ratings = ratings.drop_duplicates(subset=["user_id", "movie_id"])
    ratings["rating_normalized"] = ratings["rating"] / 5.0
    df = ratings.merge(movies[["movie_id", "genres"]], on="movie_id", how="left")

    # Temporal train/test split
    threshold = df["timestamp"].quantile(1 - config["data"]["test_size"])
    train = df[df["timestamp"] <= threshold]
    test = df[df["timestamp"] > threshold]

    n_users = int(df["user_id"].nunique())
    n_movies = int(df["movie_id"].nunique())
    sparsity = float(1 - len(df) / (n_users * n_movies))

    logger.info(f"Train : {len(train)} ratings")
    logger.info(f"Test : {len(test)} ratings")
    logger.info(f"Users : {n_users}")
    logger.info(f"Films : {n_movies}")
    logger.info(f"Sparsité: {sparsity:.2%}")

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/ratings_clean.csv", index=False)
    train.to_csv("data/processed/train.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)

    metrics = {
        "n_ratings": len(df),
        "n_users": n_users,
        "n_movies": n_movies,
        "n_train": len(train),
        "n_test": len(test),
        "sparsity": sparsity,
    }
    with open("data/processed/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Preprocessing terminé!")
    return metrics


if __name__ == "__main__":
    config = load_config()
    print(load_and_preprocess(config))
