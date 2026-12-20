"""Baseline recommender (mean rating per movie) tracked with MLflow.

Uses the temporal split produced by src/data/preprocess.py
(data/processed/train.csv and test.csv) so it works as the DVC `train` stage.
"""
import json
import logging
import os
import pickle

import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_squared_error

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config():
    with open("configs/config.yaml") as f:
        return yaml.safe_load(f)


def train(config: dict):
    """Train a basic baseline: mean normalized rating per movie."""
    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    movie_means = train_df.groupby("movie_id")["rating_normalized"].mean()

    test_df = test_df.copy()
    test_df["predicted"] = test_df["movie_id"].map(movie_means).fillna(0.5)
    rmse = float(
        np.sqrt(mean_squared_error(test_df["rating_normalized"], test_df["predicted"]))
    )
    logger.info(f"RMSE : {rmse:.4f}")

    os.makedirs("models", exist_ok=True)
    with open("models/recommender.pkl", "wb") as f:
        pickle.dump(movie_means, f)
    with open("models/metrics.json", "w") as f:
        json.dump({"rmse": rmse}, f, indent=2)

    return rmse, movie_means


if __name__ == "__main__":
    config = load_config()
    mlflow.set_experiment("recommender-baseline")
    with mlflow.start_run(run_name="baseline-mean"):
        if "model" in config:
            mlflow.log_params(config["model"])
        rmse, model = train(config)
        mlflow.log_metric("rmse", rmse)
        logger.info("Run MLflow enregistré!")
