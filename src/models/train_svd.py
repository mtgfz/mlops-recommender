"""SVD (matrix factorization) experiment, separate from the DVC pipeline."""
import json
import pickle

import mlflow
import numpy as np
import pandas as pd
import yaml

with open("configs/config.yaml") as f:
    cfg = yaml.safe_load(f)["model"]

train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")

users = pd.Index(train["user_id"].unique())
movies = pd.Index(train["movie_id"].unique())
u = users.get_indexer(train["user_id"])
m = movies.get_indexer(train["movie_id"])
r = train["rating"].to_numpy(dtype=float)

rng = np.random.default_rng(cfg["seed"])
mean = r.mean()
bu, bm = np.zeros(len(users)), np.zeros(len(movies))          # biases
P = rng.normal(0, 0.1, (len(users), cfg["n_factors"]))        # user tastes
Q = rng.normal(0, 0.1, (len(movies), cfg["n_factors"]))       # movie traits
lr, reg = cfg["lr_all"], cfg["reg_all"]

for epoch in range(cfg["n_epochs"]):
    order = rng.permutation(len(r))
    for start in range(0, len(r), 256):
        i = order[start:start + 256]
        a, b = u[i], m[i]
        pu, qm = P[a], Q[b]
        err = r[i] - (mean + bu[a] + bm[b] + (pu * qm).sum(axis=1))
        np.add.at(bu, a, lr * (err - reg * bu[a]))
        np.add.at(bm, b, lr * (err - reg * bm[b]))
        np.add.at(P, a, lr * (err[:, None] * qm - reg * pu))
        np.add.at(Q, b, lr * (err[:, None] * pu - reg * qm))
    print(f"epoch {epoch + 1}/{cfg['n_epochs']}")

# Predict. A user or movie never seen in training gets no personal part.
tu = users.get_indexer(test["user_id"])
tm = movies.get_indexer(test["movie_id"])
known_u, known_m = tu >= 0, tm >= 0
both = known_u & known_m
pred = np.full(len(test), mean)
pred[known_u] += bu[tu[known_u]]
pred[known_m] += bm[tm[known_m]]
pred[both] += (P[tu[both]] * Q[tm[both]]).sum(axis=1)
pred = np.clip(pred, 1, 5) / 5

truth = test["rating_normalized"].to_numpy()
movie_means = train.groupby("movie_id")["rating_normalized"].mean()
base = test["movie_id"].map(movie_means).fillna(0.5).to_numpy()
metrics = {
    "rmse_svd": float(np.sqrt(np.mean((truth - pred) ** 2))),
    "rmse_baseline": float(np.sqrt(np.mean((truth - base) ** 2))),
    "share_test_unknown_user": float(1 - known_u.mean()),
}
print(metrics)

with open("models/svd.pkl", "wb") as f:
    pickle.dump({"mean": mean, "bu": bu, "bm": bm, "P": P, "Q": Q,
                 "users": users, "movies": movies}, f)
with open("models/svd_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

mlflow.set_experiment("recommender-baseline")
with mlflow.start_run(run_name="svd"):
    mlflow.log_params(cfg)
    mlflow.log_metrics(metrics)
