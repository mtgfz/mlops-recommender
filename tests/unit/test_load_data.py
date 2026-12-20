from pathlib import Path

import pandas as pd

from src.data.load_data import load_config, preprocess


def test_load_config():
    config = load_config()
    assert 0 < config["data"]["test_size"] < 1
    assert Path(config["data"]["raw_path"]).name == "ratings.dat"


def test_preprocess(tmp_path):
    ratings = pd.DataFrame({
        "user_id": [1, 1, 1, 2],
        "movie_id": [10, 10, 11, 10],
        "rating": [5, 5, 1, 3],
    })
    config = {"data": {"processed_path": str(tmp_path / "clean.csv")}}
    clean = preprocess(ratings, config)
    assert len(clean) == 3
    assert not clean.duplicated(["user_id", "movie_id"]).any()
    assert clean.rating_normalized.tolist() == [1.0, 0.2, 0.6]
