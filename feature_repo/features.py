from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float32, Int64

user = Entity(name="user_id", join_keys=["user_id"], value_type=ValueType.INT64)
movie = Entity(name="movie_id", join_keys=["movie_id"], value_type=ValueType.INT64)

user_features = FeatureView(
    name="user_features",
    entities=[user],
    ttl=timedelta(days=10000),
    schema=[
        Field(name="n_ratings", dtype=Int64),
        Field(name="avg_rating", dtype=Float32),
        Field(name="std_rating", dtype=Float32),
        Field(name="rating_range", dtype=Float32),
        Field(name="activity_span_days", dtype=Float32),
        Field(name="n_unique_movies", dtype=Int64),
    ],
    source=FileSource(path="../data/features/user_features.parquet",
                      timestamp_field="datetime"),
)

movie_features = FeatureView(
    name="movie_features",
    entities=[movie],
    ttl=timedelta(days=10000),
    schema=[
        Field(name="n_ratings", dtype=Int64),
        Field(name="avg_rating", dtype=Float32),
        Field(name="std_rating", dtype=Float32),
        Field(name="popularity_score", dtype=Float32),
        Field(name="pct_high_rating", dtype=Float32),
        Field(name="pct_low_rating", dtype=Float32),
    ],
    source=FileSource(path="../data/features/movie_features.parquet",
                      timestamp_field="created_timestamp"),
)
