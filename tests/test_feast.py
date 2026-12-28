import pandas as pd
from feast import FeatureStore

store = FeatureStore(repo_path="feature_repo")
users = pd.read_parquet("data/features/user_features.parquet").head(5)
entity_df = pd.DataFrame({"user_id": users["user_id"].values,
                          "event_timestamp": users["datetime"].values})
print(store.get_historical_features(
    entity_df=entity_df,
    features=["user_features:avg_rating", "user_features:n_ratings",
              "user_features:activity_span_days"],
).to_df())
