from feast import FeatureStore

store = FeatureStore(repo_path="feature_repo")
result = store.get_online_features(
    features=["user_features:avg_rating", "user_features:n_ratings"],
    entity_rows=[{"user_id": 1}, {"user_id": 2}],
).to_dict()
print(result)
