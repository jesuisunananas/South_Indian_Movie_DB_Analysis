import joblib
import numpy as np

model_pipeline = joblib.load('movie_rating_model.pkl')
regressor = model_pipeline.named_steps['regressor']
importances = regressor.feature_importances_

print(f"Total features: {len(importances)}")
# We don't have get_feature_names_out easily because FunctionTransformer might not support it, 
# but let's just see if the embedding features (the last 384) have any importance > 0.
# Let's count how many embedding features have importance > 0
# The columns are: Year, Timing, Log_Votes, Language(OneHot), Genre(TFIDF), Actors(TFIDF), Summary(384)
# We can just check the last 384 features.

embedding_importances = importances[-384:]
non_zero_emb = np.sum(embedding_importances > 0)
total_emb_importance = np.sum(embedding_importances)

print(f"Number of embedding features with >0 importance: {non_zero_emb} out of 384")
print(f"Total importance weight of embeddings: {total_emb_importance:.4f}")

# Also let's check the first few features
print(f"First 10 feature importances: {importances[:10]}")
