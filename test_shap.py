import pickle
import pandas as pd
import shap
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("Loading pipeline...")
with open('models/ensemble_pipeline.pkl', 'rb') as f:
    model_pipeline = pickle.load(f)

with open('models/feature_cols.json', 'r') as f:
    import json
    feature_cols = json.load(f)
    
cat_cols = feature_cols['cat_cols']
num_cols = feature_cols['num_cols']
embedding_cols = feature_cols['embedding_cols']

# Dummy data
input_data = {
    'Year': 2026,
    'Runtime': 120,
    'NumberOfRatingsLog': np.log1p(1000), 
    'Director': 'Unknown',
    'Starring': 'Unknown',
    'WrittenBy': 'Unknown',
    'Genre': 'Action'
}
themes = ["Violence", "Romance", "Comedy", "Tragedy", "Hero's Journey", "Revenge", "Family Drama", "Supernatural"]
for theme in themes:
    input_data[theme] = 0.5
for i in range(384):
    input_data[f'emb_{i}'] = 0.0

df_input = pd.DataFrame([input_data])
ordered_cols = cat_cols + num_cols + embedding_cols
df_input = df_input[ordered_cols]

print("Predicting...")
pred = model_pipeline.predict(df_input)
print("Prediction:", pred)

print("Running SHAP...")
preprocessor = model_pipeline.named_steps['preprocessor']
xgb_model = model_pipeline.named_steps['ensemble'].estimators_[0]

X_preprocessed = preprocessor.transform(df_input)

pca_names = [f"PCA_{i+1}" for i in range(20)]
feature_names = cat_cols + pca_names + num_cols

X_df_preprocessed = pd.DataFrame(X_preprocessed, columns=feature_names)

print("Explaining...")
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer(X_df_preprocessed)
print("SHAP successful!")
