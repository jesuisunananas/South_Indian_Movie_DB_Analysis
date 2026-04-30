import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import TruncatedSVD
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from utils import custom_tokenizer, fill_na_text, SentenceEmbeddingTransformer

def train_model(input_path, model_path):
    print(f"Loading enriched data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # Drop rows without rating just in case
    df = df.dropna(subset=['Rating(10)'])
    
    # Define features and target
    df['Log_Votes'] = np.log1p(df['Votes'])
    X = df[['Year', 'Timing(min)', 'Votes', 'Log_Votes', 'Language', 'Genre', 'Top_5_Actors', 'summary_text']]
    y = df['Rating(10)']
    
    # Text transformers need to receive 1D arrays or series, so we use custom wrappers
    # ColumnTransformer processes columns in parallel
    
    # Combine default stop words with common movie dataset noise
    custom_stopwords = list(ENGLISH_STOP_WORDS.union({
        'film', 'movie', 'story', 'directed', 'director', 'music', 'produced', 
        'starring', 'released', 'role', 'roles', 'played', 'plays', 'transl'
    }))
    
    # Log transform votes for much better scaling
    # Removed redundant Log_Votes
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), ['Year', 'Timing(min)', 'Log_Votes']),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['Language']),
            # For Genre and Actors, we treat them as comma-separated text
            ('genre_tfidf', TfidfVectorizer(tokenizer=custom_tokenizer, token_pattern=None, min_df=5), 'Genre'),
            ('actors_tfidf', TfidfVectorizer(tokenizer=custom_tokenizer, token_pattern=None, max_features=50), 'Top_5_Actors'),
            # For Summary, use better semantic embeddings condensed via SVD
            ('summary_embedding', Pipeline([
                ('embedder', SentenceEmbeddingTransformer()),
                ('svd', TruncatedSVD(n_components=15, random_state=42))
            ]), 'summary_text')
        ],
        remainder='drop'
    )
    
    # The ColumnTransformer might fail if there are NaNs in text columns, let's create a pipeline step to fill NaNs
    text_fillna = FunctionTransformer(fill_na_text, validate=False)
    
    X_filled = text_fillna.fit_transform(X)
    
    print("Training model with optimized hyperparameters ...")
    X_train, X_test, y_train, y_test = train_test_split(X_filled, y, test_size=0.15, random_state=42)
    
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', XGBRegressor(
                n_estimators=800, 
                learning_rate=0.01, 
                max_depth=5, 
                min_child_weight=3,
                subsample=0.6,
                colsample_bytree=1.0,
                gamma=0.1,
                reg_alpha=0,
                reg_lambda=0.1,
                random_state=42
            ))
        ])
        
    model_pipeline.fit(X_train, y_train)
    y_pred_test = model_pipeline.predict(X_test)
    r2_test = r2_score(y_test, y_pred_test)
    
    y_pred_train = model_pipeline.predict(X_train)
    r2_train = r2_score(y_train, y_pred_train)
    mae = mean_absolute_error(y_test, y_pred_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    
    print(f"Model Results:")
    print(f"  Training R2: {r2_train:.3f}")
    print(f"  Test R2:     {r2_test:.3f}")
    print(f"  Test MAE:    {mae:.3f}")
    print(f"  Test RMSE:   {rmse:.3f}")
    
    print("\nRunning 5-Fold Cross Validation for True Reliability...")
    cv_scores = cross_val_score(model_pipeline, X_filled, y, cv=5, scoring='r2', n_jobs=-1)
    print(f"  5-Fold CV R2: {np.mean(cv_scores):.3f} (± {np.std(cv_scores):.3f})")
    
    import json
    metrics = {
        "Train_R2": round(r2_train, 2),
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2_test, 2)
    }
    print("Saving metrics to model_metrics.json...")
    with open('model_metrics.json', 'w') as f:
        json.dump(metrics, f)
        
    print(f"Saving model to {model_path}...")
    joblib.dump(model_pipeline, model_path)
    print("Done!")

if __name__ == "__main__":
    train_model('datasets/high_quality_movies_with_better_summaries.csv', 'movie_rating_model.pkl')
