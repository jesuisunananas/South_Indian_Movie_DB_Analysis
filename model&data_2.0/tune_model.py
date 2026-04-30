import pandas as pd
import numpy as np
import json
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBRegressor
from utils import custom_tokenizer, fill_na_text, SentenceEmbeddingTransformer

def tune_model():
    print("Loading data...")
    df = pd.read_csv('datasets/high_quality_movies.csv')
    df = df.dropna(subset=['Rating(10)'])
    df['Log_Votes'] = np.log1p(df['Votes'])
    X = df[['Year', 'Timing(min)', 'Votes', 'Log_Votes', 'Language', 'Genre', 'Top_5_Actors', 'Summary']]
    y = df['Rating(10)']

    custom_stopwords = list(ENGLISH_STOP_WORDS.union({
        'film', 'movie', 'story', 'directed', 'director', 'music', 'produced', 
        'starring', 'released', 'role', 'roles', 'played', 'plays', 'transl'
    }))

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), ['Year', 'Timing(min)', 'Log_Votes']),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['Language']),
            ('genre_tfidf', TfidfVectorizer(tokenizer=custom_tokenizer, token_pattern=None, min_df=5), 'Genre'),
            ('actors_tfidf', TfidfVectorizer(tokenizer=custom_tokenizer, token_pattern=None, max_features=50), 'Top_5_Actors'),
            ('summary_embedding', Pipeline([
                ('embedder', SentenceEmbeddingTransformer()),
                ('svd', TruncatedSVD(n_components=15, random_state=42))
            ]), 'Summary')
        ],
        remainder='drop'
    )

    text_fillna = FunctionTransformer(fill_na_text, validate=False)
    X_filled = text_fillna.fit_transform(X)

    print("Pre-computing features (this takes a moment)...")
    X_precomputed = preprocessor.fit_transform(X_filled)

    print(f"Features shape: {X_precomputed.shape}")

    xgb = XGBRegressor(random_state=42)

    param_distributions = {
        'n_estimators': [100, 300, 500, 800, 1000],
        'learning_rate': [0.01, 0.03, 0.05, 0.1, 0.2],
        'max_depth': [3, 5, 7, 9],
        'min_child_weight': [1, 3, 5, 7],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'gamma': [0, 0.1, 0.5, 1],
        'reg_alpha': [0, 0.1, 1, 10],
        'reg_lambda': [0.1, 1, 10]
    }

    print("Starting RandomizedSearchCV with 5-Fold CV...")
    search = RandomizedSearchCV(
        estimator=xgb,
        param_distributions=param_distributions,
        n_iter=25, 
        scoring='r2',
        cv=5,
        verbose=1,
        n_jobs=-1, 
        random_state=42
    )

    search.fit(X_precomputed, y)

    print(f"Best CV R2 Score: {search.best_score_:.4f}")
    print("Best Parameters:")
    for k, v in search.best_params_.items():
        print(f"  {k}: {v}")

    with open('best_params.json', 'w') as f:
        json.dump(search.best_params_, f, indent=4)

if __name__ == '__main__':
    tune_model()
