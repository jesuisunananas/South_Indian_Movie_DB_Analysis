import os
import json
import pickle
import pandas as pd
import numpy as np
import optuna
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.ensemble import VotingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from category_encoders import TargetEncoder
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sentence_transformers import SentenceTransformer

def extract_primary(text):
    if pd.isna(text):
        return "Unknown"
    return str(text).split(',')[0].strip()

def main():
    print("Loading dataset...")
    df = pd.read_csv('datasets/analysis_ready_with_themes.csv')
    
    # Fill any missing overviews
    df['Overview'] = df['Overview'].fillna("A movie summary.")
    
    # 1. Feature Engineering: Text Embeddings
    print("Generating Sentence Embeddings (this may take a minute)...")
    # Suppress warnings
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    st_model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = st_model.encode(df['Overview'].tolist(), show_progress_bar=False)
    
    embedding_cols = [f'emb_{i}' for i in range(embeddings.shape[1])]
    emb_df = pd.DataFrame(embeddings, columns=embedding_cols)
    df = pd.concat([df, emb_df], axis=1)
    
    # 2. Clean features
    df['Runtime'] = pd.to_numeric(df['Runtime'], errors='coerce')
    df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
    df['ImdbRating'] = pd.to_numeric(df['ImdbRating'], errors='coerce')
    df['NumberOfRatings'] = pd.to_numeric(df['NumberOfRatings'], errors='coerce')
    df = df.dropna(subset=['Runtime', 'Year', 'ImdbRating', 'NumberOfRatings'])
    
    # 3. Feature Engineering: Log Transform Popularity
    df['NumberOfRatingsLog'] = np.log1p(df['NumberOfRatings'])
    
    df['Director'] = df['Director'].apply(extract_primary)
    df['Starring'] = df['Starring'].apply(extract_primary)
    df['WrittenBy'] = df['WrittenBy'].apply(extract_primary)
    df['Genre'] = df['Genre'].apply(extract_primary)
    
    themes = ["Violence", "Romance", "Comedy", "Tragedy", "Hero's Journey", "Revenge", "Family Drama", "Supernatural"]
    
    # 4. Train/Test Split
    print("Splitting dataset...")
    cat_cols = ['Director', 'Starring', 'WrittenBy', 'Genre']
    num_cols = ['Year', 'Runtime', 'NumberOfRatingsLog'] + themes
    feature_cols = cat_cols + num_cols + embedding_cols
    
    X = df[feature_cols]
    y = df['ImdbRating']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Save the split column structure for later
    with open('models/feature_cols.json', 'w') as f:
        json.dump({'cat_cols': cat_cols, 'num_cols': num_cols, 'embedding_cols': embedding_cols}, f)
        
    print("Defining Pipeline with ColumnTransformer (PCA + TargetEncoding)...")
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', TargetEncoder(smoothing=10.0), cat_cols),
            ('pca', PCA(n_components=20), embedding_cols)
        ],
        remainder='passthrough'
    )
    
    # 5. Hyperparameter Tuning using Optuna
    print("Running Optuna for XGBoost Tuning (15 trials)...")
    def objective_xgb(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 150),
            'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.2, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 6),
            'subsample': trial.suggest_float('subsample', 0.7, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 1.0),
            'random_state': 42,
            'verbosity': 0
        }
        
        model = XGBRegressor(**params)
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
        kf = KFold(n_splits=3, shuffle=True, random_state=42) 
        cv_res = cross_validate(pipeline, X_train, y_train, cv=kf, scoring='neg_mean_absolute_error', n_jobs=-1)
        return -cv_res['test_score'].mean()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study_xgb = optuna.create_study(direction='minimize')
    study_xgb.optimize(objective_xgb, n_trials=15)
    
    best_xgb_params = study_xgb.best_params
    best_xgb_params['random_state'] = 42
    print(f"Best XGBoost Params: {best_xgb_params}")
    
    print("Running Optuna for CatBoost Tuning (10 trials)...")
    def objective_cat(trial):
        params = {
            'iterations': trial.suggest_int('iterations', 50, 150),
            'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.2, log=True),
            'depth': trial.suggest_int('depth', 3, 6),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1.0, 10.0),
            'random_seed': 42,
            'silent': True
        }
        
        model = CatBoostRegressor(**params)
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
        kf = KFold(n_splits=3, shuffle=True, random_state=42) 
        cv_res = cross_validate(pipeline, X_train, y_train, cv=kf, scoring='neg_mean_absolute_error', n_jobs=-1)
        return -cv_res['test_score'].mean()
        
    study_cat = optuna.create_study(direction='minimize')
    study_cat.optimize(objective_cat, n_trials=10)
    
    best_cat_params = study_cat.best_params
    best_cat_params['random_seed'] = 42
    best_cat_params['silent'] = True
    print(f"Best CatBoost Params: {best_cat_params}")
    
    # Define models
    xgb_model = XGBRegressor(**best_xgb_params)
    cat_model = CatBoostRegressor(**best_cat_params)
    
    ensemble = VotingRegressor(estimators=[('xgb', xgb_model), ('cat', cat_model)])
    
    final_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('ensemble', ensemble)
    ])
    
    # 6. Final CV Evaluation
    print("\nRunning 5-Fold Cross-Validation on Final Ensemble Pipeline...")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {'MAE': 'neg_mean_absolute_error', 'RMSE': 'neg_root_mean_squared_error', 'R2': 'r2'}
    cv_results = cross_validate(final_pipeline, X_train, y_train, cv=kf, scoring=scoring, n_jobs=-1)
    
    print("\n--- NEW 5-Fold Cross-Validation Metrics ---")
    print(f"Mean Absolute Error (MAE): {-cv_results['test_MAE'].mean():.3f} (±{cv_results['test_MAE'].std():.3f})")
    print(f"Root Mean Squared Error (RMSE): {-cv_results['test_RMSE'].mean():.3f} (±{cv_results['test_RMSE'].std():.3f})")
    print(f"R-Squared (R2): {cv_results['test_R2'].mean():.3f} (±{cv_results['test_R2'].std():.3f})")
    print("-------------------------------------------")
    
    # 7. Train Final Pipeline on full training data
    print("\nTraining Final Ensemble Pipeline on full 80% training set...")
    final_pipeline.fit(X_train, y_train)
    
    y_pred = final_pipeline.predict(X_test)
    print("\n--- Final Holdout Test Set Metrics ---")
    print(f"Holdout Test MAE:  {mean_absolute_error(y_test, y_pred):.3f}")
    print(f"Holdout Test RMSE: {root_mean_squared_error(y_test, y_pred):.3f}")
    print(f"Holdout Test R2:   {r2_score(y_test, y_pred):.3f}")
    
    # Save the full pipeline
    with open('models/ensemble_pipeline.pkl', 'wb') as f:
        pickle.dump(final_pipeline, f)
        
    global_mean = y_train.mean()
    with open('models/global_mean.json', 'w') as f:
        json.dump({'global_mean': float(global_mean)}, f)
        
    print("Data prep and modeling complete! Pipeline saved in 'models/' directory.")

if __name__ == "__main__":
    main()
