#!/usr/bin/env python3

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_CSV = PROJECT_ROOT / "data/final/movie_model_train.csv"
TEST_CSV = PROJECT_ROOT / "data/final/movie_model_test.csv"
SCHEMA_JSON = PROJECT_ROOT / "data/final/movie_model_dataset_schema.json"
MODEL_DIR = PROJECT_ROOT / "models/imdb_score_best"
RANDOM_STATE = 42
CV_FOLDS = 4
HISTORY_FOLDS = 4

ACTOR_COLUMNS = ["actor_1", "actor_2", "actor_3", "actor_4", "actor_5"]
DIRECTOR_COLUMNS = ["director_1", "director_2"]
COMBO_COLUMNS = ["actor_1_director_1_combo"]
DEFAULT_TEXT_COLUMNS = [
    "title_text",
    "genres_text",
    "actors_text",
    "directors_text",
    "people_text",
    "wiki_description_text",
    "summary_terms_text",
    "story_text",
]
TEXT_VECTORIZER_CONFIG = {
    "title_text": {"min_df": 3, "ngram_range": (1, 2), "sublinear_tf": True, "max_features": 4000},
    "genres_text": {"min_df": 2, "ngram_range": (1, 2), "sublinear_tf": True, "max_features": 500},
    "actors_text": {"min_df": 3, "ngram_range": (1, 2), "sublinear_tf": True, "max_features": 3000},
    "directors_text": {"min_df": 3, "ngram_range": (1, 2), "sublinear_tf": True, "max_features": 1500},
    "people_text": {"min_df": 3, "ngram_range": (1, 2), "sublinear_tf": True, "max_features": 5000},
    "wiki_description_text": {"min_df": 3, "ngram_range": (1, 2), "sublinear_tf": True, "max_features": 1500},
    "summary_terms_text": {"min_df": 2, "ngram_range": (1, 2), "sublinear_tf": True, "max_features": 1000},
    "story_text": {"min_df": 3, "ngram_range": (1, 2), "sublinear_tf": True, "max_features": 6000},
}
POPULARITY_NUMERIC_COLUMNS = ["vote_count", "vote_count_missing", "log_vote_count"]
POPULARITY_CATEGORICAL_COLUMNS = ["vote_bucket"]
DERIVED_NUMERIC_COLUMNS = ["log_runtime_minutes", "runtime_per_genre"]
HISTORY_NUMERIC_COLUMNS = [
    "actor_history_count_mean",
    "actor_history_count_max",
    "actor_history_rating_mean",
    "actor_history_rating_max",
    "lead_actor_history_count",
    "lead_actor_history_rating",
    "director_history_count_mean",
    "director_history_count_max",
    "director_history_rating_mean",
    "director_history_rating_max",
    "lead_director_history_count",
    "lead_director_history_rating",
    "combo_history_count",
    "combo_history_rating",
]
ERROR_EXAMPLES_COUNT = 25


@dataclass
class ModelCandidate:
    name: str
    family: str
    use_text: bool
    use_popularity: bool
    estimator: object | None = None
    catboost_params: dict | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and compare IMDb score regression models.")
    parser.add_argument("--train", type=Path, default=TRAIN_CSV, help=f"Train CSV path. Default: {TRAIN_CSV}")
    parser.add_argument("--test", type=Path, default=TEST_CSV, help=f"Test CSV path. Default: {TEST_CSV}")
    parser.add_argument("--schema", type=Path, default=SCHEMA_JSON, help=f"Schema JSON path. Default: {SCHEMA_JSON}")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR, help=f"Model output directory. Default: {MODEL_DIR}")
    parser.add_argument("--cv-folds", type=int, default=CV_FOLDS, help=f"Outer CV folds. Default: {CV_FOLDS}")
    parser.add_argument("--history-folds", type=int, default=HISTORY_FOLDS, help=f"History feature OOF folds. Default: {HISTORY_FOLDS}")
    return parser.parse_args()


def load_schema(schema_path: Path) -> dict:
    return json.loads(schema_path.read_text(encoding="utf-8"))


def build_stratify_labels(frame: pd.DataFrame) -> pd.Series:
    rating_bucket = (frame["imdb_rating"].astype(float) * 2).round().astype(int).astype(str)
    labels = frame["language"].astype(str) + "__" + rating_bucket
    counts = labels.value_counts()
    if counts.min() < 5:
        return frame["language"].astype(str)
    return labels


def evaluate_predictions(actual: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(mean_squared_error(actual, predictions, squared=False)),
        "mae": float(mean_absolute_error(actual, predictions)),
        "r2": float(r2_score(actual, predictions)),
    }


def build_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    model_frame = frame.copy()
    model_frame["runtime_minutes"] = pd.to_numeric(model_frame["runtime_minutes"], errors="coerce")
    model_frame["vote_count"] = pd.to_numeric(model_frame["vote_count"], errors="coerce").fillna(0.0)
    model_frame["vote_count_missing"] = pd.to_numeric(model_frame["vote_count_missing"], errors="coerce").fillna(0).astype(int)
    model_frame["genre_count"] = pd.to_numeric(model_frame["genre_count"], errors="coerce").fillna(0).astype(int)
    model_frame["runtime_per_genre"] = model_frame["runtime_minutes"] / model_frame["genre_count"].replace(0, np.nan)
    model_frame["log_vote_count"] = np.log1p(model_frame["vote_count"].clip(lower=0))
    model_frame["log_runtime_minutes"] = np.log1p(model_frame["runtime_minutes"].clip(lower=0))

    for column in DEFAULT_TEXT_COLUMNS:
        if column not in model_frame.columns:
            model_frame[column] = ""
        model_frame[column] = model_frame[column].fillna("").astype(str)

    for column in ACTOR_COLUMNS + DIRECTOR_COLUMNS + COMBO_COLUMNS:
        if column not in model_frame.columns:
            model_frame[column] = ""
        model_frame[column] = model_frame[column].fillna("").astype(str)

    return model_frame


def get_model_columns(schema: dict, frame: pd.DataFrame, use_text: bool, use_popularity: bool) -> tuple[list[str], list[str], list[str]]:
    numeric_columns = list(schema["numeric_feature_columns"])
    categorical_columns = list(schema["categorical_feature_columns"])

    for column in DERIVED_NUMERIC_COLUMNS + HISTORY_NUMERIC_COLUMNS:
        if column in frame.columns:
            numeric_columns.append(column)

    if not use_popularity:
        numeric_columns = [column for column in numeric_columns if column not in POPULARITY_NUMERIC_COLUMNS]
        categorical_columns = [column for column in categorical_columns if column not in POPULARITY_CATEGORICAL_COLUMNS]

    text_columns: list[str] = []
    if use_text:
        schema_text_columns = schema.get("text_feature_columns", DEFAULT_TEXT_COLUMNS)
        text_columns = [column for column in schema_text_columns if column in frame.columns]

    numeric_columns = [column for column in numeric_columns if column in frame.columns]
    categorical_columns = [column for column in categorical_columns if column in frame.columns]
    return numeric_columns, categorical_columns, text_columns


def build_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
    text_columns: list[str],
    include_text: bool,
) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
        ]
    )

    transformers: list[tuple[str, object, object]] = [
        ("num", numeric_pipeline, numeric_columns),
        ("cat", categorical_pipeline, categorical_columns),
    ]

    if include_text:
        for column in text_columns:
            vectorizer_config = TEXT_VECTORIZER_CONFIG.get(column)
            if not vectorizer_config:
                continue
            transformers.append(
                (
                    column,
                    TfidfVectorizer(**vectorizer_config),
                    column,
                )
            )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_linear_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
    text_columns: list[str],
    include_text: bool,
) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=False)),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
        ]
    )

    transformers: list[tuple[str, object, object]] = [
        ("num", numeric_pipeline, numeric_columns),
        ("cat", categorical_pipeline, categorical_columns),
    ]

    if include_text:
        for column in text_columns:
            vectorizer_config = TEXT_VECTORIZER_CONFIG.get(column)
            if not vectorizer_config:
                continue
            transformers.append(
                (
                    column,
                    TfidfVectorizer(**vectorizer_config),
                    column,
                )
            )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def fit_entity_stats(
    frame: pd.DataFrame,
    target: pd.Series,
    columns: list[str],
    unknown_token: str,
    smoothing: float,
) -> tuple[dict[str, int], dict[str, float], float]:
    count_map: dict[str, int] = {}
    rating_sum_map: dict[str, float] = {}
    global_mean = float(target.mean())

    for row_index, (_, row) in enumerate(frame[columns].iterrows()):
        seen_entities: set[str] = set()
        rating_value = float(target.iloc[row_index])
        for column in columns:
            entity = str(row[column]).strip()
            if not entity or entity == unknown_token or entity in seen_entities:
                continue
            seen_entities.add(entity)
            count_map[entity] = count_map.get(entity, 0) + 1
            rating_sum_map[entity] = rating_sum_map.get(entity, 0.0) + rating_value

    mean_map: dict[str, float] = {}
    for entity, count_value in count_map.items():
        entity_mean = rating_sum_map[entity] / count_value
        smoothed_mean = ((count_value * entity_mean) + (smoothing * global_mean)) / (count_value + smoothing)
        mean_map[entity] = smoothed_mean

    return count_map, mean_map, global_mean


def fit_history_maps(frame: pd.DataFrame, target: pd.Series) -> dict:
    actor_count_map, actor_mean_map, global_mean = fit_entity_stats(
        frame,
        target,
        ACTOR_COLUMNS,
        "actor_unknown",
        smoothing=8.0,
    )
    director_count_map, director_mean_map, _ = fit_entity_stats(
        frame,
        target,
        DIRECTOR_COLUMNS,
        "director_unknown",
        smoothing=5.0,
    )
    combo_count_map, combo_mean_map, _ = fit_entity_stats(
        frame,
        target,
        COMBO_COLUMNS,
        "unknown_combo",
        smoothing=5.0,
    )
    return {
        "global_mean": global_mean,
        "actor_count_map": actor_count_map,
        "actor_mean_map": actor_mean_map,
        "director_count_map": director_count_map,
        "director_mean_map": director_mean_map,
        "combo_count_map": combo_count_map,
        "combo_mean_map": combo_mean_map,
    }


def aggregate_history_values(values: list[float], default_value: float) -> tuple[float, float]:
    if not values:
        return default_value, default_value
    return float(np.mean(values)), float(np.max(values))


def transform_history_features(frame: pd.DataFrame, history_maps: dict) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    global_mean = history_maps["global_mean"]

    for _, row in frame.iterrows():
        actor_entities = []
        for column in ACTOR_COLUMNS:
            entity = str(row[column]).strip()
            if entity and entity != "actor_unknown":
                actor_entities.append(entity)

        director_entities = []
        for column in DIRECTOR_COLUMNS:
            entity = str(row[column]).strip()
            if entity and entity != "director_unknown":
                director_entities.append(entity)

        combo_entity = str(row["actor_1_director_1_combo"]).strip()

        actor_count_values = [history_maps["actor_count_map"].get(entity, 0) for entity in actor_entities]
        actor_rating_values = [history_maps["actor_mean_map"].get(entity, global_mean) for entity in actor_entities]
        director_count_values = [history_maps["director_count_map"].get(entity, 0) for entity in director_entities]
        director_rating_values = [history_maps["director_mean_map"].get(entity, global_mean) for entity in director_entities]

        actor_count_mean, actor_count_max = aggregate_history_values(actor_count_values, 0.0)
        actor_rating_mean, actor_rating_max = aggregate_history_values(actor_rating_values, global_mean)
        director_count_mean, director_count_max = aggregate_history_values(director_count_values, 0.0)
        director_rating_mean, director_rating_max = aggregate_history_values(director_rating_values, global_mean)

        lead_actor = str(row["actor_1"]).strip()
        lead_director = str(row["director_1"]).strip()

        combo_count = 0.0
        combo_rating = global_mean
        if combo_entity and combo_entity != "unknown_combo":
            combo_count = float(history_maps["combo_count_map"].get(combo_entity, 0))
            combo_rating = float(history_maps["combo_mean_map"].get(combo_entity, global_mean))

        rows.append(
            {
                "actor_history_count_mean": actor_count_mean,
                "actor_history_count_max": actor_count_max,
                "actor_history_rating_mean": actor_rating_mean,
                "actor_history_rating_max": actor_rating_max,
                "lead_actor_history_count": float(history_maps["actor_count_map"].get(lead_actor, 0)),
                "lead_actor_history_rating": float(history_maps["actor_mean_map"].get(lead_actor, global_mean)),
                "director_history_count_mean": director_count_mean,
                "director_history_count_max": director_count_max,
                "director_history_rating_mean": director_rating_mean,
                "director_history_rating_max": director_rating_max,
                "lead_director_history_count": float(history_maps["director_count_map"].get(lead_director, 0)),
                "lead_director_history_rating": float(history_maps["director_mean_map"].get(lead_director, global_mean)),
                "combo_history_count": combo_count,
                "combo_history_rating": combo_rating,
            }
        )

    return pd.DataFrame(rows, index=frame.index)


def safe_group_fold_count(group_count: int, requested_folds: int) -> int:
    if group_count < 2:
        raise ValueError("Need at least two groups for grouped cross-validation.")
    return max(2, min(requested_folds, group_count))


def build_cross_fitted_history_features(
    frame: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    n_splits: int,
    random_state: int,
) -> tuple[pd.DataFrame, dict]:
    fold_count = safe_group_fold_count(groups.nunique(), n_splits)
    splitter = StratifiedGroupKFold(n_splits=fold_count, shuffle=True, random_state=random_state)
    stratify_labels = build_stratify_labels(frame)
    history_feature_frame = pd.DataFrame(index=frame.index, columns=HISTORY_NUMERIC_COLUMNS, dtype=float)

    for fit_idx, holdout_idx in splitter.split(frame, stratify_labels, groups):
        fold_frame = frame.iloc[fit_idx].reset_index(drop=True)
        fold_target = target.iloc[fit_idx].reset_index(drop=True)
        history_maps = fit_history_maps(fold_frame, fold_target)
        holdout_history = transform_history_features(frame.iloc[holdout_idx], history_maps)
        history_feature_frame.iloc[holdout_idx] = holdout_history.values

    full_history_maps = fit_history_maps(frame.reset_index(drop=True), target.reset_index(drop=True))
    default_fill_values = {
        "actor_history_count_mean": 0.0,
        "actor_history_count_max": 0.0,
        "actor_history_rating_mean": full_history_maps["global_mean"],
        "actor_history_rating_max": full_history_maps["global_mean"],
        "lead_actor_history_count": 0.0,
        "lead_actor_history_rating": full_history_maps["global_mean"],
        "director_history_count_mean": 0.0,
        "director_history_count_max": 0.0,
        "director_history_rating_mean": full_history_maps["global_mean"],
        "director_history_rating_max": full_history_maps["global_mean"],
        "lead_director_history_count": 0.0,
        "lead_director_history_rating": full_history_maps["global_mean"],
        "combo_history_count": 0.0,
        "combo_history_rating": full_history_maps["global_mean"],
    }
    history_feature_frame = history_feature_frame.fillna(default_fill_values)
    return history_feature_frame.reset_index(drop=True), full_history_maps


def build_candidate_list() -> tuple[list[ModelCandidate], list[str]]:
    candidates = [
        ModelCandidate(
            name="catboost_core",
            family="catboost",
            use_text=False,
            use_popularity=False,
            catboost_params={
                "iterations": 600,
                "learning_rate": 0.03,
                "depth": 7,
                "l2_leaf_reg": 8.0,
                "random_strength": 0.5,
                "bagging_temperature": 1.0,
                "loss_function": "RMSE",
                "eval_metric": "RMSE",
                "verbose": False,
                "allow_writing_files": False,
                "random_seed": RANDOM_STATE,
            },
        ),
        ModelCandidate(
            name="catboost_with_popularity",
            family="catboost",
            use_text=False,
            use_popularity=True,
            catboost_params={
                "iterations": 600,
                "learning_rate": 0.03,
                "depth": 7,
                "l2_leaf_reg": 8.0,
                "random_strength": 0.5,
                "bagging_temperature": 1.0,
                "loss_function": "RMSE",
                "eval_metric": "RMSE",
                "verbose": False,
                "allow_writing_files": False,
                "random_seed": RANDOM_STATE,
            },
        ),
        ModelCandidate(
            name="ridge_text",
            family="linear",
            use_text=True,
            use_popularity=True,
            estimator=Ridge(alpha=3.0, random_state=RANDOM_STATE),
        ),
        ModelCandidate(
            name="elasticnet_text",
            family="linear",
            use_text=True,
            use_popularity=True,
            estimator=ElasticNet(alpha=0.0008, l1_ratio=0.08, max_iter=5000, random_state=RANDOM_STATE),
        ),
        ModelCandidate(
            name="extra_trees",
            family="tree",
            use_text=False,
            use_popularity=True,
            estimator=ExtraTreesRegressor(
                n_estimators=120,
                max_depth=24,
                min_samples_leaf=2,
                max_features="sqrt",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    skipped_models: list[str] = []
    if LGBMRegressor is not None:
        candidates.append(
            ModelCandidate(
                name="lightgbm",
                family="tree",
                use_text=False,
                use_popularity=True,
                estimator=LGBMRegressor(
                    n_estimators=800,
                    learning_rate=0.03,
                    num_leaves=63,
                    subsample=0.85,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    random_state=RANDOM_STATE,
                ),
            )
        )
    else:
        skipped_models.append("lightgbm_not_installed")

    if XGBRegressor is not None:
        candidates.append(
            ModelCandidate(
                name="xgboost",
                family="tree",
                use_text=False,
                use_popularity=True,
                estimator=XGBRegressor(
                    n_estimators=900,
                    learning_rate=0.03,
                    max_depth=6,
                    subsample=0.85,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    objective="reg:squarederror",
                    random_state=RANDOM_STATE,
                    n_jobs=4,
                ),
            )
        )
    else:
        skipped_models.append("xgboost_not_installed")

    return candidates, skipped_models


def train_catboost_candidate(
    train_frame: pd.DataFrame,
    train_target: pd.Series,
    valid_frame: pd.DataFrame,
    valid_target: pd.Series,
    numeric_columns: list[str],
    categorical_columns: list[str],
    text_columns: list[str],
    candidate: ModelCandidate,
) -> tuple[CatBoostRegressor, np.ndarray, dict]:
    feature_columns = numeric_columns + categorical_columns + text_columns

    cat_train = train_frame[feature_columns].copy()
    cat_valid = valid_frame[feature_columns].copy()

    for column in categorical_columns + text_columns:
        cat_train[column] = cat_train[column].fillna("missing").astype(str)
        cat_valid[column] = cat_valid[column].fillna("missing").astype(str)

    train_pool = Pool(
        cat_train,
        train_target,
        feature_names=feature_columns,
        cat_features=categorical_columns,
        text_features=text_columns,
    )
    valid_pool = Pool(
        cat_valid,
        valid_target,
        feature_names=feature_columns,
        cat_features=categorical_columns,
        text_features=text_columns,
    )

    model = CatBoostRegressor(**candidate.catboost_params)
    model.fit(train_pool, eval_set=valid_pool, use_best_model=True, early_stopping_rounds=200)
    predictions = model.predict(valid_pool)
    metadata = {
        "best_iteration": int(model.get_best_iteration()),
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "text_columns": text_columns,
    }
    return model, predictions, metadata


def train_sklearn_candidate(
    train_frame: pd.DataFrame,
    train_target: pd.Series,
    valid_frame: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
    text_columns: list[str],
    candidate: ModelCandidate,
) -> tuple[Pipeline, np.ndarray, dict]:
    if candidate.family == "linear":
        preprocessor = build_linear_preprocessor(numeric_columns, categorical_columns, text_columns, candidate.use_text)
    else:
        preprocessor = build_preprocessor(numeric_columns, categorical_columns, text_columns, candidate.use_text)

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", clone(candidate.estimator)),
        ]
    )

    feature_columns = numeric_columns + categorical_columns + text_columns
    model.fit(train_frame[feature_columns], train_target)
    predictions = model.predict(valid_frame[feature_columns])
    metadata = {
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "text_columns": text_columns,
    }
    return model, predictions, metadata


def evaluate_candidates_with_cv(
    frame: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    schema: dict,
    candidates: list[ModelCandidate],
    cv_folds: int,
    history_folds: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, dict]]:
    fold_count = safe_group_fold_count(groups.nunique(), cv_folds)
    outer_splitter = StratifiedGroupKFold(n_splits=fold_count, shuffle=True, random_state=RANDOM_STATE)
    stratify_labels = build_stratify_labels(frame)

    oof_predictions: dict[str, np.ndarray] = {
        candidate.name: np.zeros(len(frame), dtype=float) for candidate in candidates
    }
    candidate_metrics: dict[str, list[dict]] = {candidate.name: [] for candidate in candidates}
    candidate_metadata: dict[str, dict] = {candidate.name: {"best_iterations": []} for candidate in candidates}

    for fold_number, (train_idx, valid_idx) in enumerate(outer_splitter.split(frame, stratify_labels, groups), start=1):
        print(f"Starting CV fold {fold_number}/{fold_count}...", flush=True)
        fold_train_frame = frame.iloc[train_idx].reset_index(drop=True)
        fold_valid_frame = frame.iloc[valid_idx].reset_index(drop=True)
        fold_train_target = target.iloc[train_idx].reset_index(drop=True)
        fold_valid_target = target.iloc[valid_idx].reset_index(drop=True)
        fold_train_groups = groups.iloc[train_idx].reset_index(drop=True)

        train_history, history_maps = build_cross_fitted_history_features(
            fold_train_frame,
            fold_train_target,
            fold_train_groups,
            history_folds,
            RANDOM_STATE + fold_number,
        )
        valid_history = transform_history_features(fold_valid_frame, history_maps).reset_index(drop=True)

        fold_train_model_frame = pd.concat([fold_train_frame.reset_index(drop=True), train_history], axis=1)
        fold_valid_model_frame = pd.concat([fold_valid_frame.reset_index(drop=True), valid_history], axis=1)

        for candidate in candidates:
            print(f"  Training {candidate.name}", flush=True)
            numeric_columns, categorical_columns, text_columns = get_model_columns(
                schema,
                fold_train_model_frame,
                candidate.use_text,
                candidate.use_popularity,
            )

            if candidate.family == "catboost":
                _, fold_predictions, metadata = train_catboost_candidate(
                    fold_train_model_frame,
                    fold_train_target,
                    fold_valid_model_frame,
                    fold_valid_target,
                    numeric_columns,
                    categorical_columns,
                    text_columns,
                    candidate,
                )
                candidate_metadata[candidate.name]["best_iterations"].append(metadata["best_iteration"])
            else:
                _, fold_predictions, metadata = train_sklearn_candidate(
                    fold_train_model_frame,
                    fold_train_target,
                    fold_valid_model_frame,
                    numeric_columns,
                    categorical_columns,
                    text_columns,
                    candidate,
                )

            oof_predictions[candidate.name][valid_idx] = fold_predictions
            fold_metrics = evaluate_predictions(fold_valid_target, fold_predictions)
            fold_metrics["fold"] = fold_number
            candidate_metrics[candidate.name].append(fold_metrics)
            candidate_metadata[candidate.name]["feature_columns"] = metadata["feature_columns"]
            candidate_metadata[candidate.name]["numeric_columns"] = metadata["numeric_columns"]
            candidate_metadata[candidate.name]["categorical_columns"] = metadata["categorical_columns"]
            candidate_metadata[candidate.name]["text_columns"] = metadata["text_columns"]

    comparison_rows: list[dict[str, float | str]] = []
    for candidate in candidates:
        metrics_frame = pd.DataFrame(candidate_metrics[candidate.name])
        comparison_rows.append(
            {
                "model_name": candidate.name,
                "family": candidate.family,
                "use_text": candidate.use_text,
                "use_popularity": candidate.use_popularity,
                "cv_rmse_mean": float(metrics_frame["rmse"].mean()),
                "cv_rmse_std": float(metrics_frame["rmse"].std(ddof=0)),
                "cv_mae_mean": float(metrics_frame["mae"].mean()),
                "cv_r2_mean": float(metrics_frame["r2"].mean()),
            }
        )

    comparison_frame = pd.DataFrame(comparison_rows).sort_values("cv_rmse_mean").reset_index(drop=True)
    return comparison_frame, oof_predictions, candidate_metadata


def choose_ensemble(comparison_frame: pd.DataFrame, oof_predictions: dict[str, np.ndarray], target: pd.Series) -> tuple[dict, np.ndarray]:
    top_models = comparison_frame.head(3)["model_name"].tolist()
    top_scores = comparison_frame.head(3)["cv_rmse_mean"].tolist()
    weights = np.array([1.0 / score for score in top_scores], dtype=float)
    weights = weights / weights.sum()

    ensemble_predictions = np.zeros(len(target), dtype=float)
    for model_name, weight in zip(top_models, weights):
        ensemble_predictions += oof_predictions[model_name] * weight

    ensemble_metrics = evaluate_predictions(target, ensemble_predictions)
    ensemble_info = {
        "model_name": "weighted_top3_ensemble",
        "members": top_models,
        "weights": {model_name: float(weight) for model_name, weight in zip(top_models, weights)},
        "cv_rmse_mean": ensemble_metrics["rmse"],
        "cv_mae_mean": ensemble_metrics["mae"],
        "cv_r2_mean": ensemble_metrics["r2"],
    }
    return ensemble_info, ensemble_predictions


def build_final_training_frame(
    frame: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    history_folds: int,
) -> tuple[pd.DataFrame, dict]:
    history_frame, history_maps = build_cross_fitted_history_features(
        frame.reset_index(drop=True),
        target.reset_index(drop=True),
        groups.reset_index(drop=True),
        history_folds,
        RANDOM_STATE,
    )
    final_frame = pd.concat([frame.reset_index(drop=True), history_frame.reset_index(drop=True)], axis=1)
    return final_frame, history_maps


def fit_final_candidate(
    candidate: ModelCandidate,
    train_frame: pd.DataFrame,
    train_target: pd.Series,
    test_frame: pd.DataFrame,
    schema: dict,
    candidate_metadata: dict,
) -> tuple[object, np.ndarray, pd.DataFrame]:
    numeric_columns, categorical_columns, text_columns = get_model_columns(
        schema,
        train_frame,
        candidate.use_text,
        candidate.use_popularity,
    )

    if candidate.family == "catboost":
        feature_columns = numeric_columns + categorical_columns + text_columns
        cat_train = train_frame[feature_columns].copy()
        cat_test = test_frame[feature_columns].copy()

        for column in categorical_columns + text_columns:
            cat_train[column] = cat_train[column].fillna("missing").astype(str)
            cat_test[column] = cat_test[column].fillna("missing").astype(str)

        train_pool = Pool(
            cat_train,
            train_target,
            feature_names=feature_columns,
            cat_features=categorical_columns,
            text_features=text_columns,
        )
        test_pool = Pool(
            cat_test,
            feature_names=feature_columns,
            cat_features=categorical_columns,
            text_features=text_columns,
        )

        params = dict(candidate.catboost_params)
        best_iterations = candidate_metadata.get("best_iterations", [])
        if best_iterations:
            params["iterations"] = int(round(float(np.mean(best_iterations))))
        model = CatBoostRegressor(**params)
        model.fit(train_pool, verbose=False)
        predictions = model.predict(test_pool)
        importance_frame = model.get_feature_importance(prettified=True).rename(
            columns={"Feature Id": "feature_name", "Importances": "importance"}
        )
        return model, predictions, importance_frame

    if candidate.family == "linear":
        preprocessor = build_linear_preprocessor(numeric_columns, categorical_columns, text_columns, candidate.use_text)
    else:
        preprocessor = build_preprocessor(numeric_columns, categorical_columns, text_columns, candidate.use_text)

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", clone(candidate.estimator)),
        ]
    )
    feature_columns = numeric_columns + categorical_columns + text_columns
    model.fit(train_frame[feature_columns], train_target)
    predictions = model.predict(test_frame[feature_columns])
    importance_frame = extract_pipeline_importance(model)
    return model, predictions, importance_frame


def extract_pipeline_importance(model: Pipeline) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]

    if hasattr(preprocessor, "get_feature_names_out"):
        feature_names = preprocessor.get_feature_names_out()
    else:
        return pd.DataFrame(columns=["feature_name", "importance"])

    if hasattr(estimator, "feature_importances_"):
        importance_values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        importance_values = np.abs(np.asarray(estimator.coef_, dtype=float).ravel())
    else:
        return pd.DataFrame(columns=["feature_name", "importance"])

    importance_frame = pd.DataFrame({"feature_name": feature_names, "importance": importance_values})
    importance_frame = importance_frame.sort_values("importance", ascending=False).reset_index(drop=True)
    return importance_frame


def save_outputs(
    model_dir: Path,
    comparison_frame: pd.DataFrame,
    best_summary: dict,
    metrics: dict,
    prediction_frame: pd.DataFrame,
    error_examples: pd.DataFrame,
    importance_frame: pd.DataFrame,
    saved_model_paths: list[dict[str, str]],
    training_config: dict,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    comparison_frame.to_csv(model_dir / "model_comparison.csv", index=False)
    prediction_frame.to_csv(model_dir / "test_predictions.csv", index=False)
    error_examples.to_csv(model_dir / "prediction_error_examples.csv", index=False)
    importance_frame.head(100).to_csv(model_dir / "feature_importance.csv", index=False)
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    (model_dir / "best_model_summary.json").write_text(json.dumps(best_summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    (model_dir / "training_config.json").write_text(json.dumps(training_config, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    (model_dir / "model_manifest.json").write_text(json.dumps(saved_model_paths, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    schema = load_schema(args.schema)
    train_df = pd.read_csv(args.train, low_memory=False)
    test_df = pd.read_csv(args.test, low_memory=False)

    train_target = train_df[schema["target_column"]].astype(float)
    test_target = test_df[schema["target_column"]].astype(float)
    train_groups = train_df["movie_id"].astype(str)

    base_train_frame = build_feature_frame(train_df)
    base_test_frame = build_feature_frame(test_df)

    candidates, skipped_models = build_candidate_list()
    comparison_frame, oof_predictions, candidate_metadata = evaluate_candidates_with_cv(
        base_train_frame,
        train_target,
        train_groups,
        schema,
        candidates,
        args.cv_folds,
        args.history_folds,
    )

    ensemble_info, _ = choose_ensemble(comparison_frame, oof_predictions, train_target)
    best_individual_row = comparison_frame.iloc[0].to_dict()

    best_summary: dict
    if ensemble_info["cv_rmse_mean"] < best_individual_row["cv_rmse_mean"]:
        best_summary = {
            "selection_type": "ensemble",
            "model_name": ensemble_info["model_name"],
            "members": ensemble_info["members"],
            "weights": ensemble_info["weights"],
            "cv_rmse": ensemble_info["cv_rmse_mean"],
            "cv_mae": ensemble_info["cv_mae_mean"],
            "cv_r2": ensemble_info["cv_r2_mean"],
        }
    else:
        best_summary = {
            "selection_type": "single_model",
            "model_name": best_individual_row["model_name"],
            "cv_rmse": float(best_individual_row["cv_rmse_mean"]),
            "cv_mae": float(best_individual_row["cv_mae_mean"]),
            "cv_r2": float(best_individual_row["cv_r2_mean"]),
        }

    final_train_frame, history_maps = build_final_training_frame(
        base_train_frame,
        train_target,
        train_groups,
        args.history_folds,
    )
    final_test_history = transform_history_features(base_test_frame, history_maps).reset_index(drop=True)
    final_test_frame = pd.concat([base_test_frame.reset_index(drop=True), final_test_history], axis=1)

    model_dir = args.model_dir
    model_dir.mkdir(parents=True, exist_ok=True)

    saved_model_paths: list[dict[str, str]] = []
    final_predictions_by_model: dict[str, np.ndarray] = {}
    feature_importance_frame = pd.DataFrame(columns=["feature_name", "importance"])

    candidates_by_name = {candidate.name: candidate for candidate in candidates}

    models_to_fit: list[str]
    if best_summary["selection_type"] == "ensemble":
        models_to_fit = list(best_summary["members"])
    else:
        models_to_fit = [best_summary["model_name"]]

    for model_name in models_to_fit:
        candidate = candidates_by_name[model_name]
        model, predictions, importance_frame = fit_final_candidate(
            candidate,
            final_train_frame,
            train_target,
            final_test_frame,
            schema,
            candidate_metadata[model_name],
        )
        final_predictions_by_model[model_name] = predictions

        if feature_importance_frame.empty:
            feature_importance_frame = importance_frame.copy()

        if candidate.family == "catboost":
            model_path = model_dir / f"{model_name}.cbm"
            model.save_model(model_path)
        else:
            model_path = model_dir / f"{model_name}.joblib"
            joblib.dump(model, model_path)

        saved_model_paths.append({"model_name": model_name, "path": str(model_path)})

    if best_summary["selection_type"] == "ensemble":
        final_predictions = np.zeros(len(final_test_frame), dtype=float)
        for model_name, weight in best_summary["weights"].items():
            final_predictions += final_predictions_by_model[model_name] * float(weight)
    else:
        final_predictions = final_predictions_by_model[best_summary["model_name"]]

    final_metrics = evaluate_predictions(test_target, final_predictions)
    final_metrics["test_rows"] = int(len(test_df))

    prediction_frame = test_df[["movie_id", "title", "language", "primary_genre", "imdb_rating"]].copy()
    prediction_frame["predicted_imdb_rating"] = final_predictions
    prediction_frame["error"] = prediction_frame["predicted_imdb_rating"] - prediction_frame["imdb_rating"]
    prediction_frame["abs_error"] = prediction_frame["error"].abs()
    prediction_frame = prediction_frame.sort_values("movie_id").reset_index(drop=True)

    error_examples = prediction_frame.sort_values("abs_error", ascending=False).head(ERROR_EXAMPLES_COUNT).reset_index(drop=True)

    metrics = {
        "final_test_metrics": final_metrics,
        "best_model": best_summary,
        "best_individual_cv_model": {
            "model_name": best_individual_row["model_name"],
            "cv_rmse_mean": float(best_individual_row["cv_rmse_mean"]),
            "cv_mae_mean": float(best_individual_row["cv_mae_mean"]),
            "cv_r2_mean": float(best_individual_row["cv_r2_mean"]),
        },
        "ensemble_cv_metrics": ensemble_info,
        "skipped_models": skipped_models,
    }

    training_config = {
        "train_file": str(args.train),
        "test_file": str(args.test),
        "schema_file": str(args.schema),
        "cv_folds": args.cv_folds,
        "history_folds": args.history_folds,
        "random_state": RANDOM_STATE,
        "candidate_models": [candidate.name for candidate in candidates],
        "saved_model_paths": saved_model_paths,
    }

    if best_summary["selection_type"] == "ensemble":
        joblib.dump(
            {
                "selection_type": "ensemble",
                "weights": best_summary["weights"],
                "member_predictions_order": list(best_summary["weights"].keys()),
                "saved_model_paths": saved_model_paths,
            },
            model_dir / "ensemble_manifest.joblib",
        )

    save_outputs(
        model_dir,
        comparison_frame,
        best_summary,
        metrics,
        prediction_frame,
        error_examples,
        feature_importance_frame,
        saved_model_paths,
        training_config,
    )

    print("Cross-validation model ranking:")
    print(comparison_frame.to_string(index=False))
    print()
    print("Best model selection:")
    print(json.dumps(best_summary, indent=2, ensure_ascii=True))
    print()
    print("Final test metrics:")
    print(f"RMSE: {final_metrics['rmse']:.4f}")
    print(f"MAE:  {final_metrics['mae']:.4f}")
    print(f"R2:   {final_metrics['r2']:.4f}")
    print(f"Rows: {final_metrics['test_rows']}")


if __name__ == "__main__":
    main()
