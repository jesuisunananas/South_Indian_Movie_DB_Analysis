# South Indian Movie IMDb Predictor

This project turns a broad Indian movie dataset into a South Indian movie modeling pipeline for predicting IMDb ratings from pre-release-style features such as language, genre, runtime, cast, and director.

## Project Layout

```text
data/
  raw/
    source/       original source CSV
    imdb/         IMDb bulk reference files
    wikipedia/    cached summary enrichment results
  interim/        step-by-step cleaned datasets
  final/          model-ready datasets and train/test splits

models/
  imdb_score_catboost/           current all-movies CatBoost ensemble
  imdb_score_catboost_popular/   popular-feature-film CatBoost ensemble
  imdb_score_best/               new grouped-CV best model output

src/
  data_prep/      dataset cleaning and feature engineering
  modeling/       train/test split and model training
```

## Main Files

- Raw source: [data/raw/source/indian_movies_master.csv](/Users/abinghambianco/Developer/south-ind-pres/data/raw/source/indian_movies_master.csv:1)
- Default final dataset: [data/final/movie_model_dataset.csv](/Users/abinghambianco/Developer/south-ind-pres/data/final/movie_model_dataset.csv:1)
- Default schema: [data/final/movie_model_dataset_schema.json](/Users/abinghambianco/Developer/south-ind-pres/data/final/movie_model_dataset_schema.json:1)
- Default train split: [data/final/movie_model_train.csv](/Users/abinghambianco/Developer/south-ind-pres/data/final/movie_model_train.csv:1)
- Default test split: [data/final/movie_model_test.csv](/Users/abinghambianco/Developer/south-ind-pres/data/final/movie_model_test.csv:1)

## Pipeline Scripts

1. [01_filter_south_indian_movies.py](/Users/abinghambianco/Developer/south-ind-pres/src/data_prep/01_filter_south_indian_movies.py:1)
2. [02_add_imdb_cast.py](/Users/abinghambianco/Developer/south-ind-pres/src/data_prep/02_add_imdb_cast.py:1)
3. [03_add_wikipedia_summaries.py](/Users/abinghambianco/Developer/south-ind-pres/src/data_prep/03_add_wikipedia_summaries.py:1)
4. [04_build_model_dataset.py](/Users/abinghambianco/Developer/south-ind-pres/src/data_prep/04_build_model_dataset.py:1)
5. [05_split_dataset.py](/Users/abinghambianco/Developer/south-ind-pres/src/modeling/05_split_dataset.py:1)
6. [06_train_imdb_model.py](/Users/abinghambianco/Developer/south-ind-pres/src/modeling/06_train_imdb_model.py:1)

## Recommended Workflows

### 1. Broad all-movies pipeline

Use this if you want the full South Indian dataset.

```bash
python3 src/data_prep/04_build_model_dataset.py
python3 src/modeling/05_split_dataset.py
python3 src/modeling/06_train_imdb_model.py
```

Latest saved metrics:
- Model dir: [models/imdb_score_best](/Users/abinghambianco/Developer/south-ind-pres/models/imdb_score_best)
- Split style: grouped by `movie_id` with zero overlap between train and test
- `RMSE`: `1.0144`
- `MAE`: `0.7695`
- `R²`: `0.4734`
- Test rows: `1982`

### 2. Honest grouped evaluation

Grouped evaluation is now the default whenever `movie_id` is available.

```bash
python3 src/data_prep/04_build_model_dataset.py
python3 src/modeling/05_split_dataset.py
python3 src/modeling/06_train_imdb_model.py
```

Why this matters:
- The raw South Indian dataset contains duplicate `movie_id` rows across languages.
- A plain random split can place one language version of the same movie in train and another in test.
- Grouping by `movie_id` gives a more honest estimate of real-world performance.
- The new split metadata records the train/test `movie_id` overlap, which should stay at `0`.

### 3. Popular feature-film subset

Use this if your project is specifically about making a popular commercial South Indian movie rather than predicting every obscure or edge-case title.

```bash
python3 src/data_prep/04_build_model_dataset.py \
  --min-votes 50 \
  --min-runtime 90 \
  --dedupe-by-movie-id \
  --output data/final/movie_model_dataset_popular.csv \
  --schema-output data/final/movie_model_dataset_popular_schema.json

python3 src/modeling/05_split_dataset.py \
  --input data/final/movie_model_dataset_popular.csv \
  --train-output data/final/movie_model_popular_train.csv \
  --test-output data/final/movie_model_popular_test.csv \
  --meta-output data/final/movie_model_popular_split.json

python3 src/modeling/06_train_imdb_model.py \
  --train data/final/movie_model_popular_train.csv \
  --test data/final/movie_model_popular_test.csv \
  --schema data/final/movie_model_dataset_popular_schema.json \
  --model-dir models/imdb_score_catboost_popular \
  --cv-folds 3 \
  --history-folds 3
```

Latest saved metrics:
- Model dir: [models/imdb_score_catboost_popular](/Users/abinghambianco/Developer/south-ind-pres/models/imdb_score_catboost_popular)
- `RMSE`: `1.0994`
- `MAE`: `0.8617`
- `R²`: `0.3453`

## Current Modeling Notes

- The final dataset now keeps raw row-level features and leaves imputation and leakage-sensitive feature creation to the training step.
- The training script compares multiple model families: CatBoost, ExtraTrees, Ridge, and ElasticNet.
- Actor and director history features are built inside the training folds only, so they can use past rating patterns without leaking validation or test information.
- The best saved model in the latest run is `catboost_with_popularity`.
- `vote_count` is now available as an optional post-release popularity signal. It improves score estimation, but it is not appropriate for a strict pre-release forecasting setup.
- Summary text still is not used because the cached Wikipedia enrichment currently has no real coverage.

## Saved Diagnostics

The new trainer writes:

- [model_comparison.csv](/Users/abinghambianco/Developer/south-ind-pres/models/imdb_score_best/model_comparison.csv)
- [feature_importance.csv](/Users/abinghambianco/Developer/south-ind-pres/models/imdb_score_best/feature_importance.csv)
- [prediction_error_examples.csv](/Users/abinghambianco/Developer/south-ind-pres/models/imdb_score_best/prediction_error_examples.csv)
- [test_predictions.csv](/Users/abinghambianco/Developer/south-ind-pres/models/imdb_score_best/test_predictions.csv)
- [metrics.json](/Users/abinghambianco/Developer/south-ind-pres/models/imdb_score_best/metrics.json)

## Best Next Improvements

- Add reliable plot/story text features at scale
- Add writer, production-company, and country features if a richer source dataset becomes available
- Explore a calibrated popularity-free model path for strict pre-release forecasting
- Optionally install LightGBM and XGBoost and add them back into the benchmark set
