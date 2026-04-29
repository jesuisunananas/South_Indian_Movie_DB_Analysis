#!/usr/bin/env python3

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_CSV = PROJECT_ROOT / "data/final/movie_model_dataset.csv"
TRAIN_CSV = PROJECT_ROOT / "data/final/movie_model_train.csv"
TEST_CSV = PROJECT_ROOT / "data/final/movie_model_test.csv"
SPLIT_META_JSON = PROJECT_ROOT / "data/final/movie_model_dataset_split.json"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create train/test splits for the movie model dataset.")
    parser.add_argument("--input", type=Path, default=INPUT_CSV, help=f"Input CSV path. Default: {INPUT_CSV}")
    parser.add_argument("--train-output", type=Path, default=TRAIN_CSV, help=f"Train CSV path. Default: {TRAIN_CSV}")
    parser.add_argument("--test-output", type=Path, default=TEST_CSV, help=f"Test CSV path. Default: {TEST_CSV}")
    parser.add_argument("--meta-output", type=Path, default=SPLIT_META_JSON, help=f"Split metadata JSON path. Default: {SPLIT_META_JSON}")
    parser.add_argument("--test-size", type=float, default=TEST_SIZE, help=f"Test fraction. Default: {TEST_SIZE}")
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE, help=f"Random seed. Default: {RANDOM_STATE}")
    parser.add_argument(
        "--group-by-movie-id",
        action="store_true",
        help="Retained for backward compatibility. Grouping is now the default when movie_id is present.",
    )
    parser.add_argument(
        "--disable-grouping",
        action="store_true",
        help="Use a regular stratified row split instead of grouping by movie_id.",
    )
    return parser.parse_args()


def build_stratify_labels(frame: pd.DataFrame) -> pd.Series:
    rating_bucket = (frame["imdb_rating"].astype(float) * 2).round().astype(int).astype(str)
    labels = frame["language"].astype(str) + "__" + rating_bucket
    counts = labels.value_counts()
    if counts.min() < 5:
        return frame["language"].astype(str)
    return labels


def grouped_train_test_split(
    frame: pd.DataFrame,
    stratify_labels: pd.Series,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_count = round(1.0 / test_size)
    if split_count < 2:
        split_count = 5

    splitter = StratifiedGroupKFold(n_splits=split_count, shuffle=True, random_state=random_state)
    groups = frame["movie_id"].astype(str)

    for train_idx, test_idx in splitter.split(frame, stratify_labels, groups):
        train_df = frame.iloc[train_idx].copy()
        test_df = frame.iloc[test_idx].copy()
        return train_df, test_df

    raise RuntimeError("Grouped split could not be created.")


def write_outputs(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    stratify_labels: pd.Series,
    input_csv: Path,
    train_csv: Path,
    test_csv: Path,
    meta_json: Path,
    test_size: float,
    random_state: int,
    group_by_movie_id: bool,
) -> None:
    train_csv.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    train_movie_ids = set(train_df["movie_id"].astype(str)) if "movie_id" in train_df.columns else set()
    test_movie_ids = set(test_df["movie_id"].astype(str)) if "movie_id" in test_df.columns else set()

    split_meta = {
        "input_file": str(input_csv),
        "train_file": str(train_csv),
        "test_file": str(test_csv),
        "test_size": test_size,
        "random_state": random_state,
        "group_by_movie_id": group_by_movie_id,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_unique_movie_ids": int(train_df["movie_id"].nunique()) if "movie_id" in train_df.columns else None,
        "test_unique_movie_ids": int(test_df["movie_id"].nunique()) if "movie_id" in test_df.columns else None,
        "movie_id_overlap_between_splits": int(len(train_movie_ids & test_movie_ids)),
        "stratify_label_top_counts": Counter(stratify_labels).most_common(20),
    }
    meta_json.write_text(json.dumps(split_meta, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.input, low_memory=False)
    stratify_labels = build_stratify_labels(frame)
    use_grouping = "movie_id" in frame.columns and not args.disable_grouping

    if use_grouping:
        train_df, test_df = grouped_train_test_split(
            frame,
            stratify_labels,
            args.test_size,
            args.random_state,
        )
    else:
        train_df, test_df = train_test_split(
            frame,
            test_size=args.test_size,
            random_state=args.random_state,
            stratify=stratify_labels,
        )

    train_df = train_df.sort_values("movie_id").reset_index(drop=True)
    test_df = test_df.sort_values("movie_id").reset_index(drop=True)
    write_outputs(
        train_df,
        test_df,
        stratify_labels,
        args.input,
        args.train_output,
        args.test_output,
        args.meta_output,
        args.test_size,
        args.random_state,
        use_grouping,
    )

    print(f"Input file: {args.input}")
    print(f"Train file: {args.train_output}")
    print(f"Test file: {args.test_output}")
    print(f"Train rows: {len(train_df)}")
    print(f"Test rows: {len(test_df)}")
    if "movie_id" in frame.columns:
        print(f"Grouped by movie_id: {use_grouping}")
        print(f"Movie_id overlap between splits: {len(set(train_df['movie_id']) & set(test_df['movie_id']))}")


if __name__ == "__main__":
    main()
