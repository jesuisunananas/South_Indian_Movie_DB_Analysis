#!/usr/bin/env python3

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_CSV = PROJECT_ROOT / "data/interim/04_south_indian_movies_with_summaries.csv"
OUTPUT_CSV = PROJECT_ROOT / "data/final/movie_model_dataset.csv"
SCHEMA_JSON = PROJECT_ROOT / "data/final/movie_model_dataset_schema.json"
MAX_ACTORS = 5
MAX_DIRECTORS = 2
AUDIT_COLUMNS = [
    "title",
    "genre_raw",
    "top_actor_ids",
    "top_actors",
    "source_year_raw",
    "source_runtime_raw",
    "summary_query",
    "wiki_page_title",
    "wiki_page_key",
    "wiki_description",
    "summary_text",
    "summary_terms",
    "summary_error",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a model-ready movie dataset.")
    parser.add_argument("--input", type=Path, default=INPUT_CSV, help=f"Input CSV path. Default: {INPUT_CSV}")
    parser.add_argument("--output", type=Path, default=OUTPUT_CSV, help=f"Output CSV path. Default: {OUTPUT_CSV}")
    parser.add_argument(
        "--schema-output",
        type=Path,
        default=SCHEMA_JSON,
        help=f"Schema JSON path. Default: {SCHEMA_JSON}",
    )
    parser.add_argument("--min-votes", type=int, default=0, help="Optional minimum vote_count filter.")
    parser.add_argument("--min-runtime", type=int, default=0, help="Optional minimum runtime_minutes filter.")
    parser.add_argument(
        "--dedupe-by-movie-id",
        action="store_true",
        help="Collapse duplicated movie_id rows into one representative row.",
    )
    parser.add_argument(
        "--include-series-like",
        action="store_true",
        help="Keep rows whose source year suggests a multi-year TV/serial entry.",
    )
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip())


def normalize_category(value: str, fallback: str) -> str:
    cleaned = normalize_whitespace(value).lower().replace("&", " and ")
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or fallback


def normalize_text_for_model(value: str) -> str:
    cleaned = normalize_whitespace(value).lower()
    cleaned = cleaned.replace("&", " and ")
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def parse_json_list(raw_json: str) -> list[str]:
    cleaned = normalize_whitespace(raw_json)
    if not cleaned or cleaned.lower() == "nan":
        return []
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed if normalize_whitespace(str(item))]


def clean_person_list(raw_json: str, fallback_prefix: str, max_items: int) -> list[str]:
    people = parse_json_list(raw_json)
    cleaned_people: list[str] = []
    for person in people:
        person_name = normalize_whitespace(person)
        if person_name:
            cleaned_people.append(normalize_category(person_name, f"{fallback_prefix}_unknown"))

    while len(cleaned_people) < max_items:
        cleaned_people.append(f"{fallback_prefix}_unknown")
    return cleaned_people[:max_items]


def parse_genres(raw_genre: str) -> list[str]:
    genres: list[str] = []
    for genre in raw_genre.split(","):
        normalized = normalize_category(genre, "")
        if normalized and normalized != "-":
            genres.append(normalized)
    return genres


def parse_runtime(value: str) -> int | None:
    cleaned = normalize_whitespace(value)
    if not cleaned:
        return None
    return int(float(cleaned))


def parse_vote_count(value: str) -> int | None:
    cleaned = normalize_whitespace(value)
    if not cleaned:
        return None
    return int(float(cleaned))


def parse_year(value: str) -> int:
    return int(float(normalize_whitespace(value)))


def parse_flag(value: str, default: int = 0) -> int:
    cleaned = normalize_whitespace(value).lower()
    if not cleaned:
        return default
    if cleaned in {"1", "true", "yes"}:
        return 1
    if cleaned in {"0", "false", "no"}:
        return 0
    try:
        return int(float(cleaned))
    except ValueError:
        pass
    return default


def runtime_bucket_from_value(runtime_minutes: int | None) -> str:
    if runtime_minutes is None:
        return "unknown_runtime"
    if runtime_minutes < 90:
        return "short"
    if runtime_minutes < 120:
        return "standard"
    if runtime_minutes < 150:
        return "long"
    return "epic"


def vote_bucket_from_value(vote_count: int | None) -> str:
    if vote_count is None or vote_count <= 0:
        return "no_votes"
    if vote_count < 50:
        return "very_low_votes"
    if vote_count < 200:
        return "low_votes"
    if vote_count < 1000:
        return "mid_votes"
    if vote_count < 5000:
        return "high_votes"
    return "breakout_votes"


def release_period_from_year(year: int) -> str:
    period_start = (year // 5) * 5
    period_end = period_start + 4
    return f"{period_start}_{period_end}"


def attach_director_names(rows: list[dict[str, str]]) -> None:
    for row in rows:
        row["director_name_1"] = normalize_whitespace(row.get("director_1", ""))
        row["director_name_2"] = normalize_whitespace(row.get("director_2", ""))


def build_rows_with_directors(source_rows: list[dict[str, str]], director_lookup: dict[str, list[str]]) -> list[dict[str, str]]:
    rows_with_directors: list[dict[str, str]] = []
    for row in source_rows:
        directors = director_lookup.get(row["movie_id"], [])
        row_copy = dict(row)
        row_copy["director_1"] = directors[0] if len(directors) > 0 else ""
        row_copy["director_2"] = directors[1] if len(directors) > 1 else ""
        rows_with_directors.append(row_copy)
    return rows_with_directors


def load_director_lookup(rows: list[dict[str, str]]) -> dict[str, list[str]]:
    from gzip import open as gzip_open

    crew_tsv_gz = PROJECT_ROOT / "data/raw/imdb/title.crew.tsv.gz"
    names_tsv_gz = PROJECT_ROOT / "data/raw/imdb/name.basics.tsv.gz"

    title_ids = {row["movie_id"] for row in rows}
    director_ids_by_title: dict[str, list[str]] = {}
    needed_name_ids: set[str] = set()

    with gzip_open(crew_tsv_gz, "rt", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for record in reader:
            title_id = record["tconst"]
            if title_id not in title_ids:
                continue

            raw_directors = normalize_whitespace(record["directors"])
            if not raw_directors or raw_directors == r"\N":
                director_ids_by_title[title_id] = []
                continue

            director_ids = [director_id for director_id in raw_directors.split(",") if director_id][:MAX_DIRECTORS]
            director_ids_by_title[title_id] = director_ids
            needed_name_ids.update(director_ids)

    name_lookup: dict[str, str] = {}
    with gzip_open(names_tsv_gz, "rt", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for record in reader:
            name_id = record["nconst"]
            if name_id in needed_name_ids:
                name_lookup[name_id] = record["primaryName"]

    return {
        title_id: [name_lookup[director_id] for director_id in director_ids if director_id in name_lookup]
        for title_id, director_ids in director_ids_by_title.items()
    }


def prepare_source_rows(
    rows: list[dict[str, str]],
    min_votes: int,
    min_runtime: int,
    dedupe_by_movie_id: bool,
    include_series_like: bool,
) -> list[dict[str, str]]:
    filtered_rows: list[dict[str, str]] = []
    for row in rows:
        vote_count = parse_vote_count(row.get("vote_count", ""))
        runtime_minutes = parse_runtime(row.get("runtime_minutes", ""))
        source_year_is_range = parse_flag(row.get("source_year_is_range", "0"))

        if vote_count is not None and vote_count < min_votes:
            continue
        if min_runtime > 0 and (runtime_minutes is None or runtime_minutes < min_runtime):
            continue
        if source_year_is_range and not include_series_like:
            continue

        filtered_rows.append(dict(row))

    if not dedupe_by_movie_id:
        for row in filtered_rows:
            row["language_variant_count_source"] = "1"
            row["language_signature_source"] = normalize_category(row["language"], "unknown_language")
        return filtered_rows

    grouped_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in filtered_rows:
        grouped_rows[row["movie_id"]].append(row)

    collapsed_rows: list[dict[str, str]] = []
    for movie_id, group in grouped_rows.items():
        group = sorted(
            group,
            key=lambda item: (
                -(parse_vote_count(item.get("vote_count", "")) or 0),
                normalize_category(item.get("language", ""), "unknown_language"),
            ),
        )
        representative = dict(group[0])
        languages = sorted(
            {
                normalize_category(item.get("language", ""), "unknown_language")
                for item in group
            }
        )
        representative["language_variant_count_source"] = str(len(languages))
        representative["language_signature_source"] = "__".join(languages)
        collapsed_rows.append(representative)

    return collapsed_rows


def build_feature_rows(rows: list[dict[str, str]]) -> list[dict[str, str | int | float]]:
    director_lookup = load_director_lookup(rows)
    rows = build_rows_with_directors(rows, director_lookup)
    attach_director_names(rows)

    feature_rows: list[dict[str, str | int | float]] = []
    for row in rows:
        language = normalize_category(row["language"], "unknown_language")
        genres = parse_genres(row["genre"])
        primary_genre = genres[0] if len(genres) > 0 else "unknown_genre"
        secondary_genre = genres[1] if len(genres) > 1 else "unknown_genre"
        tertiary_genre = genres[2] if len(genres) > 2 else "unknown_genre"
        genre_signature = "__".join(sorted(genres)) if genres else "unknown_genre"

        year = parse_year(row["year"])
        release_decade_start = (year // 10) * 10
        release_decade = f"{release_decade_start}s"
        release_period = release_period_from_year(year)

        runtime_minutes = parse_runtime(row.get("runtime_minutes", ""))
        runtime_missing = int(runtime_minutes is None)
        runtime_bucket = runtime_bucket_from_value(runtime_minutes)

        vote_count = parse_vote_count(row.get("vote_count", ""))
        vote_count_missing = int(vote_count is None)
        if vote_count is None:
            vote_count = 0
        vote_bucket = vote_bucket_from_value(vote_count)

        actors = clean_person_list(row["top_actors"], "actor", MAX_ACTORS)
        directors = [
            normalize_category(row.get("director_name_1", ""), "director_unknown"),
            normalize_category(row.get("director_name_2", ""), "director_unknown"),
        ]

        actor_count = sum(1 for actor in actors if actor != "actor_unknown")
        director_count = sum(1 for director in directors if director != "director_unknown")

        raw_summary_terms = parse_json_list(row.get("summary_terms", "[]"))
        summary_terms_normalized = [normalize_text_for_model(term) for term in raw_summary_terms]
        summary_terms_normalized = [term for term in summary_terms_normalized if term]
        summary_terms_text = " ".join(summary_terms_normalized)
        wiki_description = normalize_whitespace(row.get("wiki_description", ""))
        wiki_description_text = normalize_text_for_model(wiki_description)
        summary_text = normalize_whitespace(row.get("summary_text", ""))
        summary_text_model = normalize_text_for_model(summary_text)
        story_text = " ".join(
            part
            for part in [summary_text_model, summary_terms_text, wiki_description_text]
            if part
        ).strip()

        title_text = normalize_text_for_model(row.get("title", ""))
        genres_text = " ".join(genres)
        actors_text = " ".join(actor for actor in actors if actor != "actor_unknown")
        directors_text = " ".join(director for director in directors if director != "director_unknown")
        people_text_parts = [actors_text, directors_text]
        people_text = " ".join(part for part in people_text_parts if part).strip()

        feature_rows.append(
            {
                "movie_id": row["movie_id"],
                "title": normalize_whitespace(row.get("title", "")),
                "imdb_rating": float(row["imdb_rating"]),
                "genre_raw": normalize_whitespace(row.get("genre", "")),
                "top_actor_ids": row.get("top_actor_ids", "[]"),
                "top_actors": row.get("top_actors", "[]"),
                "language": language,
                "language_variant_count": int(row.get("language_variant_count_source", "1")),
                "language_signature": normalize_category(row.get("language_signature_source", language), language),
                "year": year,
                "release_decade": release_decade,
                "release_period": release_period,
                "source_year_raw": normalize_whitespace(row.get("source_year_raw", "")),
                "source_year_is_range": parse_flag(row.get("source_year_is_range", "0")),
                "source_runtime_raw": normalize_whitespace(row.get("source_runtime_raw", "")),
                "runtime_minutes": runtime_minutes if runtime_minutes is not None else "",
                "runtime_missing": runtime_missing,
                "runtime_bucket": runtime_bucket,
                "vote_count": vote_count,
                "vote_count_missing": vote_count_missing,
                "vote_bucket": vote_bucket,
                "genre_count": len(genres),
                "has_multiple_genres": int(len(genres) > 1),
                "primary_genre": primary_genre,
                "secondary_genre": secondary_genre,
                "tertiary_genre": tertiary_genre,
                "genre_signature": genre_signature,
                "genre_unknown": int(not genres),
                "actor_count": actor_count,
                "director_count": director_count,
                "director_missing": int(director_count == 0),
                "summary_found": normalize_category(row.get("summary_found", "no"), "no"),
                "summary_source": normalize_category(row.get("summary_source", ""), "summary_unavailable"),
                "summary_missing": int(not summary_text_model),
                "summary_word_count": len(summary_text_model.split()) if summary_text_model else 0,
                "summary_char_count": len(summary_text_model.replace(" ", "")),
                "summary_term_count": len(summary_terms_normalized),
                "wiki_description_word_count": len(wiki_description_text.split()) if wiki_description_text else 0,
                "wiki_description_char_count": len(wiki_description_text.replace(" ", "")),
                "summary_query": normalize_whitespace(row.get("summary_query", "")),
                "wiki_page_title": normalize_whitespace(row.get("wiki_page_title", "")),
                "wiki_page_key": normalize_whitespace(row.get("wiki_page_key", "")),
                "wiki_description": wiki_description,
                "summary_text": summary_text,
                "summary_terms": json.dumps(raw_summary_terms, ensure_ascii=True),
                "summary_error": normalize_whitespace(row.get("summary_error", "")),
                "actor_1": actors[0],
                "actor_2": actors[1],
                "actor_3": actors[2],
                "actor_4": actors[3],
                "actor_5": actors[4],
                "director_1": directors[0],
                "director_2": directors[1],
                "actor_1_director_1_combo": (
                    f"{actors[0]}__{directors[0]}"
                    if actors[0] != "actor_unknown" and directors[0] != "director_unknown"
                    else "unknown_combo"
                ),
                "primary_genre_language_combo": f"{primary_genre}__{language}",
                "title_word_count": len(title_text.split()) if title_text else 0,
                "title_char_count": len(title_text.replace(" ", "")),
                "title_text": title_text,
                "genres_text": genres_text,
                "actors_text": actors_text,
                "directors_text": directors_text,
                "people_text": people_text,
                "wiki_description_text": wiki_description_text,
                "summary_terms_text": summary_terms_text,
                "story_text": story_text,
            }
        )

    return feature_rows


def write_csv(rows: list[dict[str, str | int | float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_schema(rows: list[dict[str, str | int | float]]) -> dict:
    all_columns = list(rows[0].keys())
    id_columns = ["movie_id"]
    target_column = "imdb_rating"
    text_columns = [
        "title_text",
        "genres_text",
        "actors_text",
        "directors_text",
        "people_text",
        "wiki_description_text",
        "summary_terms_text",
        "story_text",
    ]
    numeric_columns = [
        "language_variant_count",
        "year",
        "source_year_is_range",
        "runtime_minutes",
        "runtime_missing",
        "vote_count",
        "vote_count_missing",
        "genre_count",
        "has_multiple_genres",
        "genre_unknown",
        "actor_count",
        "director_count",
        "director_missing",
        "summary_missing",
        "summary_word_count",
        "summary_char_count",
        "summary_term_count",
        "wiki_description_word_count",
        "wiki_description_char_count",
        "title_word_count",
        "title_char_count",
    ]
    categorical_columns = [
        column
        for column in all_columns
        if column not in id_columns + [target_column] + text_columns + numeric_columns + AUDIT_COLUMNS
    ]

    return {
        "recommended_model": "CatBoostRegressor",
        "modeling_notes": [
            "Use movie_id as an identifier only, not as a training feature.",
            "Use imdb_rating as the regression target.",
            "This dataset keeps audit columns such as raw title, raw summary text, and raw actor JSON for inspection, but those columns are excluded from the recommended modeling feature lists.",
            "This dataset intentionally keeps row-local raw features and leaves imputation, history features, and model-specific encoding to the training pipeline.",
            "vote_count is available as an optional post-release popularity feature. It can improve score estimation, but it is not appropriate for a strict pre-release forecasting setup.",
            "Actor and director history features should be computed inside cross-validation folds only.",
            "Rows with multi-year source year strings are excluded by default because they are usually TV/serial entries rather than standalone films.",
        ],
        "id_columns": id_columns,
        "target_column": target_column,
        "numeric_feature_columns": numeric_columns,
        "categorical_feature_columns": categorical_columns,
        "text_feature_columns": text_columns,
        "audit_columns": AUDIT_COLUMNS,
    }


def write_schema(schema: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = load_rows(args.input)
    rows = prepare_source_rows(
        rows,
        args.min_votes,
        args.min_runtime,
        args.dedupe_by_movie_id,
        args.include_series_like,
    )
    feature_rows = build_feature_rows(rows)
    write_csv(feature_rows, args.output)
    schema = build_schema(feature_rows)
    write_schema(schema, args.schema_output)

    print(f"Input file: {args.input}")
    print(f"Output file: {args.output}")
    print(f"Schema file: {args.schema_output}")
    print(f"Rows written: {len(feature_rows)}")
    print(f"Recommended model: {schema['recommended_model']}")


if __name__ == "__main__":
    main()
