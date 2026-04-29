#!/usr/bin/env python3

import argparse
import csv
import re
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_CSV = PROJECT_ROOT / "data/raw/source/indian_movies_master.csv"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "data/interim/01_south_indian_movies_imdb.csv"

# The project scope later groups movies into these four major South Indian industries.
DEFAULT_SOUTH_INDIAN_LANGUAGES = {"tamil", "telugu", "malayalam", "kannada"}


def parse_int(value: str) -> int | None:
    cleaned = value.strip().replace(",", "")
    if not cleaned or cleaned == "-":
        return None
    digits = "".join(ch for ch in cleaned if ch.isdigit())
    return int(digits) if digits else None


def parse_year(value: str) -> tuple[int | None, str, int]:
    raw_value = value.strip()
    if not raw_value or raw_value == "-":
        return None, raw_value, 0

    year_matches = re.findall(r"(?:19|20)\d{2}", raw_value)
    is_range = int(any(separator in raw_value for separator in ("-", "–", "—", "to")))
    if year_matches:
        return int(year_matches[0]), raw_value, int(len(year_matches) > 1 or is_range)

    parsed_value = parse_int(raw_value)
    return parsed_value, raw_value, is_range


def parse_runtime_minutes(value: str) -> int | None:
    cleaned = value.strip().lower()
    if not cleaned or cleaned == "-":
        return None
    match = re.search(r"\d+", cleaned)
    return int(match.group()) if match else None


def parse_rating(value: str) -> float | None:
    cleaned = value.strip()
    if not cleaned or cleaned == "-":
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def clean_genre(value: str) -> str:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    return ", ".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter Indian movie data down to South Indian titles with IMDb ratings."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_SOURCE_CSV,
        help=f"Source CSV path. Default: {DEFAULT_SOURCE_CSV}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"Output CSV path. Default: {DEFAULT_OUTPUT_CSV}",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=sorted(DEFAULT_SOUTH_INDIAN_LANGUAGES),
        help="Languages to keep. Default: tamil telugu malayalam kannada",
    )
    return parser.parse_args()


def filter_rows(
    source_csv: Path, allowed_languages: set[str]
) -> tuple[list[dict[str, str | int | float]], Counter[str]]:
    filtered_rows: list[dict[str, str | int | float]] = []
    language_counts: Counter[str] = Counter()

    with source_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            movie_id = row["ID"].strip()
            title = row["Movie Name"].strip()
            language = row["Language"].strip().lower()

            if not movie_id.startswith("tt") or not title:
                continue
            if language not in allowed_languages:
                continue

            imdb_rating = parse_rating(row["Rating(10)"])
            if imdb_rating is None:
                continue

            year, source_year_raw, source_year_is_range = parse_year(row["Year"])
            if year is None:
                continue

            cleaned_row = {
                "movie_id": movie_id,
                "title": title,
                "year": year,
                "runtime_minutes": parse_runtime_minutes(row["Timing(min)"]),
                "imdb_rating": imdb_rating,
                "vote_count": parse_int(row["Votes"]),
                "genre": clean_genre(row["Genre"]),
                "language": language,
                "source_year_raw": source_year_raw,
                "source_year_is_range": source_year_is_range,
                "source_runtime_raw": row["Timing(min)"].strip(),
            }
            filtered_rows.append(cleaned_row)
            language_counts[language] += 1

    return filtered_rows, language_counts


def write_output(rows: list[dict[str, str | int | float]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "movie_id",
        "title",
        "year",
        "runtime_minutes",
        "imdb_rating",
        "vote_count",
        "genre",
        "language",
        "source_year_raw",
        "source_year_is_range",
        "source_runtime_raw",
    ]

    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    allowed_languages = {language.strip().lower() for language in args.languages}
    rows, language_counts = filter_rows(args.input, allowed_languages)
    write_output(rows, args.output)

    print(f"Source file: {args.input}")
    print(f"Output file: {args.output}")
    print(f"Rows kept: {len(rows)}")
    print("Language breakdown:")
    for language, count in sorted(language_counts.items()):
        print(f"  {language}: {count}")


if __name__ == "__main__":
    main()
