#!/usr/bin/env python3

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_CSV = PROJECT_ROOT / "data/interim/01_south_indian_movies_imdb.csv"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "data/interim/02_south_indian_movies_with_actors.csv"
DEFAULT_PRINCIPALS_TSV_GZ = PROJECT_ROOT / "data/raw/imdb/title.principals.tsv.gz"
DEFAULT_NAMES_TSV_GZ = PROJECT_ROOT / "data/raw/imdb/name.basics.tsv.gz"
DEFAULT_MAX_ACTORS = 5
ACTOR_CATEGORIES = {"actor", "actress"}
FALLBACK_CATEGORIES = {"self"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enrich a movie dataset with up to N top-billed IMDb actors per title."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help=f"Input CSV path. Default: {DEFAULT_INPUT_CSV}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"Output CSV path. Default: {DEFAULT_OUTPUT_CSV}",
    )
    parser.add_argument(
        "--principals",
        type=Path,
        default=DEFAULT_PRINCIPALS_TSV_GZ,
        help=f"IMDb title.principals TSV GZ path. Default: {DEFAULT_PRINCIPALS_TSV_GZ}",
    )
    parser.add_argument(
        "--names",
        type=Path,
        default=DEFAULT_NAMES_TSV_GZ,
        help=f"IMDb name.basics TSV GZ path. Default: {DEFAULT_NAMES_TSV_GZ}",
    )
    parser.add_argument(
        "--max-actors",
        type=int,
        default=DEFAULT_MAX_ACTORS,
        help=f"Maximum actor names to keep per movie. Default: {DEFAULT_MAX_ACTORS}",
    )
    parser.add_argument(
        "--require-actors",
        action="store_true",
        help="Drop rows that do not end up with any actor names.",
    )
    return parser.parse_args()


def read_movie_rows(input_csv: Path) -> list[dict[str, str]]:
    with input_csv.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def extract_actor_ids_by_title(
    title_ids: set[str], principals_tsv_gz: Path, max_actors: int
) -> tuple[dict[str, list[str]], set[str]]:
    actor_ids_by_title: dict[str, list[str]] = defaultdict(list)
    fallback_ids_by_title: dict[str, list[str]] = defaultdict(list)
    needed_name_ids: set[str] = set()

    with gzip.open(principals_tsv_gz, "rt", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            title_id = row["tconst"]
            if title_id not in title_ids:
                continue

            name_id = row["nconst"]
            category = row["category"]

            if category in ACTOR_CATEGORIES:
                actor_ids = actor_ids_by_title[title_id]
                if len(actor_ids) >= max_actors:
                    continue
                if name_id not in actor_ids:
                    actor_ids.append(name_id)
                    needed_name_ids.add(name_id)
                continue

            if category in FALLBACK_CATEGORIES and not actor_ids_by_title[title_id]:
                fallback_ids = fallback_ids_by_title[title_id]
                if len(fallback_ids) >= max_actors:
                    continue
                if name_id not in fallback_ids:
                    fallback_ids.append(name_id)
                    needed_name_ids.add(name_id)

    for title_id, fallback_ids in fallback_ids_by_title.items():
        if not actor_ids_by_title[title_id]:
            actor_ids_by_title[title_id] = fallback_ids

    return dict(actor_ids_by_title), needed_name_ids


def load_name_lookup(name_ids: set[str], names_tsv_gz: Path) -> dict[str, str]:
    name_lookup: dict[str, str] = {}

    with gzip.open(names_tsv_gz, "rt", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            name_id = row["nconst"]
            if name_id in name_ids:
                name_lookup[name_id] = row["primaryName"]

    return name_lookup


def enrich_rows(
    rows: list[dict[str, str]],
    actor_ids_by_title: dict[str, list[str]],
    name_lookup: dict[str, str],
    require_actors: bool,
) -> tuple[list[dict[str, str]], Counter[int]]:
    enriched_rows: list[dict[str, str]] = []
    actor_count_distribution: Counter[int] = Counter()

    for row in rows:
        title_id = row["movie_id"]
        actor_ids = actor_ids_by_title.get(title_id, [])
        actor_names = [name_lookup[name_id] for name_id in actor_ids if name_id in name_lookup]

        if require_actors and not actor_names:
            continue

        actor_count_distribution[len(actor_names)] += 1

        enriched_row = dict(row)
        enriched_row["top_actor_ids"] = json.dumps(actor_ids, ensure_ascii=True)
        enriched_row["top_actors"] = json.dumps(actor_names, ensure_ascii=True)
        enriched_rows.append(enriched_row)

    return enriched_rows, actor_count_distribution


def write_output(rows: list[dict[str, str]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())

    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    rows = read_movie_rows(args.input)
    title_ids = {row["movie_id"] for row in rows}

    actor_ids_by_title, needed_name_ids = extract_actor_ids_by_title(
        title_ids, args.principals, args.max_actors
    )
    name_lookup = load_name_lookup(needed_name_ids, args.names)
    enriched_rows, actor_count_distribution = enrich_rows(
        rows, actor_ids_by_title, name_lookup, args.require_actors
    )
    write_output(enriched_rows, args.output)

    print(f"Input file: {args.input}")
    print(f"Output file: {args.output}")
    print(f"Movies processed: {len(rows)}")
    print(f"Movies with at least 1 actor: {sum(count for size, count in actor_count_distribution.items() if size > 0)}")
    print("Actor count distribution:")
    for actor_count, movie_count in sorted(actor_count_distribution.items()):
        print(f"  {actor_count}: {movie_count}")


if __name__ == "__main__":
    main()
