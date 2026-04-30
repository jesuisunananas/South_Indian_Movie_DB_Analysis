#!/usr/bin/env python3

import argparse
import json
import time
import urllib.parse
from pathlib import Path

from fetch_better_summaries import (
    enrich_rows,
    extract_plot_like_text,
    fetch_json,
    is_usable_existing_summary,
    is_useful_summary,
    load_cache,
    read_rows,
    write_cache,
    write_output,
)


DEFAULT_INPUT_CSV = Path("datasets/high_quality_movies.csv")
DEFAULT_OUTPUT_CSV = Path("datasets/high_quality_movies_with_better_summaries.csv")
DEFAULT_CACHE_JSONL = Path("datasets/summary_cache.jsonl")
DEFAULT_WIKIDATA_BATCH_SIZE = 80
DEFAULT_EXTRACT_BATCH_SIZE = 20
DEFAULT_TOP_TERMS = 8
DEFAULT_MIN_REQUEST_INTERVAL = 0.05
DEFAULT_MAX_RETRIES = 4
WIKIDATA_SPARQL_ENDPOINT = "https://query.wikidata.org/sparql?format=json&query="
INTRO_EXTRACT_ENDPOINT = (
    "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1"
    "&exintro=1&format=json&formatversion=2&titles="
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bulk-enrich movie summaries via Wikidata IMDb-to-Wikipedia mapping")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_JSONL)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--top-terms", type=int, default=DEFAULT_TOP_TERMS)
    parser.add_argument("--wikidata-batch-size", type=int, default=DEFAULT_WIKIDATA_BATCH_SIZE)
    parser.add_argument("--extract-batch-size", type=int, default=DEFAULT_EXTRACT_BATCH_SIZE)
    parser.add_argument("--min-request-interval", type=float, default=DEFAULT_MIN_REQUEST_INTERVAL)
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    return parser.parse_args()


def chunked(values: list[str], size: int) -> list[list[str]]:
    return [values[idx : idx + size] for idx in range(0, len(values), size)]


def needs_refresh(row: dict[str, str], cache_entry: dict[str, str] | None) -> bool:
    title = str(row["Movie Name"])
    cached_summary = cache_entry.get("summary_text", "") if cache_entry else ""
    existing_summary = row.get("Summary", "")

    has_good_cache = cache_entry is not None and is_useful_summary(cached_summary, title)
    has_good_existing = is_usable_existing_summary(existing_summary, title)
    return not has_good_cache and not has_good_existing


def build_wikidata_query(imdb_ids: list[str]) -> str:
    values = " ".join(f"\"{movie_id}\"" for movie_id in imdb_ids)
    return (
        "PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
        "PREFIX schema: <http://schema.org/>\n"
        "SELECT ?imdb ?title WHERE {\n"
        f"  VALUES ?imdb {{{values}}}\n"
        "  ?item wdt:P345 ?imdb .\n"
        "  ?enwiki schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?title .\n"
        "}"
    )


def fetch_wikidata_title_map(
    imdb_ids: list[str],
    batch_size: int,
    min_interval: float,
    max_retries: int,
) -> dict[str, str]:
    title_map: dict[str, str] = {}

    for batch in chunked(imdb_ids, batch_size):
        query = build_wikidata_query(batch)
        url = WIKIDATA_SPARQL_ENDPOINT + urllib.parse.quote(query)
        payload = fetch_json(url, timeout=60.0, min_interval=min_interval, max_retries=max_retries)
        for row in payload.get("results", {}).get("bindings", []):
            movie_id = row["imdb"]["value"]
            title_map[movie_id] = row["title"]["value"]

    return title_map


def fetch_extract_batch(
    page_titles: list[str],
    min_interval: float,
    max_retries: int,
) -> dict[str, str]:
    if not page_titles:
        return {}

    encoded_titles = "|".join(urllib.parse.quote(title, safe="") for title in page_titles)
    payload = fetch_json(
        f"{INTRO_EXTRACT_ENDPOINT}{encoded_titles}",
        timeout=60.0,
        min_interval=min_interval,
        max_retries=max_retries,
    )

    extracts: dict[str, str] = {}
    for page in payload.get("query", {}).get("pages", []):
        page_title = page.get("title", "")
        extracts[page_title] = page.get("extract", "") or ""
    return extracts


def update_cache_from_extracts(
    rows: list[dict[str, str]],
    title_map: dict[str, str],
    cache_entries: dict[str, dict[str, str]],
    extract_batch_size: int,
    min_interval: float,
    max_retries: int,
    cache_path: Path,
) -> tuple[int, int]:
    mapped_rows = [row for row in rows if row["ID"] in title_map]
    found_count = 0
    attempted_count = 0

    for idx in range(0, len(mapped_rows), extract_batch_size):
        batch_rows = mapped_rows[idx : idx + extract_batch_size]
        batch_titles = [title_map[row["ID"]] for row in batch_rows]
        extracts = fetch_extract_batch(batch_titles, min_interval, max_retries)

        for row in batch_rows:
            attempted_count += 1
            movie_id = row["ID"]
            page_title = title_map[movie_id]
            full_extract = extracts.get(page_title, "")
            summary_text, summary_source = extract_plot_like_text(full_extract)

            if is_useful_summary(summary_text, row["Movie Name"]):
                cache_entries[movie_id] = {
                    "ID": movie_id,
                    "summary_found": "yes",
                    "summary_source": summary_source,
                    "summary_query": "wikidata_imdb",
                    "wiki_page_title": page_title,
                    "wiki_page_key": page_title.replace(" ", "_"),
                    "wiki_description": "",
                    "summary_text": summary_text,
                    "summary_error": "",
                }
                found_count += 1
            elif movie_id not in cache_entries:
                cache_entries[movie_id] = {
                    "ID": movie_id,
                    "summary_found": "no",
                    "summary_source": "",
                    "summary_query": "wikidata_imdb",
                    "wiki_page_title": page_title,
                    "wiki_page_key": page_title.replace(" ", "_"),
                    "wiki_description": "",
                    "summary_text": "",
                    "summary_error": "empty_extract",
                }

        write_cache(cache_path, cache_entries)
        print(
            f"Fetched extracts for {min(idx + extract_batch_size, len(mapped_rows))}/{len(mapped_rows)} mapped titles",
            flush=True,
        )

    return attempted_count, found_count


def main() -> None:
    args = parse_args()
    rows = read_rows(args.input, args.limit)
    cache_entries = load_cache(args.cache)

    rows_to_refresh = [row for row in rows if needs_refresh(row, cache_entries.get(row["ID"]))]
    print(f"Rows needing refresh: {len(rows_to_refresh)}", flush=True)

    imdb_ids = [row["ID"] for row in rows_to_refresh]
    title_map = fetch_wikidata_title_map(
        imdb_ids,
        args.wikidata_batch_size,
        args.min_request_interval,
        args.max_retries,
    )
    print(f"Wikidata mappings found: {len(title_map)}/{len(imdb_ids)}", flush=True)

    attempted_count, found_count = update_cache_from_extracts(
        rows_to_refresh,
        title_map,
        cache_entries,
        args.extract_batch_size,
        args.min_request_interval,
        args.max_retries,
        args.cache,
    )
    print(f"Mapped rows attempted: {attempted_count}", flush=True)
    print(f"Mapped rows with useful summaries: {found_count}", flush=True)

    write_cache(args.cache, cache_entries)
    enriched_rows, summary_counts = enrich_rows(rows, cache_entries, args.top_terms)
    write_output(enriched_rows, args.output)

    print(f"Output file: {args.output}", flush=True)
    print("Summary coverage:", flush=True)
    for key, count in sorted(summary_counts.items()):
        print(f"  {key}: {count}", flush=True)


if __name__ == "__main__":
    main()
