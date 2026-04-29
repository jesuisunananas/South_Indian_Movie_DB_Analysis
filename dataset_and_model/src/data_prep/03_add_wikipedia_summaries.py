#!/usr/bin/env python3

import argparse
import csv
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_CSV = PROJECT_ROOT / "data/interim/03_south_indian_movies_with_actors_only.csv"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "data/interim/04_south_indian_movies_with_summaries.csv"
DEFAULT_CACHE_JSONL = PROJECT_ROOT / "data/raw/wikipedia/summary_cache.jsonl"
DEFAULT_MAX_WORKERS = 8
DEFAULT_TOP_TERMS = 8
DEFAULT_CACHE_WRITE_EVERY = 100
SEARCH_ENDPOINT = "https://en.wikipedia.org/w/rest.php/v1/search/page"
EXTRACT_ENDPOINT = "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&format=json&formatversion=2&titles="
LANGUAGE_ALIASES = {
    "tamil": "Tamil",
    "telugu": "Telugu",
    "malayalam": "Malayalam",
    "kannada": "Kannada",
}
STOPWORDS = {
    "a",
    "about",
    "after",
    "all",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "during",
    "film",
    "films",
    "for",
    "from",
    "has",
    "he",
    "her",
    "his",
    "him",
    "in",
    "into",
    "indian",
    "is",
    "it",
    "its",
    "language",
    "movie",
    "of",
    "on",
    "one",
    "out",
    "plays",
    "set",
    "she",
    "stars",
    "story",
    "tells",
    "that",
    "the",
    "their",
    "them",
    "this",
    "there",
    "they",
    "then",
    "to",
    "up",
    "very",
    "was",
    "when",
    "were",
    "where",
    "with",
    "who",
    "while",
}
DOMAIN_STOPWORDS = {
    "action",
    "actor",
    "actors",
    "actress",
    "cinema",
    "comedy",
    "crime",
    "directed",
    "director",
    "drama",
    "fantasy",
    "horror",
    "kannada",
    "malayalam",
    "producer",
    "produced",
    "romance",
    "science",
    "screenplay",
    "starring",
    "tamil",
    "telugu",
    "thriller",
    "transl",
    "written",
}
NON_FILM_PAGE_HINTS = {
    "actor",
    "actress",
    "director",
    "writer",
    "lyricist",
    "filmography",
    "award",
    "awards",
    "list",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enrich movie rows with Wikipedia summaries and extracted keyword terms."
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
        "--cache",
        type=Path,
        default=DEFAULT_CACHE_JSONL,
        help=f"Summary cache path. Default: {DEFAULT_CACHE_JSONL}",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"Concurrent request workers. Default: {DEFAULT_MAX_WORKERS}",
    )
    parser.add_argument(
        "--top-terms",
        type=int,
        default=DEFAULT_TOP_TERMS,
        help=f"Maximum extracted summary terms per movie. Default: {DEFAULT_TOP_TERMS}",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional row limit for testing.",
    )
    parser.add_argument(
        "--cache-write-every",
        type=int,
        default=DEFAULT_CACHE_WRITE_EVERY,
        help=f"Write the cache to disk every N fetched titles. Default: {DEFAULT_CACHE_WRITE_EVERY}",
    )
    return parser.parse_args()


def read_rows(input_csv: Path, limit: int | None) -> list[dict[str, str]]:
    with input_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows[:limit] if limit is not None else rows


def normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def build_queries(row: dict[str, str]) -> list[str]:
    title = row["title"].strip()
    year = row["year"].strip()
    language = LANGUAGE_ALIASES.get(row["language"].strip().lower(), row["language"].strip())
    return [
        f"{title} {year} film",
        f"{title} {language} film",
        f"{title} film",
    ]


def fetch_json(url: str, timeout: float = 20.0) -> dict:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "south-ind-pres/1.0 (summary enrichment research project)",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def fetch_page_extract(page_title: str) -> str:
    encoded_title = urllib.parse.quote(page_title, safe="")
    payload = fetch_json(f"{EXTRACT_ENDPOINT}{encoded_title}")
    pages = payload.get("query", {}).get("pages", [])
    if not pages:
        return ""
    return pages[0].get("extract", "") or ""


def pick_best_page(row: dict[str, str], pages: list[dict]) -> dict | None:
    if not pages:
        return None

    title_norm = normalize_text(row["title"])
    year = row["year"].strip()

    scored_pages: list[tuple[float, dict]] = []
    for page in pages:
        score = 0.0
        page_title = page.get("title", "")
        page_key = page.get("key", "")
        description = (page.get("description") or "").lower()
        excerpt = strip_search_markup(page.get("excerpt") or "")
        title_lower = page_title.lower()
        key_lower = page_key.lower().replace("_", " ")

        page_norms = {normalize_text(page_title), normalize_text(page_key.replace("_", " "))}
        if title_norm in page_norms:
            score += 6.0
        if title_norm and title_norm in normalize_text(page_title + " " + page_key.replace("_", " ")):
            score += 2.5
        if "film" in description:
            score += 2.0
        if year and year in description:
            score += 1.5
        if year and year in excerpt:
            score += 1.0
        if row["language"] in description:
            score += 1.0
        if excerpt:
            score += 0.5
        if any(hint in description for hint in NON_FILM_PAGE_HINTS if hint != "award" and hint != "awards"):
            score -= 5.0
        if any(f"({hint})" in title_lower or f"({hint})" in key_lower for hint in NON_FILM_PAGE_HINTS):
            score -= 5.0
        if "filmography" in title_lower or "filmography" in key_lower:
            score -= 6.0
        if title_lower.startswith("list of") or key_lower.startswith("list of"):
            score -= 4.0

        scored_pages.append((score, page))

    scored_pages.sort(key=lambda item: item[0], reverse=True)
    best_score, best_page = scored_pages[0]
    if best_score < 4.0:
        return None
    return best_page


def strip_search_markup(text: str) -> str:
    unescaped = html.unescape(text)
    without_tags = re.sub(r"<[^>]+>", "", unescaped)
    return re.sub(r"\s+", " ", without_tags).strip()


def extract_plot_like_text(full_text: str) -> tuple[str, str]:
    cleaned = full_text.strip()
    if not cleaned:
        return "", ""

    plot_header_pattern = re.compile(
        r"\n\s*==\s*(Plot|Synopsis|Premise|Story|Summary)\s*==\s*\n",
        re.IGNORECASE,
    )
    next_header_pattern = re.compile(r"\n\s*==\s*[^=]+\s*==\s*\n")
    header_match = plot_header_pattern.search(cleaned)
    if header_match:
        start = header_match.end()
        remainder = cleaned[start:]
        next_header = next_header_pattern.search(remainder)
        plot_text = remainder[: next_header.start()] if next_header else remainder
        plot_text = re.sub(r"\s+", " ", plot_text).strip()
        return plot_text[:2200], "wikipedia_plot_extract"

    intro_only = re.split(r"\n\s*==\s*[^=]+\s*==\s*\n", cleaned, maxsplit=1)[0]
    paragraphs = [part.strip() for part in intro_only.split("\n") if part.strip()]
    if not paragraphs:
        return "", ""

    intro_text = " ".join(paragraphs[:2])
    intro_text = re.sub(r"\s+", " ", intro_text).strip()
    return intro_text[:1200], "wikipedia_page_extract"


def search_summary(row: dict[str, str]) -> dict[str, str]:
    errors: list[str] = []

    for query in build_queries(row):
        encoded_query = urllib.parse.quote(query)
        url = f"{SEARCH_ENDPOINT}?q={encoded_query}&limit=5"
        try:
            payload = fetch_json(url)
        except urllib.error.HTTPError as exc:
            errors.append(f"http_{exc.code}")
            time.sleep(0.25)
            continue
        except urllib.error.URLError:
            errors.append("url_error")
            time.sleep(0.25)
            continue

        best_page = pick_best_page(row, payload.get("pages", []))
        if not best_page:
            continue

        full_extract = fetch_page_extract(best_page.get("title", ""))
        summary_text, summary_source = extract_plot_like_text(full_extract)
        if not summary_text:
            summary_text = strip_search_markup(best_page.get("excerpt") or "")
            summary_source = "wikipedia_search_excerpt"
        if not summary_text:
            continue

        return {
            "summary_found": "yes",
            "summary_source": summary_source,
            "summary_query": query,
            "wiki_page_title": best_page.get("title", ""),
            "wiki_page_key": best_page.get("key", ""),
            "wiki_description": best_page.get("description") or "",
            "summary_text": summary_text,
            "summary_error": "",
        }

    return {
        "summary_found": "no",
        "summary_source": "",
        "summary_query": "",
        "wiki_page_title": "",
        "wiki_page_key": "",
        "wiki_description": "",
        "summary_text": "",
        "summary_error": ",".join(errors),
    }


def is_better_cache_entry(candidate: dict[str, str], incumbent: dict[str, str] | None) -> bool:
    if incumbent is None:
        return True

    candidate_found = candidate.get("summary_found") == "yes"
    incumbent_found = incumbent.get("summary_found") == "yes"
    if candidate_found != incumbent_found:
        return candidate_found

    candidate_text = candidate.get("summary_text", "")
    incumbent_text = incumbent.get("summary_text", "")
    if len(candidate_text) != len(incumbent_text):
        return len(candidate_text) > len(incumbent_text)

    candidate_error = candidate.get("summary_error", "")
    incumbent_error = incumbent.get("summary_error", "")
    return bool(incumbent_error) and not candidate_error


def load_cache(cache_path: Path) -> dict[str, dict[str, str]]:
    cache: dict[str, dict[str, str]] = {}

    cache_paths: list[Path] = []
    if cache_path.exists():
        cache_paths.append(cache_path)
    cache_paths.extend(
        sorted(
            sibling
            for sibling in cache_path.parent.glob(f"{cache_path.stem}*.jsonl")
            if sibling != cache_path
        )
    )

    for path in cache_paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                movie_id = entry["movie_id"]
                if is_better_cache_entry(entry, cache.get(movie_id)):
                    cache[movie_id] = entry

    return cache


def write_cache(cache_path: Path, entries: dict[str, dict[str, str]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as handle:
        for movie_id in sorted(entries):
            handle.write(json.dumps(entries[movie_id], ensure_ascii=True) + "\n")


def tokenize_terms(text: str) -> list[str]:
    return re.findall(r"[a-z]{3,}", text.lower())


def extract_keywords(summary_text: str, title: str, top_terms: int) -> list[str]:
    if not summary_text:
        return []

    title_tokens = set(tokenize_terms(title))
    filtered_tokens: list[str] = []
    for token in tokenize_terms(summary_text):
        if token in STOPWORDS or token in DOMAIN_STOPWORDS:
            continue
        if token in title_tokens:
            continue
        filtered_tokens.append(token)

    if not filtered_tokens:
        return []

    unigram_counts = Counter(filtered_tokens)
    unigram_first_pos: dict[str, int] = {}
    for idx, token in enumerate(filtered_tokens):
        unigram_first_pos.setdefault(token, idx)

    bigrams: list[str] = []
    for idx in range(len(filtered_tokens) - 1):
        left = filtered_tokens[idx]
        right = filtered_tokens[idx + 1]
        if left == right:
            continue
        bigrams.append(f"{left} {right}")

    bigram_counts = Counter(bigrams)
    bigram_first_pos: dict[str, int] = {}
    for idx, phrase in enumerate(bigrams):
        bigram_first_pos.setdefault(phrase, idx)

    scored_terms: list[tuple[float, str]] = []
    for term, count in unigram_counts.items():
        score = count * 2.0 + (1.0 / (unigram_first_pos[term] + 1))
        scored_terms.append((score, term))
    for term, count in bigram_counts.items():
        score = count * 2.5 + (1.0 / (bigram_first_pos[term] + 1))
        scored_terms.append((score, term))

    scored_terms.sort(key=lambda item: (-item[0], item[1]))

    selected: list[str] = []
    seen: set[str] = set()
    for _, term in scored_terms:
        if term in seen:
            continue
        selected.append(term)
        seen.add(term)
        if len(selected) >= top_terms:
            break

    return selected


def enrich_rows(
    rows: list[dict[str, str]],
    cache_entries: dict[str, dict[str, str]],
    top_terms: int,
) -> tuple[list[dict[str, str]], Counter[str]]:
    enriched_rows: list[dict[str, str]] = []
    summary_counts: Counter[str] = Counter()

    for row in rows:
        cache_entry = cache_entries.get(row["movie_id"], {})
        summary_text = cache_entry.get("summary_text", "")
        summary_terms = extract_keywords(summary_text, row["title"], top_terms)

        enriched_row = dict(row)
        enriched_row["summary_found"] = cache_entry.get("summary_found", "no")
        enriched_row["summary_source"] = cache_entry.get("summary_source", "")
        enriched_row["summary_query"] = cache_entry.get("summary_query", "")
        enriched_row["wiki_page_title"] = cache_entry.get("wiki_page_title", "")
        enriched_row["wiki_page_key"] = cache_entry.get("wiki_page_key", "")
        enriched_row["wiki_description"] = cache_entry.get("wiki_description", "")
        enriched_row["summary_text"] = summary_text
        enriched_row["summary_terms"] = json.dumps(summary_terms, ensure_ascii=True)
        enriched_row["summary_error"] = cache_entry.get("summary_error", "")
        enriched_rows.append(enriched_row)

        summary_counts[enriched_row["summary_found"]] += 1

    return enriched_rows, summary_counts


def write_output(rows: list[dict[str, str]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fetch_missing_cache_entries(
    rows: list[dict[str, str]],
    cache_entries: dict[str, dict[str, str]],
    max_workers: int,
    cache_path: Path,
    cache_write_every: int,
) -> dict[str, dict[str, str]]:
    missing_rows = [row for row in rows if row["movie_id"] not in cache_entries]
    if not missing_rows:
        return cache_entries

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(search_summary, row): row["movie_id"]
            for row in missing_rows
        }
        completed = 0
        total = len(futures)
        for future in as_completed(futures):
            movie_id = futures[future]
            try:
                cache_entry = future.result()
            except Exception as exc:
                cache_entry = {
                    "summary_found": "no",
                    "summary_source": "",
                    "summary_query": "",
                    "wiki_page_title": "",
                    "wiki_page_key": "",
                    "wiki_description": "",
                    "summary_text": "",
                    "summary_error": f"exception:{type(exc).__name__}",
                }
            cache_entries[movie_id] = {"movie_id": movie_id, **cache_entry}
            completed += 1
            if completed % cache_write_every == 0 or completed == total:
                write_cache(cache_path, cache_entries)
                print(f"Fetched summaries for {completed}/{total} uncached titles", flush=True)

    return cache_entries


def main() -> None:
    args = parse_args()
    rows = read_rows(args.input, args.limit)
    cache_entries = load_cache(args.cache)
    cache_entries = fetch_missing_cache_entries(
        rows,
        cache_entries,
        args.max_workers,
        args.cache,
        args.cache_write_every,
    )
    write_cache(args.cache, cache_entries)
    enriched_rows, summary_counts = enrich_rows(rows, cache_entries, args.top_terms)
    write_output(enriched_rows, args.output)

    print(f"Input file: {args.input}")
    print(f"Output file: {args.output}")
    print(f"Cache file: {args.cache}")
    print(f"Rows processed: {len(rows)}")
    print("Summary coverage:")
    for key, count in sorted(summary_counts.items()):
        print(f"  {key}: {count}")


if __name__ == "__main__":
    main()
