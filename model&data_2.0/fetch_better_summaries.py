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
from threading import Lock


DEFAULT_INPUT_CSV = Path("datasets/high_quality_movies.csv")
DEFAULT_OUTPUT_CSV = Path("datasets/high_quality_movies_with_better_summaries.csv")
DEFAULT_CACHE_JSONL = Path("datasets/summary_cache.jsonl")
DEFAULT_MAX_WORKERS = 2
DEFAULT_TOP_TERMS = 8
DEFAULT_CACHE_WRITE_EVERY = 100
DEFAULT_MIN_REQUEST_INTERVAL = 0.6
DEFAULT_MAX_RETRIES = 4
SEARCH_ENDPOINT = "https://en.wikipedia.org/w/rest.php/v1/search/page"
EXTRACT_ENDPOINT = "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&format=json&formatversion=2&titles="
LANGUAGE_ALIASES = {
    "tamil": "Tamil",
    "telugu": "Telugu",
    "malayalam": "Malayalam",
    "kannada": "Kannada",
}
STOPWORDS = {
    "a", "about", "after", "all", "an", "and", "are", "as", "at", "be", "by", "during",
    "film", "films", "for", "from", "has", "he", "her", "his", "him", "in", "into", "indian",
    "is", "it", "its", "language", "movie", "of", "on", "one", "out", "plays", "set", "she",
    "stars", "story", "tells", "that", "the", "their", "them", "this", "there", "they",
    "then", "to", "up", "very", "was", "when", "were", "where", "with", "who", "while",
}
DOMAIN_STOPWORDS = {
    "action", "actor", "actors", "actress", "cinema", "comedy", "crime", "directed",
    "director", "drama", "fantasy", "horror", "kannada", "malayalam", "producer",
    "produced", "romance", "science", "screenplay", "starring", "tamil", "telugu",
    "thriller", "transl", "written",
}
NON_FILM_PAGE_HINTS = {
    "actor", "actress", "director", "writer", "lyricist", "filmography",
    "award", "awards", "list",
}


REQUEST_LOCK = Lock()
LAST_REQUEST_TS = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enrich movie rows with Wikipedia summaries")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_JSONL)
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--top-terms", type=int, default=DEFAULT_TOP_TERMS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cache-write-every", type=int, default=DEFAULT_CACHE_WRITE_EVERY)
    parser.add_argument("--min-request-interval", type=float, default=DEFAULT_MIN_REQUEST_INTERVAL)
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-fetch summaries even when a good cached summary already exists.",
    )
    return parser.parse_args()


def read_rows(input_csv: Path, limit: int | None) -> list[dict[str, str]]:
    with input_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows[:limit] if limit is not None else rows


def normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def word_count(value: str) -> int:
    return len(re.findall(r"\b\w+\b", value))


def tokenize_title_words(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", value.lower())


def is_title_like(summary_text: str, title: str) -> bool:
    summary = (summary_text or "").strip()
    movie_title = (title or "").strip()
    if not summary:
        return True

    normalized_summary = normalize_text(summary)
    normalized_title = normalize_text(movie_title)
    if normalized_summary == normalized_title:
        return True

    words = word_count(summary)
    if words <= 4 and normalized_title and normalized_title in normalized_summary:
        return True

    return False


def is_useful_summary(summary_text: str, title: str) -> bool:
    summary = (summary_text or "").strip()
    if not summary or is_title_like(summary, title):
        return False

    if word_count(summary) < 8:
        return False

    bad_prefixes = (
        "the following is a list of",
        "list of ",
    )
    lowered = summary.lower()
    if lowered.startswith(bad_prefixes):
        return False

    person_bio_markers = ("actor", "actress", "director", "composer", "singer", "writer", "producer")
    if "born " in lowered and any(marker in lowered for marker in person_bio_markers):
        return False

    if " is a " in lowered or " was a " in lowered:
        return True

    return word_count(summary) >= 12


def is_usable_existing_summary(summary_text: str, title: str) -> bool:
    summary = (summary_text or "").strip()
    if not is_useful_summary(summary, title):
        return False

    title_norm = normalize_text(title)
    preview_norm = normalize_text(summary[:160])
    return bool(title_norm) and title_norm in preview_norm


def build_queries(row: dict[str, str]) -> list[str]:
    title = str(row["Movie Name"]).strip()
    year = str(row["Year"]).strip()
    language_value = str(row["Language"]).strip()
    language = LANGUAGE_ALIASES.get(language_value.lower(), language_value)
    return [
        f"{title} ({year} film)",
        f"{title} {year} film",
        f"{title} ({language} film)",
        f"{title} {language} film",
        f"{title} film",
    ]


def pace_requests(min_interval: float) -> None:
    global LAST_REQUEST_TS

    with REQUEST_LOCK:
        now = time.monotonic()
        elapsed = now - LAST_REQUEST_TS
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        LAST_REQUEST_TS = time.monotonic()


def fetch_json(
    url: str,
    timeout: float = 20.0,
    min_interval: float = DEFAULT_MIN_REQUEST_INTERVAL,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "south-ind-pres/1.0 (summary enrichment research project)",
        },
    )

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            pace_requests(min_interval)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code == 429 or 500 <= exc.code < 600:
                retry_after = exc.headers.get("Retry-After")
                sleep_for = float(retry_after) if retry_after and retry_after.isdigit() else (2 ** attempt)
                time.sleep(max(min_interval, sleep_for))
                continue
            raise
        except urllib.error.URLError as exc:
            last_exc = exc
            time.sleep(max(min_interval, 1.5 * (attempt + 1)))

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("fetch_json exhausted retries without an exception")


def fetch_page_extract(
    page_title: str,
    min_interval: float,
    max_retries: int,
) -> str:
    encoded_title = urllib.parse.quote(page_title, safe="")
    payload = fetch_json(
        f"{EXTRACT_ENDPOINT}{encoded_title}",
        min_interval=min_interval,
        max_retries=max_retries,
    )
    pages = payload.get("query", {}).get("pages", [])
    if not pages:
        return ""
    return pages[0].get("extract", "") or ""


def pick_best_page(row: dict[str, str], pages: list[dict]) -> dict | None:
    if not pages:
        return None

    movie_title = str(row["Movie Name"])
    title_norm = normalize_text(movie_title)
    title_tokens = tokenize_title_words(movie_title)
    year = str(row["Year"]).strip()
    language = str(row["Language"]).strip().lower()

    scored_pages: list[tuple[float, dict]] = []
    for page in pages:
        score = 0.0
        page_title = page.get("title", "")
        page_key = page.get("key", "")
        description = (page.get("description") or "").lower()
        excerpt = strip_search_markup(page.get("excerpt") or "")
        title_lower = page_title.lower()
        key_lower = page_key.lower().replace("_", " ")
        page_tokens = set(tokenize_title_words(page_title) + tokenize_title_words(key_lower))

        page_norms = {normalize_text(page_title), normalize_text(page_key.replace("_", " "))}
        exact_title_match = title_norm in page_norms
        token_title_match = bool(title_tokens) and all(token in page_tokens for token in title_tokens)
        indian_context = "indian" in description or (language and language in description)

        if exact_title_match:
            score += 6.0
        elif token_title_match:
            score += 2.5
        elif title_norm and len(title_norm) >= 10 and title_norm in normalize_text(page_title + " " + page_key.replace("_", " ")):
            score += 1.0
        if "film" in description:
            score += 2.0
        if "indian" in description:
            score += 1.5
        if year and year in description:
            score += 1.5
        if year and year in excerpt:
            score += 1.0
        if language and language in description:
            score += 1.5
        if excerpt:
            score += 0.5
        if not exact_title_match and not token_title_match and not indian_context:
            score -= 4.0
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


def search_summary(
    row: dict[str, str],
    min_interval: float,
    max_retries: int,
) -> dict[str, str]:
    errors: list[str] = []

    for query in build_queries(row):
        encoded_query = urllib.parse.quote(query)
        url = f"{SEARCH_ENDPOINT}?q={encoded_query}&limit=5"
        try:
            payload = fetch_json(url, min_interval=min_interval, max_retries=max_retries)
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

        full_extract = fetch_page_extract(
            best_page.get("title", ""),
            min_interval=min_interval,
            max_retries=max_retries,
        )
        summary_text, summary_source = extract_plot_like_text(full_extract)
        if not summary_text:
            summary_text = strip_search_markup(best_page.get("excerpt") or "")
            summary_source = "wikipedia_search_excerpt"
        if not summary_text:
            continue
        if not is_useful_summary(summary_text, row["Movie Name"]):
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
                movie_id = entry["ID"]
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
        cache_entry = cache_entries.get(row["ID"], {})
        summary_text = cache_entry.get("summary_text", "")
        if not is_useful_summary(summary_text, row["Movie Name"]):
            existing_summary = row.get("Summary", "")
            if is_usable_existing_summary(existing_summary, row["Movie Name"]):
                summary_text = existing_summary
                if not cache_entry:
                    cache_entry = {}
                cache_entry = {
                    **cache_entry,
                    "summary_found": "yes",
                    "summary_source": cache_entry.get("summary_source") or "existing_summary",
                    "summary_query": cache_entry.get("summary_query", ""),
                    "wiki_page_title": cache_entry.get("wiki_page_title", ""),
                    "wiki_page_key": cache_entry.get("wiki_page_key", ""),
                    "wiki_description": cache_entry.get("wiki_description", ""),
                    "summary_text": summary_text,
                    "summary_error": cache_entry.get("summary_error", ""),
                }
        summary_terms = extract_keywords(summary_text, row["Movie Name"], top_terms)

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
    min_interval: float,
    max_retries: int,
    force_refresh: bool,
) -> dict[str, dict[str, str]]:
    rows_to_refresh = []
    for row in rows:
        existing_summary = row.get("Summary", "")
        cache_entry = cache_entries.get(row["ID"])
        cached_summary = cache_entry.get("summary_text", "") if cache_entry else ""

        has_good_cache = cache_entry is not None and is_useful_summary(cached_summary, row["Movie Name"])
        has_good_existing = is_usable_existing_summary(existing_summary, row["Movie Name"])

        if force_refresh or not has_good_cache:
            if force_refresh or not has_good_existing:
                rows_to_refresh.append(row)

    if not rows_to_refresh:
        return cache_entries

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(search_summary, row, min_interval, max_retries): row["ID"]
            for row in rows_to_refresh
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
            cache_entries[movie_id] = {"ID": movie_id, **cache_entry}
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
        args.min_request_interval,
        args.max_retries,
        args.force_refresh,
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
