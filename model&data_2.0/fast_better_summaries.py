import pandas as pd
import wikipedia
import re
import html
from concurrent.futures import ThreadPoolExecutor, as_completed

def strip_search_markup(text: str) -> str:
    unescaped = html.unescape(text)
    without_tags = re.sub(r"<[^>]+>", "", unescaped)
    return re.sub(r"\s+", " ", without_tags).strip()

def extract_plot_like_text(full_text: str) -> str:
    cleaned = full_text.strip()
    if not cleaned:
        return ""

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
        return plot_text[:2000]

    intro_only = re.split(r"\n\s*==\s*[^=]+\s*==\s*\n", cleaned, maxsplit=1)[0]
    paragraphs = [part.strip() for part in intro_only.split("\n") if part.strip()]
    if not paragraphs:
        return ""

    intro_text = " ".join(paragraphs[:2])
    intro_text = re.sub(r"\s+", " ", intro_text).strip()
    return intro_text[:1000]

def fetch_deep_summary(idx_row_tuple):
    idx, row = idx_row_tuple
    movie_name = row['Movie Name']
    year = row['Year']
    
    query = f"{movie_name} ({int(year)} film)" if not pd.isna(year) else movie_name
    summary_text = ""
    
    try:
        search_results = wikipedia.search(query)
        if search_results:
            page = wikipedia.page(search_results[0], auto_suggest=False)
            summary_text = extract_plot_like_text(page.content)
    except wikipedia.exceptions.DisambiguationError as e:
        try:
            page = wikipedia.page(e.options[0], auto_suggest=False)
            summary_text = extract_plot_like_text(page.content)
        except:
            pass
    except Exception:
        pass
        
    # Fallback to current summary if fetch fails
    if not summary_text:
        summary_text = str(row['Summary'])
        
    return idx, summary_text

def fast_better_summaries():
    print("Loading high quality movies...")
    df = pd.read_csv('datasets/high_quality_movies.csv')
    
    print(f"Fetching deep plot summaries for {len(df)} movies (Threaded)...")
    summary_list = [""] * len(df)
    
    completed = 0
    with ThreadPoolExecutor(max_workers=20) as executor:
        futures = {executor.submit(fetch_deep_summary, (idx, row)): idx for idx, row in df.iterrows()}
        
        for future in as_completed(futures):
            idx = futures[future]
            _, summary_text = future.result()
            summary_list[idx] = summary_text
            
            completed += 1
            if completed % 100 == 0:
                print(f"  Processed {completed}/{len(df)}...")

    df['summary_text'] = summary_list
    
    output_path = 'datasets/high_quality_movies_with_better_summaries.csv'
    print(f"Saving deeply enriched dataset to {output_path}...")
    df.to_csv(output_path, index=False)
    print("Done!")

if __name__ == '__main__':
    fast_better_summaries()
