import pandas as pd
import wikipedia
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

def fetch_wiki(row):
    movie_name = row['Movie Name']
    year = row['Year']
    summary = ""
    query = f"{movie_name} ({int(year)} film)" if not pd.isna(year) else movie_name
    try:
        search_results = wikipedia.search(query)
        if search_results:
            summary = wikipedia.summary(search_results[0], sentences=3, auto_suggest=False)
    except wikipedia.exceptions.DisambiguationError as e:
        try:
            summary = wikipedia.summary(e.options[0], sentences=3, auto_suggest=False)
        except:
            pass
    except Exception:
        pass
    return row.name, summary

def enrich_data(input_path, output_path, sample_size=1000):
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    
    if sample_size:
        print(f"Sampling {sample_size} rows for robust training...")
        df = df.sample(n=sample_size, random_state=42)
    
    summaries_list = [""] * len(df)
    
    print(f"Enriching {len(df)} movies (Wikipedia Summaries Only, Threaded)...")
    
    completed = 0
    with ThreadPoolExecutor(max_workers=20) as executor:
        future_to_idx = {executor.submit(fetch_wiki, row): i for i, row in enumerate(df.iloc)}
        
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            _, summary = future.result()
            summaries_list[idx] = summary
            
            completed += 1
            if completed % 100 == 0:
                print(f"  Processed {completed}/{len(df)}...")

    df['Top_5_Actors'] = "" # Leave empty since IMDb rate limits
    df['Summary'] = summaries_list
    
    print(f"Saving enriched dataset to {output_path}...")
    df.to_csv(output_path, index=False)
    print("Done!")

if __name__ == "__main__":
    enrich_data('datasets/cleaned_movies.csv', 'datasets/enriched_movies_sample.csv', sample_size=1500)
