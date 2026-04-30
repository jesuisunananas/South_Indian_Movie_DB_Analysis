import pandas as pd
import wikipedia
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

def fetch_missing_wiki(idx_row_tuple):
    idx, row = idx_row_tuple
    movie_name = row['Movie Name']
    year = row['Year']
    summary = ""
    query = f"{movie_name} ({int(year)} film)" if not pd.isna(year) else movie_name
    
    try:
        search_results = wikipedia.search(query)
        if search_results:
            summary = wikipedia.summary(search_results[0], sentences=1, auto_suggest=False)
    except wikipedia.exceptions.DisambiguationError as e:
        try:
            summary = wikipedia.summary(e.options[0], sentences=1, auto_suggest=False)
        except:
            pass
    except Exception:
        pass
        
    return idx, summary, movie_name, year

def robust_enrichment():
    input_path = 'datasets/final_enriched_movies.csv'
    output_path = 'datasets/final_enriched_movies.csv'
    
    print(f"Loading {input_path}...")
    df = pd.read_csv(input_path)
    
    # Fill NA so we can check for empty strings safely
    df['Summary'] = df['Summary'].fillna('')
    
    # Identify missing
    missing_mask = df['Summary'].str.strip() == ""
    missing_indices = df[missing_mask].index.tolist()
    
    print(f"Total movies: {len(df)}")
    print(f"Movies already possessing a summary: {len(df) - len(missing_indices)}")
    print(f"Movies missing a summary: {len(missing_indices)}")
    
    if len(missing_indices) == 0:
        print("No missing summaries to fetch!")
        return

    missing_report = []
    
    print("Fetching missing summaries via Wikipedia API (Threaded)...")
    completed = 0
    with ThreadPoolExecutor(max_workers=20) as executor:
        # submit only the rows that are missing summaries
        futures = {executor.submit(fetch_missing_wiki, (idx, df.loc[idx])): idx for idx in missing_indices}
        
        for future in as_completed(futures):
            idx, summary, movie_name, year = future.result()
            
            if summary.strip() == "":
                missing_report.append(f"{movie_name} ({year})")
            else:
                df.at[idx, 'Summary'] = summary
                
            completed += 1
            if completed % 50 == 0:
                print(f"  Processed {completed}/{len(missing_indices)}...")
                
    print(f"Saving fully enriched dataset back to {output_path}...")
    df.to_csv(output_path, index=False)
    
    report_path = 'missing_summaries_report.txt'
    print(f"Writing missing report to {report_path}...")
    with open(report_path, 'w') as f:
        f.write("Movies not found on Wikipedia:\n")
        f.write("="*30 + "\n")
        for item in missing_report:
            f.write(f"- {item}\n")
            
    print(f"Done! {len(missing_report)} movies could not be found.")

if __name__ == '__main__':
    robust_enrichment()
