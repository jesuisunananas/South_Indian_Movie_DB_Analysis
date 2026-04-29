import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

OMDB_API_KEY = os.getenv("OMDB_API_KEY")

def fetch_omdb_data(movie_name, year):
    # Try with year first
    url = "http://www.omdbapi.com/"
    try:
        response = requests.get(url, params={'apikey': OMDB_API_KEY, 't': movie_name, 'y': year}, timeout=10)
        data = response.json()
        if data.get('Response') == 'True':
            return data
    except Exception as e:
        print(f"Error fetching {movie_name}: {e}")
        
    # If not found, try without year
    try:
        response = requests.get(url, params={'apikey': OMDB_API_KEY, 't': movie_name}, timeout=10)
        data = response.json()
        if data.get('Response') == 'True':
            return data
        # Handle quota limit exceeded
        if data.get('Error') == 'Request limit reached!':
            raise Exception("Quota Reached")
    except Exception as e:
        if str(e) == "Quota Reached":
            raise
        print(f"Error fetching {movie_name} (no year): {e}")
        
    return None

def clean_runtime(runtime_str):
    if pd.isna(runtime_str) or runtime_str == 'N/A':
        return pd.NA
    # Extract numbers from "150 min"
    digits = ''.join([c for c in str(runtime_str) if c.isdigit()])
    if digits:
        return digits
    return runtime_str

def clean_votes(votes_str):
    if pd.isna(votes_str) or votes_str == 'N/A':
        return pd.NA
    # Remove commas
    return str(votes_str).replace(',', '')

def main():
    if not OMDB_API_KEY:
        print("OMDB_API_KEY not found in .env file!")
        return
        
    filepath = "datasets/merged_south_indian_movies.csv"
    df = pd.read_csv(filepath)
    
    total_movies = len(df)
    print(f"Starting OMDb data fetch for {total_movies} movies...")
    
    success_count = 0
    try:
        for idx, row in df.iterrows():
            movie_name = row['Movie Name']
            # If the name is missing, skip
            if pd.isna(movie_name):
                continue
                
            year = row['Year']
            # Convert year float to int if possible
            if not pd.isna(year):
                try:
                    year = int(float(year))
                except:
                    year = ""
            else:
                year = ""
                
            data = fetch_omdb_data(movie_name, year)
            
            if data:
                # Update data
                # We overwrite ImdbRating and NumberOfRatings to ensure they are from IMDb
                if data.get('imdbRating') and data.get('imdbRating') != 'N/A':
                    df.at[idx, 'ImdbRating'] = data.get('imdbRating')
                    
                if data.get('imdbVotes') and data.get('imdbVotes') != 'N/A':
                    df.at[idx, 'NumberOfRatings'] = clean_votes(data.get('imdbVotes'))
                    
                # Fill missing columns or overwrite with OMDb data for better quality
                if data.get('Director') and data.get('Director') != 'N/A':
                    df.at[idx, 'Director'] = data.get('Director')
                    
                if data.get('Production') and data.get('Production') != 'N/A':
                    df.at[idx, 'Studio'] = data.get('Production')
                    
                if data.get('Runtime') and data.get('Runtime') != 'N/A':
                    df.at[idx, 'Runtime'] = clean_runtime(data.get('Runtime'))
                    
                if data.get('Actors') and data.get('Actors') != 'N/A':
                    df.at[idx, 'Starring'] = data.get('Actors')
                    
                if data.get('Genre') and data.get('Genre') != 'N/A':
                    df.at[idx, 'Genre'] = data.get('Genre')
                    
                if data.get('BoxOffice') and data.get('BoxOffice') != 'N/A':
                    df.at[idx, 'BoxOffice'] = data.get('BoxOffice')
                    
                if data.get('Writer') and data.get('Writer') != 'N/A':
                    df.at[idx, 'WrittenBy'] = data.get('Writer')
                    
                success_count += 1
                
            if (idx + 1) % 50 == 0:
                print(f"Processed {idx + 1}/{total_movies} (Found {success_count} matches)")
                # Save progress iteratively
                df.to_csv(filepath, index=False, encoding='utf-8')
                
    except Exception as e:
        print(f"Script stopped: {e}")
    finally:
        # Save whatever we got
        df.to_csv(filepath, index=False, encoding='utf-8')
        print(f"Finished. Saved to {filepath}")
        print(f"Successfully matched and updated {success_count} movies.")

if __name__ == "__main__":
    main()
