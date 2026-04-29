import pandas as pd
import numpy as np
import re

def clean_data(input_path, output_path):
    print("Loading data...")
    df = pd.read_csv(input_path)
    
    # Replace "-" with NaN
    df.replace("-", np.nan, inplace=True)
    
    # Filter by Language
    south_indian_langs = ['telugu', 'tamil', 'malayalam', 'kannada', 'tulu']
    df = df[df['Language'].str.lower().isin(south_indian_langs)]
    
    # Drop rows where Rating is NaN
    df = df.dropna(subset=['Rating(10)'])
    
    # Cast Rating to float
    df['Rating(10)'] = df['Rating(10)'].astype(float)
    
    # Clean Timing
    def clean_timing(t):
        if pd.isna(t):
            return np.nan
        match = re.search(r'(\d+)', str(t))
        return int(match.group(1)) if match else np.nan
        
    df['Timing(min)'] = df['Timing(min)'].apply(clean_timing)
    
    # Impute missing Timing with median
    timing_median = df['Timing(min)'].median()
    df['Timing(min)'] = df['Timing(min)'].fillna(timing_median)
    
    # Clean Votes
    def clean_votes(v):
        if pd.isna(v):
            return np.nan
        return int(str(v).replace(',', ''))
        
    df['Votes'] = df['Votes'].apply(clean_votes)
    
    # Impute missing Votes with median (or 0)
    votes_median = df['Votes'].median()
    df['Votes'] = df['Votes'].fillna(votes_median)
    
    # Clean Year
    def clean_year(y):
        if pd.isna(y):
            return np.nan
        match = re.search(r'(\d{4})', str(y))
        return int(match.group(1)) if match else np.nan
        
    df['Year'] = df['Year'].apply(clean_year)
    
    # Save checkpoint
    df.to_csv(output_path, index=False)
    print(f"Data cleaned. Rows remaining: {len(df)}")
    return df

if __name__ == "__main__":
    clean_data('datasets/indian_movies_master.csv', 'datasets/cleaned_movies.csv')
