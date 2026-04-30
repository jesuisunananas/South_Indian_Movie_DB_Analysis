import pandas as pd

def clean_final_dataset():
    input_path = 'datasets/final_enriched_movies.csv'
    output_path = 'datasets/high_quality_movies.csv'
    
    print(f"Loading {input_path}...")
    df = pd.read_csv(input_path)
    initial_len = len(df)
    print(f"Initial rows: {initial_len}")
    
    # Drop duplicates
    df = df.drop_duplicates(subset=['Movie Name', 'Year'])
    print(f"Rows after dropping duplicates: {len(df)}")
    
    # Drop low votes (noise)
    df = df[df['Votes'] >= 50]
    print(f"Rows after dropping <50 votes: {len(df)}")
    
    # Drop timing outliers
    df = df[(df['Timing(min)'] >= 60) & (df['Timing(min)'] <= 240)]
    print(f"Rows after dropping timing outliers (<60 or >240): {len(df)}")
    
    # Drop empty summaries
    df['Summary'] = df['Summary'].fillna('')
    df = df[df['Summary'].str.strip() != ""]
    print(f"Rows after dropping empty summaries: {len(df)}")
    
    # Save
    df.to_csv(output_path, index=False)
    print(f"Saved high-quality dataset to {output_path}!")

if __name__ == '__main__':
    clean_final_dataset()
