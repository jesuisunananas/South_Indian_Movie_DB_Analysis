import pandas as pd

df_cleaned = pd.read_csv('datasets/cleaned_movies.csv')
df_enriched = pd.read_csv('datasets/enriched_movies_sample.csv')

# Drop the enriched ones from cleaned based on Movie Name and Year
df_merged = df_cleaned[~df_cleaned['ID'].isin(df_enriched['ID'])].copy()

# For the remaining rows, set Summary to Movie Name and Actors to empty
df_merged['Summary'] = df_merged['Movie Name']
df_merged['Top_5_Actors'] = ""

# Combine them
df_final = pd.concat([df_enriched, df_merged], ignore_index=True)

df_final.to_csv('datasets/final_enriched_movies.csv', index=False)
print(f"Merged dataset saved to datasets/final_enriched_movies.csv with {len(df_final)} rows.")
