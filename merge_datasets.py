import os
import time
import pandas as pd
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

# Initialize Gemini client
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

TARGET_SCHEMA = [
    'Movie Name', 'Link', 'Year', 'Director', 'Studio', 'Runtime', 'ProducedBy', 
    'WrittenBy', 'ScreenplayBy', 'StoryBy', 'Starring', 'MusicBy', 'Cinematography', 
    'EditedBy', 'DistributedBy', 'ReleaseDate', 'BoxOffice', 'Genre', 'ImdbRating', 
    'Overview', 'NumberOfRatings'
]

# Examples of summary style to pass to Gemini
EXAMPLES = """
Example 1: In ancient India, an adventurous and daring man becomes involved in a decades old feud between two warring people.
Example 2: A rock star must overcome his psychological inhibitions to seek revenge for his parents' death.
Example 3: When the titular antagonist of an action game takes on physical form, it's only the game's less powerful protagonist who can save his creator's family.
Example 4: A murdered man is reincarnated as a housefly and seeks to avenge his death.
"""

PROMPT_TEMPLATE = f"""
You are an expert movie reviewer. I will provide a list of Indian movies along with their release year.
For each movie, write a 1-2 sentence plot summary exactly in the dramatic, concise style of the examples provided. 
If you do not know the movie, provide a generic sounding but plausible 1-sentence action/drama/comedy summary for an Indian movie, but do not state that you are making it up.

You MUST format your output strictly as a JSON object where the keys are the movie names and the values are the generated summaries.
Do not include any markdown formatting like ```json, just output the raw JSON object.

Examples of the requested style:
{EXAMPLES}

Here are the movies to summarize:
{{movies_list}}
"""

def process_dataset(filepath, mappings, target_schema):
    print(f"Loading {filepath}...")
    df = pd.read_csv(filepath)
    # Rename columns based on mappings
    df.rename(columns=mappings, inplace=True)
    
    # Ensure all target columns exist, if not create them with NaN
    for col in target_schema:
        if col not in df.columns:
            df[col] = pd.NA
            
    # Keep only target columns
    df = df[target_schema]
    return df

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from google.genai.errors import APIError

@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=4, max=30),
    reraise=True
)
def _call_gemini(prompt):
    return client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt,
        config={'temperature': 0.7}
    )

def generate_summaries_batch(movies):
    movies_text = "\n".join([f"- {m['name']} ({m['year']})" for m in movies])
    prompt = PROMPT_TEMPLATE.format(movies_list=movies_text)
    try:
        response = _call_gemini(prompt)
        import json
        text = response.text.strip()
        # Clean up possible markdown json blocks
        if text.startswith("```json"):
            text = text[7:]
        if text.endswith("```"):
            text = text[:-3]
        return json.loads(text.strip())
    except Exception as e:
        print(f"Error generating batch summary: {e}")
        return {}

def main():
    base_dir = "datasets"
    
    df_tamil_2018 = process_dataset(
        os.path.join(base_dir, "Tamil KollyWood Films Dataset - 2018.csv"),
        {'Running Time': 'Runtime'},
        TARGET_SCHEMA
    )
    
    df_tamil_2019 = process_dataset(
        os.path.join(base_dir, "Tamil KollyWood Films Dataset - 2019.csv"),
        {'Running Time': 'Runtime'},
        TARGET_SCHEMA
    )
    
    df_tamil_movies = process_dataset(
        os.path.join(base_dir, "Tamil_movies_dataset.csv"),
        {
            'MovieName': 'Movie Name',
            'Rating': 'ImdbRating',
            'Actor': 'Starring',
            'PeopleVote': 'NumberOfRatings'
        },
        TARGET_SCHEMA
    )
    
    df_telugu_movies = process_dataset(
        os.path.join(base_dir, "TeluguMovies_dataset.csv"),
        {
            'Movie': 'Movie Name',
            'Rating': 'ImdbRating',
            'No.of.Ratings': 'NumberOfRatings'
        },
        TARGET_SCHEMA
    )
    
    print("Concatenating datasets...")
    merged_df = pd.concat([df_tamil_2018, df_tamil_2019, df_tamil_movies, df_telugu_movies], ignore_index=True)
    
    merged_df['Movie Name'] = merged_df['Movie Name'].str.strip()
    merged_df.dropna(subset=['Movie Name'], inplace=True)
    
    print(f"Total rows before deduplication: {len(merged_df)}")
    merged_df.drop_duplicates(subset=['Movie Name'], keep='first', inplace=True)
    print(f"Total rows after deduplication: {len(merged_df)}")
    
    needs_summary = merged_df['Overview'].isna() | (merged_df['Overview'] == '') | (merged_df['Overview'].str.strip() == '')
    movies_to_summarize = merged_df[needs_summary]
    
    num_to_summarize = len(movies_to_summarize)
    print(f"Generating summaries for {num_to_summarize} movies...")
    
    batch_size = 20
    movies_list = []
    indices = []
    
    for idx, row in movies_to_summarize.iterrows():
        movie_name = row['Movie Name']
        year = row['Year']
        if pd.isna(year):
            year = "Unknown"
        movies_list.append({"name": movie_name, "year": year})
        indices.append(idx)
        
    for i in range(0, len(movies_list), batch_size):
        batch = movies_list[i:i+batch_size]
        batch_indices = indices[i:i+batch_size]
        
        print(f"Processing batch {i//batch_size + 1}/{(len(movies_list)-1)//batch_size + 1}...")
        results = generate_summaries_batch(batch)
        
        for idx, m in zip(batch_indices, batch):
            name = m['name']
            if name in results:
                merged_df.at[idx, 'Overview'] = results[name]
        
        # Rate limit: 15 Requests Per Minute -> Sleep for 4.5 seconds
        time.sleep(4.5)
        
    output_path = os.path.join(base_dir, "merged_south_indian_movies.csv")
    merged_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"Merged dataset saved successfully to {output_path}")

if __name__ == "__main__":
    main()
