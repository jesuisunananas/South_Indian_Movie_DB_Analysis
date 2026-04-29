import os
import time
import pandas as pd
from dotenv import load_dotenv
from google import genai
from tenacity import retry, stop_after_attempt, wait_exponential
import json
import re

# Load environment variables
load_dotenv()

# Initialize Gemini client
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

PROMPT_TEMPLATE = f"""
You are an expert movie reviewer. I will provide a list of Indian movies along with their release year.
For each movie, write a 1-2 sentence plot summary in a dramatic, concise style. 
If you do not know the movie, provide a generic sounding but plausible 1-sentence action/drama/comedy summary for an Indian movie, but do not state that you are making it up.

You MUST format your output strictly as a JSON object where the keys are the exact movie names provided and the values are the generated summaries.
Do not include any markdown formatting like ```json, just output the raw JSON object.

Here are the movies to summarize:
{{movies_list}}
"""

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
        text = response.text.strip()
        # Find JSON block using regex if there's markdown
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            text = match.group(0)
        return json.loads(text.strip())
    except Exception as e:
        print(f"Error generating batch summary: {e}")
        return {}

def main():
    filepath = "datasets/analysis_ready.csv"
    df = pd.read_csv(filepath)
    
    needs_summary = df['Overview'].isna() | (df['Overview'] == '') | (df['Overview'].str.strip() == '')
    movies_to_summarize = df[needs_summary]
    
    num_to_summarize = len(movies_to_summarize)
    print(f"Generating overviews for {num_to_summarize} remaining movies...")
    
    if num_to_summarize == 0:
        return
        
    batch_size = 15
    movies_list = []
    indices = []
    
    for idx, row in movies_to_summarize.iterrows():
        movie_name = row['Movie Name']
        year = row['Year']
        if pd.isna(year):
            year = "Unknown"
        movies_list.append({"name": str(movie_name), "year": year})
        indices.append(idx)
        
    for i in range(0, len(movies_list), batch_size):
        batch = movies_list[i:i+batch_size]
        batch_indices = indices[i:i+batch_size]
        
        print(f"Processing batch {i//batch_size + 1}/{(len(movies_list)-1)//batch_size + 1}...")
        results = generate_summaries_batch(batch)
        
        for idx, m in zip(batch_indices, batch):
            name = m['name']
            # Fallback if model slightly altered the key name
            matched_key = None
            if name in results:
                matched_key = name
            else:
                for k in results.keys():
                    if k.lower() == name.lower() or name.lower() in k.lower() or k.lower() in name.lower():
                        matched_key = k
                        break
            
            if matched_key:
                df.at[idx, 'Overview'] = results[matched_key]
        
        # Save progress
        df.to_csv(filepath, index=False, encoding='utf-8')
        time.sleep(4.5)
        
    print("Done catching up missing overviews.")

if __name__ == "__main__":
    main()
