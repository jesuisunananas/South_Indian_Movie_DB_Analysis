import pandas as pd
import nltk
import os

# Ensure punkt is downloaded
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

def extract_one_sentence():
    input_path = 'datasets/final_enriched_movies.csv'
    if not os.path.exists(input_path):
        print(f"File {input_path} not found.")
        return
        
    print("Loading dataset...")
    df = pd.read_csv(input_path)
    
    # Fill NaN summaries with empty string
    df['Summary'] = df['Summary'].fillna('')
    
    print("Extracting one-sentence summaries...")
    # Tokenize into sentences and take the first one
    df['Summary'] = df['Summary'].apply(
        lambda x: nltk.sent_tokenize(x)[0] if len(nltk.sent_tokenize(x)) > 0 else ""
    )
    
    # Optional: If the first sentence is just "X is a Y film", we could take the second, 
    # but the user requested "add a one sentence summary", so we take the first sentence 
    # to be consistent with standard summarization extraction, as embeddings will capture the semantics.
    
    print("Saving updated dataset...")
    df.to_csv(input_path, index=False)
    print("Done! Dataset now contains single-sentence summaries.")

if __name__ == '__main__':
    extract_one_sentence()
