import os
import json
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from google import genai
from dotenv import load_dotenv
import warnings
warnings.filterwarnings('ignore')

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3" 
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def load_artifacts():
    try:
        with open('models/pricing.json', 'r') as f:
            pricing = json.load(f)
            
        with open('models/ensemble_pipeline.pkl', 'rb') as f:
            model_pipeline = pickle.load(f)
            
        with open('models/global_mean.json', 'r') as f:
            global_mean = json.load(f)['global_mean']
            
        with open('models/feature_cols.json', 'r') as f:
            feature_cols = json.load(f)
            
        return pricing, model_pipeline, global_mean, feature_cols
    except FileNotFoundError:
        print("Error: Models not found. Please run 'python prep_models.py' first.")
        exit(1)

def prompt_choice(category, pricing_dict):
    print(f"\n--- Select {category} ---")
    val = input(f"Enter {category} name (or type 'help' for options): ").strip()
    
    if val.lower() == 'help':
        print(f"\nTop 10 {category} options:")
        top = sorted(pricing_dict.items(), key=lambda x: x[1]['cost'], reverse=True)[:10]
        for name, data in top:
            print(f"  - {name}: ${data['cost']} ({data['tier']}, Avg Rating: {data['avg_rating']})")
        val = input(f"\nEnter {category} name: ").strip()
        
    if val in pricing_dict:
        cost = pricing_dict[val]['cost']
        print(f"✅ {val} found in database. Cost: ${cost}")
    else:
        cost = 15
        print(f"⚠️ {val} not found in database. Assigning Global Mean Score. Write-in fee: ${cost}")
        
    return val, cost

def generate_logline(genre, director, actor):
    prompt = f"""
    You are a professional film pitch writer. Write a single-sentence movie logline. 
    Genre: {genre}
    Director Style: {director}
    Lead Actor: {actor}
    Vibe: Ensure the logline reflects the typical tone of these specific individuals. Do not use their names in the logline; just describe the plot.
    Do not output any introductory text, just the logline itself.
    """
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config={'temperature': 0.8}
        )
        return response.text.strip()
    except Exception as e:
        print(f"Error generating logline: {e}")
        return "A daring hero fights against all odds to achieve victory."

def main():
    print("="*50)
    print("🎬 WELCOME TO THE $100 MOVIE PITCH SIMULATOR (ADVANCED EDITION) 🎬")
    print("="*50)
    
    pricing, model_pipeline, global_mean, feature_cols_dict = load_artifacts()
    cat_cols = feature_cols_dict['cat_cols']
    num_cols = feature_cols_dict['num_cols']
    embedding_cols = feature_cols_dict['embedding_cols']
    
    budget = 100
    print(f"Starting Budget: ${budget}\n")
    
    director, d_cost = prompt_choice("Director", pricing['Director'])
    budget -= d_cost
    
    actor, a_cost = prompt_choice("Starring", pricing['Starring'])
    budget -= a_cost
    
    writer, w_cost = prompt_choice("WrittenBy", pricing['WrittenBy'])
    budget -= w_cost
    
    genre, g_cost = prompt_choice("Genre", pricing['Genre'])
    budget -= g_cost
    
    try:
        runtime = int(input("\nEnter Runtime (in minutes, e.g. 120): ").strip())
    except:
        runtime = 120
        
    print("\n" + "="*50)
    if budget < 0:
        print(f"❌ OVER BUDGET BY ${abs(budget)}! Your studio is in debt.")
    else:
        print(f"✅ PRODUCTION GREENLIT! Remaining Budget: ${budget}")
    print("="*50)
    
    print("\n✍️ Generating Script Logline via Gemini API...")
    logline = generate_logline(genre, director, actor)
    print(f"\n📜 GENERATED LOGLINE:\n\"{logline}\"")
    
    # Import locally to avoid PyTorch/OpenMP segmentation fault on Apple Silicon
    from transformers import pipeline
    from sentence_transformers import SentenceTransformer
    
    print("\n🧠 Extracting Zero-Shot Themes from Logline...")
    classifier = pipeline("zero-shot-classification", model="valhalla/distilbart-mnli-12-1")
    themes = ["Violence", "Romance", "Comedy", "Tragedy", "Hero's Journey", "Revenge", "Family Drama", "Supernatural"]
    results = classifier(logline, candidate_labels=themes)
    theme_scores = {label: score for label, score in zip(results['labels'], results['scores'])}
    
    print("\n📊 EXTRACTED THEMES:")
    for theme in themes:
        bar = "█" * int(theme_scores[theme] * 20)
        print(f"{theme:>15}: {bar} ({theme_scores[theme]:.2f})")
        
    print("\n🧬 Generating Dense Sentence Embeddings...")
    st_model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = st_model.encode([logline], show_progress_bar=False)
    
    print("\n🔮 Predicting IMDb Score using Ensemble Model...")
    
    input_data = {
        'Year': 2026,
        'Runtime': runtime,
        'NumberOfRatingsLog': np.log1p(1000), 
        'Director': director,
        'Starring': actor,
        'WrittenBy': writer,
        'Genre': genre
    }
    for theme in themes:
        input_data[theme] = theme_scores[theme]
        
    for i in range(embeddings.shape[1]):
        input_data[f'emb_{i}'] = embeddings[0][i]
        
    df_input = pd.DataFrame([input_data])
    ordered_cols = cat_cols + num_cols + embedding_cols
    df_input = df_input[ordered_cols]
    
    prediction = model_pipeline.predict(df_input)[0]
    print(f"\n⭐ PREDICTED IMDb SCORE: {prediction:.1f}/10 ⭐")
    
    print("\n📉 Generating SHAP Waterfall Plot for Explainability...")
    try:
        # Extract the XGBoost model from the VotingRegressor inside the Pipeline
        preprocessor = model_pipeline.named_steps['preprocessor']
        xgb_model = model_pipeline.named_steps['ensemble'].estimators_[0]
        
        # Transform the input using the preprocessor to pass into SHAP
        X_preprocessed = preprocessor.transform(df_input)
        
        # Reconstruct feature names: Target Encoded Cats + Passthrough Nums + PCA Components
        pca_names = [f"PCA_{i+1}" for i in range(20)]
        feature_names = cat_cols + pca_names + num_cols
        
        # We need to map the numpy array back to a dataframe so SHAP plots names correctly
        X_df_preprocessed = pd.DataFrame(X_preprocessed, columns=feature_names)
        
        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer(X_df_preprocessed)
        
        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(shap_values[0], show=False)
        plt.title(f"Why did we get a {prediction:.1f}?")
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"SHAP Error: {e}\n(Visual explanation is unavailable for this ensemble configuration)")

if __name__ == "__main__":
    main()
