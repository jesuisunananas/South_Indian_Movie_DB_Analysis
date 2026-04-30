import streamlit as st
import pandas as pd
import joblib
import json
from utils import custom_tokenizer, fill_na_text

# Must be the first Streamlit command
st.set_page_config(
    page_title="South Indian Movie Rater",
    page_icon="🎥",
    layout="centered"
)

# --- Custom CSS for Premium Design ---
st.markdown("""
<style>
    /* Import modern typography */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #e2e8f0 !important;
        font-weight: 800 !important;
        letter-spacing: -1px;
    }

    /* Glassmorphism containers */
    .stContainer, .stForm {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 2rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }

    /* Primary Button */
    .stButton > button {
        background: linear-gradient(to right, #ec4899, #8b5cf6);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
        box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(139, 92, 246, 0.5);
        color: white;
    }
    
    /* Result Box */
    .result-box {
        background: linear-gradient(135deg, rgba(236, 72, 153, 0.1), rgba(139, 92, 246, 0.1));
        border: 2px solid #8b5cf6;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        margin-top: 2rem;
        animation: fadeIn 0.5s ease-out;
    }
    
    .result-score {
        font-size: 3rem;
        font-weight: 800;
        background: -webkit-linear-gradient(#ec4899, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
</style>
""", unsafe_allow_html=True)

# --- Load Model & Metrics ---
@st.cache_resource
def load_model():
    try:
        return joblib.load('movie_rating_model.pkl')
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_data
def load_metrics():
    try:
        with open('model_metrics.json', 'r') as f:
            return json.load(f)
    except Exception:
        return None

model = load_model()
metrics = load_metrics()

# --- App UI ---
st.markdown("<h1 style='text-align: center; margin-bottom: 2rem;'>✨ South Indian Movie Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #cbd5e1; margin-bottom: 2rem;'>Enter the details of a movie to predict its IMDb rating using Machine Learning.</p>", unsafe_allow_html=True)

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        timing = st.slider("Runtime (minutes)", min_value=60, max_value=240, value=120)
        language = st.selectbox("Language", ['telugu', 'tamil', 'malayalam', 'kannada', 'tulu'])
        
    with col2:
        year = st.number_input("Release Year", min_value=1900, max_value=2025, value=2020)
        votes = st.number_input("Number of Votes", min_value=0, max_value=1000000, value=5000, step=1000)
        genres = st.multiselect("Genres", ['Action', 'Drama', 'Comedy', 'Romance', 'Thriller', 'Horror', 'Sci-Fi'], default=['Action', 'Drama'])
        
    actors = st.text_input("Top 5 Actors (Comma separated)", placeholder="e.g., Prabhas, Rana Daggubati, Anushka Shetty")
    summary = st.text_area("Movie Summary / Synopsis", placeholder="A brief description of the plot...", height=100)
    
    submit = st.form_submit_button("Predict Rating 🔮")

if submit:
    if model:
        # Format inputs into a dataframe
        genre_str = ", ".join(genres)
        
        import numpy as np
        user_data = {
            'Year': [year],
            'Timing(min)': [timing],
            'Votes': [votes],
            'Log_Votes': [np.log1p(votes)],
            'Language': [language],
            'Genre': [genre_str],
            'Top_5_Actors': [actors],
            'summary_text': [summary]
        }
        
        user_df = pd.DataFrame(user_data)
        
        # Predict
        try:
            with st.spinner("Analyzing semantics and predicting score..."):
                prediction = model.predict(user_df)[0]
                
            # Clamp the prediction between 1.0 and 10.0
            prediction = max(1.0, min(10.0, prediction))
            
            rmse = metrics.get('RMSE', 0) if metrics else 0
            # 68% confidence interval is roughly +/- 1 RMSE for normally distributed errors
            lower_bound = max(1.0, prediction - rmse)
            upper_bound = min(10.0, prediction + rmse)
            
            st.markdown(f"""
            <div class="result-box">
                <div style="font-size: 1.2rem; color: #cbd5e1; margin-bottom: 0.5rem;">Predicted IMDb Score</div>
                <div class="result-score">{prediction:.1f} / 10</div>
                <div style="font-size: 1rem; color: #94a3b8; margin-top: 0.5rem;">Expected Range (~68% Confidence): {lower_bound:.1f} - {upper_bound:.1f}</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Show feature importance caveat
            if metrics:
                st.info(f"📊 **Model Performance Metrics (Test Data):**  \n"
                        f"**MAE**: {metrics.get('MAE', 'N/A')} &nbsp; | &nbsp; "
                        f"**RMSE**: {metrics.get('RMSE', 'N/A')} &nbsp; | &nbsp; "
                        f"**Test R²**: {metrics.get('R2', 'N/A'):.2f} &nbsp; | &nbsp; "
                        f"**Train R²**: {metrics.get('Train_R2', 'N/A'):.2f}")
                
            st.caption("Note: This prediction uses an XGBoost model analyzing textual summaries (TF-IDF), cast, and numeric features. The expected range mathematically represents a ~68% confidence interval based on the model's Root Mean Squared Error (RMSE).")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
    else:
        st.warning("Model not found. Please train the model first by running `python model_training.py`.")
