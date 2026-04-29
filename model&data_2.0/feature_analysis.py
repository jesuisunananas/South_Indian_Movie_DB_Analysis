import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from utils import custom_tokenizer, fill_na_text

def analyze_features(input_path, top_n=30):
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    df = df.dropna(subset=['Rating(10)'])
    
    X = df[['Timing(min)', 'Votes', 'Language', 'Genre', 'Top_5_Actors', 'Summary']]
    y = df['Rating(10)']
    
    print("Vectorizing features...")
    # Reduce max_features for summary just to keep the matrix manageable for analysis, 
    # but still capturing the top terms
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), ['Timing(min)', 'Votes']),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['Language']),
            ('genre_tfidf', TfidfVectorizer(tokenizer=custom_tokenizer, token_pattern=None), 'Genre'),
            ('actors_tfidf', TfidfVectorizer(tokenizer=custom_tokenizer, token_pattern=None), 'Top_5_Actors'),
            ('summary_tfidf', TfidfVectorizer(stop_words='english', max_features=100), 'Summary')
        ],
        remainder='drop'
    )
    
    text_fillna = FunctionTransformer(fill_na_text, validate=False)
    X_filled = text_fillna.fit_transform(X)
    
    # Fit and transform
    X_transformed = preprocessor.fit_transform(X_filled)
    
    # Extract feature names
    feature_names = preprocessor.get_feature_names_out()
    
    # Clean feature names (e.g. remove the 'genre_tfidf__' prefix)
    clean_names = []
    for name in feature_names:
        clean_name = name.split('__')[-1]
        clean_names.append(clean_name)
        
    print(f"Total features created: {len(clean_names)}")
    
    # Create DataFrame with all transformed features
    # Handle sparse matrices if returned
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()
        
    features_df = pd.DataFrame(X_transformed, columns=clean_names)
    features_df['TARGET_Rating'] = y.values
    
    # Calculate correlations with the target
    print("Calculating correlations...")
    correlations = features_df.corr()['TARGET_Rating'].drop('TARGET_Rating')
    
    # Get top N absolute correlations
    top_features = correlations.abs().sort_values(ascending=False).head(top_n).index
    
    # Create the correlation matrix for just the top N features + Target
    cols_to_plot = list(top_features) + ['TARGET_Rating']
    corr_matrix = features_df[cols_to_plot].corr()
    
    # Plot heatmap
    print("Generating heatmap...")
    plt.figure(figsize=(16, 12))
    
    # Set a modern style
    plt.style.use('dark_background')
    
    # Create a mask for the upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(corr_matrix, 
                mask=mask,
                cmap='coolwarm', 
                vmax=1, vmin=-1, 
                center=0,
                square=True, 
                linewidths=.5, 
                cbar_kws={"shrink": .5},
                annot=True,
                fmt='.2f',
                annot_kws={"size": 8})
                
    plt.title(f'Top {top_n} Feature Correlations (Including Summaries)', fontsize=18, pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    output_img = 'feature_heatmap.png'
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    print(f"Heatmap successfully saved to {output_img}")
    
    # Also save correlations to CSV for easy reviewing
    corr_df = pd.DataFrame({'Feature': correlations.index, 'Correlation_with_Rating': correlations.values})
    corr_df['Absolute_Correlation'] = corr_df['Correlation_with_Rating'].abs()
    corr_df = corr_df.sort_values(by='Absolute_Correlation', ascending=False)
    corr_df.to_csv('feature_correlations.csv', index=False)
    print("Feature correlation data saved to feature_correlations.csv")
    # Generate bar chart list of features
    print("Generating bar chart list...")
    plt.figure(figsize=(12, 10))
    sns.barplot(x='Absolute_Correlation', y='Feature', data=corr_df.head(top_n), palette='viridis', hue='Feature', legend=False)
    plt.title(f'Top {top_n} Features by Absolute Correlation', fontsize=18, pad=20)
    plt.xlabel('Absolute Pearson Correlation (r)')
    plt.ylabel('Feature Name')
    plt.tight_layout()
    bar_img = 'feature_list_bar.png'
    plt.savefig(bar_img, dpi=300, bbox_inches='tight')
    print(f"Bar chart successfully saved to {bar_img}")

if __name__ == "__main__":
    analyze_features('datasets/enriched_movies_sample.csv')
