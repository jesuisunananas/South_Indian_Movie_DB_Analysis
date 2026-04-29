import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def main():
    filepath = "datasets/analysis_ready_filled.csv"
    output_img = "datasets/correlation_heatmap.png"
    
    # Load dataset
    df = pd.read_csv(filepath)
    
    # Ensure numerical types
    df['Runtime'] = pd.to_numeric(df['Runtime'], errors='coerce')
    df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
    df['ImdbRating'] = pd.to_numeric(df['ImdbRating'], errors='coerce')
    df['NumberOfRatings'] = pd.to_numeric(df['NumberOfRatings'], errors='coerce')
    
    # Create some extra numerical features from Genre for better analysis
    if 'Genre' in df.columns:
        df['IsAction'] = df['Genre'].str.contains('Action', case=False, na=False).astype(int)
        df['IsDrama'] = df['Genre'].str.contains('Drama', case=False, na=False).astype(int)
        df['IsComedy'] = df['Genre'].str.contains('Comedy', case=False, na=False).astype(int)
        df['IsRomance'] = df['Genre'].str.contains('Romance', case=False, na=False).astype(int)
        df['IsThriller'] = df['Genre'].str.contains('Thriller', case=False, na=False).astype(int)
    
    # Select only numeric columns
    numeric_df = df.select_dtypes(include=['float64', 'int64', 'int32'])
    
    # Calculate correlation matrix
    corr = numeric_df.corr(method='pearson')
    
    # Set up the matplotlib figure
    plt.figure(figsize=(10, 8))
    
    # Draw the heatmap
    sns.heatmap(
        corr, 
        annot=True,        # Show the actual correlation numbers
        cmap='coolwarm',   # Red = positive, Blue = negative correlation
        fmt=".2f",         # 2 decimal places
        linewidths=.5,
        vmin=-1, vmax=1,   # Correlation is always between -1 and 1
        cbar_kws={"shrink": .8}
    )
    
    plt.title('Feature Correlation with IMDb Rating', fontsize=16, pad=20)
    plt.tight_layout()
    
    # Ensure artifact directory exists
    import os
    os.makedirs(os.path.dirname(output_img), exist_ok=True)
    
    # Save the plot
    plt.savefig(output_img, dpi=300)
    print(f"Heatmap saved to {output_img}")

if __name__ == "__main__":
    main()
