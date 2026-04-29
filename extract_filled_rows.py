import pandas as pd
import os

def main():
    input_file = "datasets/analysis_ready_unfilled.csv"
    output_file = "datasets/analysis_ready_filled.csv"
    
    if not os.path.exists(input_file):
        # Fallback in case the user meant analysis_ready.csv
        input_file = "datasets/analysis_ready.csv"
        if not os.path.exists(input_file):
            print(f"Error: Neither 'analysis_ready_unfilled.csv' nor 'analysis_ready.csv' found.")
            return

    print(f"Loading {input_file}...")
    df = pd.read_csv(input_file)
    
    # Drop any row that contains at least one NaN/null value
    df_filled = df.dropna()
    
    # Save the completely filled rows to a new CSV
    df_filled.to_csv(output_file, index=False)
    print(f"Successfully extracted completely filled rows.")
    print(f"Total rows before: {len(df)}")
    print(f"Total rows after: {len(df_filled)}")
    print(f"Saved to: {output_file}")

if __name__ == "__main__":
    main()
