import pandas as pd

def custom_tokenizer(text):
    if pd.isna(text):
        return []
    return [x.strip() for x in text.split(',')]

def fill_na_text(df):
    return df.fillna('')
