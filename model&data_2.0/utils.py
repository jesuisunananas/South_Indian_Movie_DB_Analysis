import pandas as pd

def custom_tokenizer(text):
    if pd.isna(text):
        return []
    return [x.strip() for x in text.split(',')]

def fill_na_text(df):
    return df.fillna('')

from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class SentenceEmbeddingTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.model = None

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
        
        if isinstance(X, pd.Series):
            texts = X.tolist()
        elif isinstance(X, np.ndarray):
            texts = X.ravel().tolist()
        else:
            texts = list(X)
            
        return self.model.encode(texts, show_progress_bar=False)
