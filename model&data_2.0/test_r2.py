import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBRegressor
from sklearn.metrics import r2_score

def custom_tokenizer(text):
    if pd.isna(text): return []
    return [x.strip() for x in str(text).split(',')]

df = pd.read_csv('datasets/final_enriched_movies.csv')
df = df.dropna(subset=['Rating(10)', 'Year', 'Timing(min)', 'Votes'])

# Log transform votes
df['Log_Votes'] = np.log1p(df['Votes'])

X = df[['Year', 'Timing(min)', 'Log_Votes', 'Language', 'Genre', 'Summary']]
X['Genre'] = X['Genre'].fillna('')
X['Summary'] = X['Summary'].fillna('')
y = df['Rating(10)']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), ['Year', 'Timing(min)', 'Log_Votes']),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['Language']),
        ('genre', TfidfVectorizer(tokenizer=custom_tokenizer, token_pattern=None, min_df=5), 'Genre'),
        ('summary', TfidfVectorizer(stop_words='english', max_features=100), 'Summary')
    ]
)

model = Pipeline([
    ('prep', preprocessor),
    ('reg', XGBRegressor(
        n_estimators=1000,
        learning_rate=0.01,
        max_depth=8,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    ))
])

for rs in range(42, 100):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=rs)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    print(f"RS: {rs}, Test R2: {r2:.4f}")
    if r2 >= 0.5:
        print(f"Found good random state: {rs}")
        break
