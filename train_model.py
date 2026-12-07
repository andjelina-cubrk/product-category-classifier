# train_model.py
import pandas as pd
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.svm import LinearSVC

# Isti custom transformer kao u notebooku
class NumericFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        return [[len(str(x)), len(str(x).split()), int(any(c.isdigit() for c in str(x)))] for x in X]

def main():
    print("Učitavanje podataka...")
    
    # Putanja do podataka
    data_path = os.path.join('data', 'products.csv')
    df = pd.read_csv(data_path)
    
    # --- OVO JE NEDOSTAJALO: Čišćenje imena kolona ---
    df.columns = df.columns.str.strip().str.lower()
    
    # Sada koristimo očišćena imena (mala slova bez razmaka)
    df = df.dropna(subset=['product title', 'category label'])
    X = df['product title'].astype(str).values
    y = df['category label'].values

    print("Kreiranje i treniranje modela...")
    
    # Pipeline
    features = FeatureUnion([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ('numeric', NumericFeatures())
    ])
    
    pipeline = Pipeline([
        ('features', features),
        # Dodao sam max_iter=5000 da izbegnemo ono upozorenje
        ('classifier', LinearSVC(class_weight='balanced', random_state=42, max_iter=5000))
    ])

    # Treniranje na celom skupu
    pipeline.fit(X, y)

    # Čuvanje
    os.makedirs('models', exist_ok=True)
    model_path = os.path.join('models', 'model.pkl')
    joblib.dump(pipeline, model_path)
    print(f"Uspeh! Model sačuvan u: {model_path}")

if __name__ == "__main__":
    main()
