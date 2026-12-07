# predict_category.py
import joblib
import os
import sys
from sklearn.base import BaseEstimator, TransformerMixin

# Ova klasa MORA biti ovde da bi joblib uspešno učitao model,
# jer je model treniran sa ovom custom klasom.
class NumericFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        return [[len(str(x)), len(str(x).split()), int(any(c.isdigit() for c in str(x)))] for x in X]

def main():
    model_path = os.path.join('models', 'model.pkl')
    
    # Provera da li model postoji
    if not os.path.exists(model_path):
        print(f"Greška: Model nije pronađen na putanji {model_path}.")
        print("Molim vas pokrenite 'python train_model.py' prvo.")
        sys.exit(1)

    print("Učitavanje modela...")
    model = joblib.load(model_path)
    
    print("\n" + "="*50)
    print(" SISTEM ZA PREDIKCIJU KATEGORIJE PROIZVODA ")
    print("="*50)
    print("Unesite naziv proizvoda (ili 'exit' za izlaz).\n")

    while True:
        try:
            title = input("Naziv proizvoda> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nIzlaz...")
            break

        if title.lower() in ['exit', 'quit', 'izlaz']:
            print("Doviđenja!")
            break

        if not title:
            continue

        # Predikcija
        prediction = model.predict([title])[0]
        
        print(f"--> Predviđena kategorija: {prediction.upper()}\n")

if __name__ == "__main__":
    main()
