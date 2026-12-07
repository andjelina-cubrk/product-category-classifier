# Product Category Classifier

Ovaj projekat automatski predviđa kategoriju proizvoda na osnovu njegovog naslova. Razvijen kao deo ML zadatka za online trgovinu.

## Struktura projekta
- `data/` - Sadrži `products.csv` skup podataka.
- `notebooks/` - Jupyter sveska sa analizom, inženjeringom karakteristika i evaluacijom modela.
- `models/` - Sačuvan finalni model (`model.pkl`).
- `train_model.py` - Skript za treniranje modela.
- `predict_category.py` - Interaktivni skript za testiranje modela.

## Kako pokrenuti projekat

### 1. Instalacija biblioteka
Potrebno je instalirati sledeće biblioteke (ili pokrenuti `pip install -r requirements.txt`):
```bash
pip install pandas scikit-learn joblib matplotlib seaborn jupyter
