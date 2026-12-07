# Product Category Classifier

Ovaj projekat automatski predviđa kategoriju proizvoda na osnovu njegovog naslova. Razvijen je kao deo ML zadatka za online trgovinu, sa ciljem da ubrza proces unosa proizvoda i smanji mogućnost ljudske greške.

## Struktura projekta

- `data/` - Sadrži `products.csv` skup podataka sa preko 30.000 proizvoda.
- `notebooks/` - Jupyter sveska (`product_analysis.ipynb`) sa kompletnom analizom, inženjeringom karakteristika i evaluacijom modela.
- `models/` - Sačuvan finalni, istrenirani model (`model.pkl`).
- `train_model.py` - Python skripta za treniranje i čuvanje modela.
- `predict_category.py` - Interaktivna Python skripta za testiranje modela u realnom vremenu.
- `requirements.txt` - Lista potrebnih biblioteka.

## Metodologija i odluke

- **Inženjering karakteristika (Feature Engineering):** Pored standardne TF-IDF vektorizacije teksta (unigrami i bigrami), modelu su dodate i numeričke karakteristike iz naslova: dužina naslova, broj reči i prisustvo brojeva (cifara). Ovo pomaže modelu da lakše prepozna specifične modele uređaja (npr. "iPhone 13", "128GB").
- **Izbor modela:** Testirana su tri modela: Logistic Regression, Multinomial Naive Bayes i LinearSVC. **LinearSVC** je izabran kao finalni model jer je pokazao najbolji balans između tačnosti (accuracy) i F1 skora, uz odlično rukovanje velikim brojem različitih kategorija.

## Kako pokrenuti projekat

### 1. Instalacija biblioteka
Preporučuje se korišćenje virtuelnog okruženja. Potrebno je instalirati sledeće biblioteke:
```bash
pip install -r requirements.txt
