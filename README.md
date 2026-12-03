# Prévision de volatilité : PatchTST face à HAR et au modèle naïf

Projet de la matière « data » (formation IRIS, SeaTech, Université de Toulon).

**Question :** un modèle de deep learning pour séries temporelles (PatchTST) prévoit-il la volatilité
du S&P 500 mieux qu'un modèle économétrique classique (HAR) et qu'une prévision naïve ?

On prévoit la volatilité, pas le prix : le prix est quasi imprévisible, alors que la volatilité a une
forte mémoire (« volatility clustering »). La cible est le logarithme de la volatilité journalière de
Garman-Klass, calculée à partir des cours OHLC. La validation est en walk-forward (aucune fuite du
futur), avec les métriques MSE et QLIKE.

> Résultats : à venir.

## Installation

```bash
python3 -m venv ~/.venvs/projet-data
source ~/.venvs/projet-data/bin/activate
pip install -r requirements.txt
```

## Données

```bash
python data/download.py
```

Télécharge les cours journaliers de ^GSPC (2000 → aujourd'hui) avec yfinance, les nettoie (jours sans
cotation, prix nuls, High < Low, Open/Close hors de la fourchette) et écrit :

- `data/raw/gspc_raw.csv` : données brutes ;
- `data/processed/gspc.csv` : données nettoyées.

Ces fichiers ne sont pas versionnés : le script les regénère.

**Attention :** avant 2006 environ (et pour une partie de 2011-2013), le prix d'ouverture de ^GSPC
fourni par yfinance est égal à la clôture de la veille. La colonne `open_is_prev_close` marque ces jours.

## Arborescence

```
├── data/download.py     # téléchargement et nettoyage
├── src/
│   ├── features.py      # Garman-Klass, fenêtres (à venir)
│   ├── splits.py        # walk-forward (à venir)
│   ├── models/          # naive.py, har.py, patchtst.py (à venir)
│   └── evaluate.py      # MSE, QLIKE, Diebold-Mariano (à venir)
├── notebooks/           # exploration et figures
├── results/             # prévisions, tableaux, figures
└── run_all.py           # relance toute l'expérience (à venir)
```
