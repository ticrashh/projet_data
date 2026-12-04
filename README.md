# Prévision de volatilité : PatchTST face à HAR et au modèle naïf

Projet de la matière « data » (formation IRIS, SeaTech, Université de Toulon).

**Question :** un modèle de deep learning pour séries temporelles (PatchTST) prévoit-il la volatilité
du S&P 500 mieux qu'un modèle économétrique classique (HAR) et qu'une prévision naïve ?

On prévoit la volatilité, pas le prix : le prix est quasi imprévisible, alors que la volatilité a une
forte mémoire (« volatility clustering »). La cible est le logarithme de la volatilité journalière de
Garman-Klass, calculée à partir des cours OHLC. La validation est en walk-forward (aucune fuite du
futur), avec les métriques MSE et QLIKE.

## Résultats (version minimale)

Prévisions hors échantillon à 1 jour, walk-forward de 2017 à fin 2026 (2 493 jours). HAR réestimé
chaque mois, PatchTST réentraîné chaque année (early stopping sur les 2 années précédentes, 5 graines
moyennées). Plus c'est bas, mieux c'est.

| Modèle | MSE (log) | QLIKE | MSE / naïf | QLIKE / naïf |
| --- | --- | --- | --- | --- |
| Naïf | 0,976 | 0,672 | 1,00 | 1,00 |
| HAR | 0,716 | 0,386 | 0,73 | 0,57 |
| PatchTST | 0,724 | 0,395 | 0,74 | 0,59 |

PatchTST bat nettement le naïf (hypothèse 1) et fait jeu égal avec HAR, à environ 1 % près
(hypothèse 2 : à confirmer par un test de Diebold-Mariano). Il fait un peu mieux que HAR en 2017,
2021, 2022 et 2023, un peu moins bien en 2018-2020, 2024 et 2026, notamment pendant le krach Covid. Détail par régime dans
`results/metrics.csv`, par année dans `notebooks/02_pipeline.ipynb`.

![Prévisions vs réalité](results/figures/03_forecasts.png)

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

## Relancer l'expérience

```bash
python run_all.py        # prévisions, métriques et figures dans results/ (~7 min sur CPU, surtout PatchTST)
python -m pytest         # tests anti-fuite (aucune prévision ne voit le futur)
```

## Arborescence

```
├── data/download.py     # téléchargement et nettoyage
├── src/
│   ├── features.py      # Garman-Klass, Parkinson, log
│   ├── splits.py        # walk-forward
│   ├── models/          # naive.py, har.py, patchtst.py
│   └── evaluate.py      # MSE, QLIKE (Diebold-Mariano à venir)
├── tests/               # tests anti-fuite
├── notebooks/           # 01 exploration, 02 pipeline de bout en bout
├── results/             # prévisions, tableaux, figures
└── run_all.py           # relance toute l'expérience
```
