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
(hypothèse 2). Il fait un peu mieux que HAR en 2017,
2021, 2022 et 2023, un peu moins bien en 2018-2020, 2024 et 2026, notamment pendant le krach Covid. Détail par régime dans
`results/metrics.csv`, par année dans `notebooks/02_pipeline.ipynb`.

![Prévisions vs réalité](results/figures/03_forecasts.png)

### Tests de Diebold-Mariano

Test sur l'écart de perte journalier, variance HAC de Newey-West et correction de Harvey, Leybourne et
Newbold (1997). Statistique < 0 : le premier modèle est meilleur.

| Comparaison (toute la période) | MSE : stat (p) | QLIKE : stat (p) |
| --- | --- | --- |
| PatchTST vs HAR | +1,09 (0,28) | +1,64 (0,10) |
| PatchTST vs naïf | −10,2 (< 0,001) | −9,9 (< 0,001) |
| HAR vs naïf | −11,4 (< 0,001) | −10,6 (< 0,001) |

Les deux modèles battent le naïf de façon très significative, mais **l'écart entre PatchTST et HAR
n'est pas significatif** : ils font statistiquement jeu égal, quel que soit le nombre de retards du HAC.
Par sous-période (régimes, années, terciles de volatilité ex ante), seuls quelques écarts
PatchTST/HAR passent 5 % (PatchTST en 2017, HAR en 2018 et en volatilité ex ante moyenne), ce qui
reste compatible avec le hasard vu le nombre de tests. Pendant le krach Covid (50 jours), rien n'est
significatif, pas même face au naïf. Détail : `results/diebold_mariano.csv`.

### Extension : GARCH(1,1)

GARCH(1,1) estimé avec `arch` sur les rendements journaliers (moyenne constante, loi normale),
réestimé chaque mois comme HAR, même période de test. GARCH modélise la variance des rendements
clôture-à-clôture (nuit comprise), pas la variance intrajournalière de Garman-Klass : son niveau est
donc décalé. « GARCH » recale ce niveau par une constante estimée sur le passé seulement ; « GARCH brut »
garde la variance conditionnelle telle quelle.

| Modèle | MSE (log) | QLIKE | Covid : MSE / QLIKE | 2022 : MSE / QLIKE |
| --- | --- | --- | --- | --- |
| HAR | 0,716 | 0,386 | 0,888 / 0,492 | 0,618 / 0,315 |
| PatchTST refit | 0,714 | 0,386 | 0,771 / 0,408 | 0,600 / 0,298 |
| GARCH | 0,830 | 0,421 | 1,073 / 0,508 | 0,659 / 0,340 |
| GARCH brut | 1,821 | 0,561 | 2,430 / 0,696 | 1,256 / 0,423 |

GARCH bat le naïf (DM : −4,4 en MSE, −8,1 en QLIKE) mais **HAR et PatchTST battent GARCH**
sur toute la période (GARCH vs HAR : +5,7 en MSE, +3,0 en QLIKE ; PatchTST refit vs GARCH : −5,4 et −2,7,
p < 0,01). Pendant le krach Covid et en 2022, les écarts ne sont pas significatifs. Résultat attendu :
HAR exploite directement la volatilité réalisée, plus informative que les seuls rendements de clôture.

### Extension : pré-entraînement multi-actifs

Question : pré-entraîner PatchTST sur d'autres indices (CAC 40, DAX, FTSE 100, Euro Stoxx 50,
Nikkei 225, Hang Seng, Nasdaq, Russell 2000) puis l'affiner sur le S&P 500 améliore-t-il la prévision ?
Code : `src/models/patchtst_multi.py`, données : `data/download_multi.py`.

Trois phases : pré-entraînement (auto-supervisé par masquage de 40 % des blocs de 8 jours, ou
supervisé), sonde linéaire (tête seule), puis fine-tuning complet sur le S&P 500 et réentraînement sur
train + val, comme « PatchTST refit ». Plan 2 x 2 pour séparer l'effet du masquage (SSL) de celui du
volume de données, plus un test zéro-shot (modèle qui n'a jamais vu le S&P 500) :

| | S&P 500 seul | S&P 500 + 8 indices |
| --- | --- | --- |
| Supervisé | PatchTST refit (référence) | PatchTST supervisé multi-actifs |
| SSL puis fine-tuning | PatchTST SSL S&P seul | PatchTST SSL multi-actifs |

Walk-forward strict : pour chaque année de test, tous les indices sont coupés à la veille du premier
jour de test, et le pré-entraînement s'arrête au début de la validation. Les hyperparamètres du
pré-entraînement (masque 40 %, sonde 5 époques, taux 2e-4 au fine-tuning) sont fixés a priori, sans
réglage sur le test. `results/multi_assets_har.csv` compare les coefficients HAR des indices.

Résultats (2017-2026, 2 493 jours ; DM = Diebold-Mariano, stat < 0 : le 1er modèle est meilleur) :

| Modèle | MSE (log) | QLIKE | Covid : MSE / QLIKE | 2022 : MSE / QLIKE |
| --- | --- | --- | --- | --- |
| HAR | 0,716 | 0,386 | 0,888 / 0,492 | 0,618 / 0,315 |
| PatchTST refit (référence) | 0,714 | 0,386 | 0,771 / 0,408 | 0,600 / 0,298 |
| PatchTST SSL S&P seul | 0,715 | 0,388 | 0,875 / 0,465 | 0,606 / 0,299 |
| PatchTST supervisé multi-actifs | **0,709** | **0,383** | 0,726 / **0,372** | 0,615 / 0,302 |
| PatchTST SSL multi-actifs | 0,710 | 0,384 | **0,725** / 0,398 | 0,625 / 0,304 |
| PatchTST zéro-shot autres indices | 0,719 | 0,390 | 0,857 / 0,447 | 0,612 / 0,311 |

- **Plus de données : gain faible, surtout en crise.** Ajouter les 8 indices fait baisser la MSE d'environ 0,7 % (supervisé multi-actifs vs refit : DM −1,70, p = 0,09 ; non significatif sur toute la période). Le gain se concentre dans les périodes agitées : krach Covid (MSE 0,73 contre 0,77, et le supervisé multi-actifs bat HAR en QLIKE, p = 0,02) et 2018 (p < 0,05). En 2022, les variantes multi-actifs font un peu moins bien.
- **Le masquage (SSL) n'apporte rien.** À données égales, SSL et supervisé font jeu égal (S&P seul : +0,37, p = 0,71 ; multi-actifs : +0,41, p = 0,68). Sur le S&P seul, le SSL fait même moins bien pendant le Covid (p = 0,04).
- **Les indices partagent la même dynamique.** Le modèle zéro-shot, qui n'a jamais vu le S&P 500, fait jeu égal avec HAR (p = 0,68) et avec PatchTST refit (p = 0,34). Les coefficients HAR avant 2017 sont proches d'un indice à l'autre (persistance 0,87 à 0,95, poids mensuel ≈ 0,37 partout), un peu moins persistants pour les places asiatiques.
- Limites : vu le nombre de tests par sous-période, quelques p < 5 % peuvent être dus au hasard ; le Covid ne compte que 50 jours. FTSE (95 % des jours) et Russell 2000 (23 %) ont un Open égal à la clôture de la veille, donc une variance de Garman-Klass plus bruitée. Hyperparamètres du pré-entraînement non réglés.

### Extension : HAR-X (rendements passés et VIX)

Question : les rendements passés et le VIX améliorent-ils HAR, avant de les ajouter à PatchTST ?
Code : `src/models/harx.py`. Même régression linéaire que HAR, réestimée chaque mois, avec en plus
des variables connues à la clôture de la veille, fixées a priori :

- **rendements** (HAR-R) : rendement de la veille, sa partie négative, et partie négative du rendement
  moyen sur 5 et 22 jours (effet de levier) ;
- **VIX** (HAR-VIX) : log de la variance implicite du VIX ; **HAR-X** combine les deux.

| Modèle | MSE (log) | QLIKE | Covid : MSE / QLIKE | 2022 : MSE / QLIKE |
| --- | --- | --- | --- | --- |
| HAR | 0,716 | 0,386 | 0,888 / 0,492 | 0,618 / 0,315 |
| PatchTST refit | 0,714 | 0,386 | 0,771 / 0,408 | 0,600 / 0,298 |
| PatchTST supervisé multi-actifs | 0,709 | 0,383 | 0,726 / 0,372 | 0,615 / 0,302 |
| HAR-R | 0,671 | 0,358 | 0,810 / 0,406 | 0,561 / 0,282 |
| HAR-VIX | 0,669 | 0,345 | **0,589** / **0,311** | 0,537 / 0,266 |
| HAR-X | **0,649** | **0,337** | 0,721 / 0,371 | **0,525** / **0,260** |

- **Les deux variables aident nettement.** HAR-X réduit la MSE de 9 % et le QLIKE de 13 % par rapport
  à HAR (DM : −5,9 et −5,3, p < 0,001). Il bat aussi PatchTST refit (−5,4 et −4,9) et le multi-actifs
  (−5,0 et −4,8), tous deux sans variable exogène.
- **Elles sont complémentaires.** HAR-X bat HAR-R (p = 0,003 en MSE) et HAR-VIX (p < 0,001 en MSE, 0,01 en QLIKE).
- **Covid : pas de conclusion.** Sur 50 jours, aucun écart face à HAR n'est significatif à 5 %. HAR-VIX y a les
  plus faibles erreurs ; y ajouter les rendements les augmente (écart non significatif).
- Comparer HAR-X à PatchTST mesure ici l'apport des variables, pas celui de l'architecture : il faut
  donner les mêmes entrées à PatchTST pour trancher.

### Extension : PatchTST-X (mêmes entrées que HAR-X)

Question : à entrées égales, PatchTST exploite-t-il mieux les rendements et le VIX que HAR-X,
par exemple grâce à des non-linéarités en crise ? Code : `src/models/patchtst_x.py`.

- **Entrées** : trois canaux sur les 96 derniers jours, tous connus la veille : log de la variance
  de Garman-Klass, log de la variance implicite du VIX, rendement journalier. Le réseau voit les
  séries brutes, pas les agrégats de HAR-X ; l'information disponible contient celle de HAR-X.
- **Intégration des covariables** (choix fixé a priori) : chaque canal passe seul dans le même
  encodeur (indépendance des canaux, comme le PatchTST d'origine), avec un embedding de canal ;
  la tête linéaire mélange les représentations des trois canaux. C'est HAR-X avec des
  régresseurs appris. Variante de contrôle : **attention croisée**, où les patchs des trois canaux
  forment une seule séquence.
- **Normalisation** : RevIN sur la cible ; le VIX est normalisé avec les statistiques de la cible
  (même unité, on garde l'écart variance implicite / réalisée) ; les rendements sont divisés par
  leur écart-type sur l'entraînement, figé au fit.
- **Protocole** : celui de PatchTST refit (mêmes hyperparamètres, 5 graines, early stopping puis
  réentraînement sur train + val, chaque année). Tests anti-fuite : choquer variance, rendements
  et VIX à partir du jour d ne change pas la prévision de d mais change celle de d+1 ; l'échelle
  des rendements ne dépend que des données d'entraînement.

| Modèle | MSE (log) | QLIKE | Covid : MSE / QLIKE | 2022 : MSE / QLIKE |
| --- | --- | --- | --- | --- |
| HAR | 0,716 | 0,386 | 0,888 / 0,492 | 0,618 / 0,315 |
| PatchTST refit | 0,714 | 0,386 | 0,771 / 0,408 | 0,600 / 0,298 |
| HAR-X | 0,649 | **0,337** | **0,721** / **0,371** | **0,525** / **0,260** |
| PatchTST-X | 0,651 | 0,346 | 0,922 / 0,424 | 0,563 / 0,268 |
| PatchTST-X attention croisée | **0,646** | 0,343 | 0,907 / 0,401 | 0,557 / 0,267 |
| PatchTST-X norm. fenêtre (1re version) | 0,733 | 0,383 | 3,733 / 1,389 | 0,545 / 0,269 |

- **Les covariables servent autant au réseau qu'à HAR.** PatchTST-X réduit la MSE de 9 % et le QLIKE
  de 10 % par rapport à PatchTST refit (p < 0,001), le même gain que HAR-X face à HAR.
- **Mais pas mieux que HAR-X.** Sur toute la période, égalité (MSE p = 0,79, QLIKE p = 0,13). En crise,
  c'est HAR-X qui l'emporte : Covid MSE 0,72 contre 0,92 (p = 0,04), 2022 MSE 0,525 contre 0,563
  (p = 0,02), QLIKE non significatif. Aucune trace de non-linéarité utile que la régression raterait.
- **Mélanger les canaux dans l'attention ne change rien** (MSE p = 0,09, QLIKE p = 0,18 face à PatchTST-X).
- **Première version en échec, corrigée après avoir vu le test.** Elle divisait chaque rendement par
  la volatilité de sa fenêtre : après un mois de février calme, les chutes de mars 2020 valaient 15 à
  20 de ces unités, bien au-delà de l'entraînement, et le réseau prévoyait des variances absurdes
  (MSE Covid 3,7). Avec une échelle fixe, mars 2020 ressemble à 2008. Cette correction a été décidée
  au vu de la période de test : le résultat de PatchTST-X est donc légèrement optimiste, ce qui ne
  change pas la conclusion (il ne bat pas HAR-X). Elle illustre la fragilité d'un réseau face à des
  entrées hors distribution, là où une régression linéaire reste raisonnable.

## Installation

```bash
python3 -m venv ~/.venvs/projet-data
source ~/.venvs/projet-data/bin/activate
pip install -r requirements.txt
```

## Données

```bash
python data/download.py
python data/download.py --ticker ^VIX   # VIX, pour HAR-X
python data/download_multi.py   # autres indices, pour le pré-entraînement multi-actifs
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
python run_all.py          # prévisions, métriques, Diebold-Mariano et figures dans results/ (~7 min sur CPU)
python run_all.py --reuse  # relit results/forecasts.csv et ne refait que l'évaluation (quelques secondes)
python -m pytest           # tests anti-fuite et tests du Diebold-Mariano
```

## Arborescence

```
├── data/download.py     # téléchargement et nettoyage (download_multi.py : autres indices)
├── src/
│   ├── features.py      # Garman-Klass, Parkinson, log
│   ├── splits.py        # walk-forward
│   ├── models/          # naive.py, har.py, harx.py, garch.py, patchtst.py, patchtst_multi.py, patchtst_x.py
│   └── evaluate.py      # MSE, QLIKE, test de Diebold-Mariano
├── tests/               # tests anti-fuite, tests du Diebold-Mariano
├── notebooks/           # 01 exploration, 02 pipeline de bout en bout
├── results/             # prévisions, tableaux, figures
└── run_all.py           # relance toute l'expérience
```
