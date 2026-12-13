"""Relance toute l'expérience : python run_all.py
(python run_all.py --reuse : relit results/forecasts.csv, ne calcule que les modèles
qui y manquent, puis refait l'évaluation)

Étapes :
1. Charge les cours nettoyés (data/download.py doit avoir été lancé une fois).
2. Calcule la variance de Garman-Klass.
3. Walk-forward : chaque modèle est réestimé sur tout le passé, puis prévoit
   la période suivante jour par jour (HAR : chaque mois ; PatchTST : chaque année,
   avec early stopping sur les 2 années précédant le test ; naïf : rien à estimer).
4. Écrit les prévisions, les métriques et les figures dans results/.
5. Tests de Diebold-Mariano (MSE et QLIKE) entre chaque paire de modèles, sur toute
   la période, par régime, par année et par niveau de volatilité ex ante.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluate import dm_table, metrics_table
from src.features import build_volatility, load_prices, load_vix
from src.models.garch import GARCH, GARCHRaw
from src.models.har import HAR
from src.models.harx import HARReturns, HARVIX, HARX
from src.models.naive import Naive
from src.models.patchtst import PatchTST
from src.models.patchtst_multi import DEFAULT_ASSETS, PatchTSTPretrained
from src.models.patchtst_x import PatchTSTX, PatchTSTXAttention, PatchTSTXWindow
from src.splits import walk_forward

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

FIRST_TEST = "2017-01-01"
# (modèle, fréquence de réestimation)
MODELS = [(Naive, "YS"), (HAR, "MS"), (PatchTST, "YS")]
# Variantes de PatchTST pour une comparaison équitable avec HAR :
# - refit : réentraîné sur train + val (tout le passé) avec le nombre d'époques trouvé
#   par early stopping, au lieu de s'arrêter 2 ans avant le test ;
# - norm globale / RevIN+stats : conservent le niveau de volatilité que RevIN efface.
VARIANTS = [
    (PatchTST.variant("PatchTST refit", refit=True), "YS"),
    (PatchTST.variant("PatchTST refit norm. globale", refit=True, norm="global"), "YS"),
    (PatchTST.variant("PatchTST refit RevIN+stats", refit=True, norm="revin+stats"), "YS"),
    # Réentraînement plus fréquent, plus proche de HAR (réestimé chaque mois) :
    # ~1 h en trimestriel, ~3 h en mensuel sur CPU M2.
    (PatchTST.variant("PatchTST refit trimestriel", refit=True), "QS"),
    (PatchTST.variant("PatchTST refit mensuel", refit=True), "MS"),
]
# Extension 2 du cahier des charges : GARCH(1,1) sur les rendements, réestimé chaque mois.
EXTENSIONS = [(GARCH, "MS"), (GARCHRaw, "MS")]
# HAR + variables exogènes connues la veille : rendements, VIX, puis les deux. Réestimé chaque mois.
EXOGENOUS = [(HARReturns, "MS"), (HARVIX, "MS"), (HARX, "MS")]
# Pré-entraînement (src/models/patchtst_multi.py), plan 2 x 2 + zéro-shot, tous en « refit » annuel :
#   données   : S&P seul / S&P + 8 autres indices (data/download_multi.py)
#   objectif  : supervisé (= PatchTST refit) / auto-supervisé par masquage (SSL)
# ~2 h 30 au total sur CPU (le SSL multi-actifs est le plus long, ~1 h 20).
PRETRAINED = [
    (PatchTSTPretrained.variant("PatchTST SSL multi-actifs", pretrain="ssl"), "YS"),
    (PatchTSTPretrained.variant("PatchTST SSL S&P seul", pretrain="ssl", assets=()), "YS"),
    (PatchTSTPretrained.variant("PatchTST supervisé multi-actifs", pretrain="supervised"), "YS"),
    (PatchTSTPretrained.variant("PatchTST zéro-shot autres indices", pretrain="supervised",
                                include_target=False, finetune=False), "YS"),
]
# PatchTST avec les entrées de HAR-X (rendements et VIX de la veille, en canaux), protocole
# PatchTST refit annuel. Mélange des canaux dans la tête (choix principal) ou dans l'attention.
# « norm. fenêtre » : première version (rendements à l'échelle de la fenêtre), en échec au Covid.
EXOGENOUS_DL = [(PatchTSTXWindow, "YS"), (PatchTSTX, "YS"), (PatchTSTXAttention, "YS")]
ALL_MODELS = MODELS + VARIANTS + EXTENSIONS + PRETRAINED + EXOGENOUS + EXOGENOUS_DL
REGIMES = {
    "Krach Covid (20/02-30/04/2020)": ("2020-02-20", "2020-04-30"),
    "Année 2022": ("2022-01-01", "2022-12-31"),
}
# Paires testées par Diebold-Mariano : (a, b), stat < 0 <=> a meilleur que b
DM_PAIRS = [("PatchTST", "HAR"), ("PatchTST", "Naïf"), ("HAR", "Naïf")]
# Chaque variante contre HAR et contre le PatchTST d'origine ; les autres variantes
# aussi contre « PatchTST refit » (annuel), pour isoler l'effet de chaque changement.
DM_PAIRS_VARIANTS = [(m.name, ref) for m, _ in VARIANTS for ref in ("HAR", "PatchTST")] + \
    [(m.name, VARIANTS[0][0].name) for m, _ in VARIANTS[1:]]
# GARCH contre les autres modèles (PatchTST refit = PatchTST de référence)
DM_PAIRS_GARCH = [("GARCH", "Naïf"), ("GARCH", "HAR"), ("PatchTST refit", "GARCH"),
                  ("PatchTST", "GARCH"), ("GARCH", "GARCH brut")]
# Pré-entraînement : chaque variante contre la référence et HAR, puis les contrastes du plan 2 x 2
_SSL_M, _SSL_S, _SUP_M, _ZS = (m.name for m, _ in PRETRAINED)
DM_PAIRS_PRETRAINED = [(m.name, ref) for m, _ in PRETRAINED for ref in ("PatchTST refit", "HAR")] + [
    (_SSL_M, _SSL_S),   # + autres indices, à objectif SSL fixé
    (_SSL_M, _SUP_M),   # SSL vs supervisé, à données multi-actifs fixées
]
# Variables exogènes : apport de chaque groupe par rapport à HAR, puis HAR-X face aux meilleurs modèles
DM_PAIRS_EXOGENOUS = [(m.name, "HAR") for m, _ in EXOGENOUS] + [
    ("HAR-X", "HAR-R"), ("HAR-X", "HAR-VIX"),  # apport du VIX / des rendements, l'autre étant déjà là
    ("HAR-X", "PatchTST refit"), ("HAR-X", _SUP_M), ("HAR-X", "GARCH"), ("HAR-X", "Naïf"),
]
# PatchTST-X : apport des covariables au réseau, puis face à HAR-X (qui a les mêmes entrées)
DM_PAIRS_EXOGENOUS_DL = [(m.name, ref) for m, _ in EXOGENOUS_DL
                         for ref in ("HAR-X", "PatchTST refit", "HAR", _SUP_M)] + [
    ("PatchTST-X attention croisée", "PatchTST-X"), ("PatchTST-X", "PatchTST-X norm. fenêtre"),
]
VOL_WINDOW = 22  # vol ex ante = moyenne de la variance sur les 22 jours précédents


def run_model(model_cls, freq: str, var: pd.Series, checkpoint: bool = True,
              ret: pd.Series | None = None, exog: pd.DataFrame | None = None) -> pd.DataFrame:
    """Prévisions hors échantillon (log et variance) d'un modèle, en walk-forward.

    Reprise après interruption : les prévisions déjà faites sont enregistrées dans
    results/checkpoints/<modèle>.csv à la fin de chaque année de test. On peut donc
    arrêter le calcul (Ctrl+C) et le relancer : il repart de l'année interrompue.
    """
    ckpt = RESULTS / "checkpoints" / f"{model_cls.name}_{freq}.csv"
    done = pd.read_csv(ckpt, index_col=0, parse_dates=True) if checkpoint and ckpt.exists() else None
    parts = [] if done is None else [done]
    if done is not None:
        print(f"  reprise après le {done.index.max().date()}", flush=True)
    for fold in walk_forward(var.index, first_test=FIRST_TEST, freq=freq):
        if done is not None and fold.test_start <= done.index.max():
            continue
        if fold.test_start.month == 1 and model_cls not in (HAR, Naive):
            print(f"  {pd.Timestamp.now():%H:%M}  {fold.test_start.year}", flush=True)
        fit = fold.fit_mask(var.index)
        if getattr(model_cls, "needs_returns", False):  # GARCH : modèle des rendements
            model = model_cls().fit(var[fit], val_start=fold.val_start, ret=ret[fit])
            log_fc = model.predict(var, ret=ret)[fold.test_mask(var.index)]
        elif getattr(model_cls, "needs_exog", False):  # HAR-X : rendements et VIX
            model = model_cls().fit(var[fit], val_start=fold.val_start, exog=exog[fit])
            log_fc = model.predict(var, exog=exog)[fold.test_mask(var.index)]
        else:
            model = model_cls().fit(var[fit], val_start=fold.val_start)
            log_fc = model.predict(var)[fold.test_mask(var.index)]
        parts.append(pd.DataFrame({
            "log": log_fc,
            "var": np.exp(log_fc + model.bias_correction),
        }))
        is_year_end = fold.test_end.month == 1 or fold.test_end > var.index.max()
        if checkpoint and is_year_end:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            pd.concat(parts).to_csv(ckpt)
    out = pd.concat(parts)
    if checkpoint and ckpt.exists():
        ckpt.unlink()  # modèle terminé : ses prévisions sont dans forecasts.csv
    return out


def main(reuse: bool = False) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    vol = build_volatility(load_prices("gspc"))
    var = vol["gk_var"]
    exog = pd.DataFrame({"ret": vol["ret"], "vix": load_vix(var.index)})

    path = RESULTS / "forecasts.csv"
    names = [m.name for m, _ in ALL_MODELS]
    if reuse and path.exists():
        fc = pd.read_csv(path, index_col="Date", parse_dates=True)
    else:
        fc = pd.DataFrame({"log_var": vol["log_gk_var"], "var": var}).loc[FIRST_TEST:]
    todo = [(m, f) for m, f in ALL_MODELS if m.name not in fc.columns]
    for model_cls, freq in todo:
        print(f"{model_cls.name} ...", flush=True)
        out = run_model(model_cls, freq, var, ret=vol["ret"], exog=exog)
        fc[model_cls.name], fc[f"{model_cls.name}_var"] = out["log"], out["var"]
        fc = fc.dropna()
        fc.index.name = "Date"
        fc.to_csv(path)  # après chaque modèle : un calcul long interrompu n'est pas perdu

    # Tableau global et par régime
    masks = regime_masks(fc.index)
    metrics = pd.concat({k: metrics_table(fc[m], names) for k, m in masks.items()},
                        names=["Période", "Modèle"])
    metrics.to_csv(RESULTS / "metrics.csv")

    print(f"Période de test : {fc.index.min().date()} -> {fc.index.max().date()} ({len(fc)} jours)\n")
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200, "display.max_columns", 20):
        print(metrics)

    dm = diebold_mariano(fc, var)
    dm.to_csv(RESULTS / "diebold_mariano.csv")
    print("\nDiebold-Mariano (HLN, HAC Newey-West) : stat < 0 <=> le 1er modèle est meilleur")
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200,
                           "display.max_columns", 20, "display.max_rows", 200):
        print(dm.drop(columns=["p_a_better", "lags"]))

    plot_forecasts(fc, names)
    har_by_asset()


def har_by_asset(end: str = FIRST_TEST) -> None:
    """Diagnostic : coefficients HAR de chaque indice, estimés avant la période de test.
    Des coefficients proches signifient une dynamique de volatilité proche."""
    rows = {}
    for name in ("gspc", *DEFAULT_ASSETS):
        try:
            var = build_volatility(load_prices(name))["gk_var"]
        except FileNotFoundError:
            continue
        var = var[var.index < end]
        m = HAR().fit(var)
        rows[name] = {**m.params.round(3).to_dict(), "persistance (b_d+b_w+b_m)":
                      round(m.params[["log_rv_d", "log_rv_w", "log_rv_m"]].sum(), 3),
                      "log var moyenne": round(np.log(var).mean(), 2),
                      "écart-type log var": round(np.log(var).std(), 2),
                      "jours": len(var)}
    if len(rows) > 1:
        table = pd.DataFrame(rows).T
        table.index.name = "indice"
        table.to_csv(RESULTS / "multi_assets_har.csv")
        print("\nCoefficients HAR par indice (avant 2017) :")
        print(table.to_string())


def regime_masks(index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Période entière, régimes de crise (REGIMES) et reste (« Hors crises »)."""
    masks = {"Toute la période de test": np.ones(len(index), dtype=bool)}
    crisis = np.zeros(len(index), dtype=bool)
    for label, (a, b) in REGIMES.items():
        masks[label] = (index >= a) & (index <= b)
        crisis |= masks[label]
    masks["Hors crises"] = ~crisis
    return masks


def vol_regime(var: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Niveau de volatilité ex ante (connu la veille) : terciles, sur la période de test,
    de la variance moyenne des VOL_WINDOW jours précédant la date prédite."""
    past = var.rolling(VOL_WINDOW).mean().shift(1).reindex(index)
    return pd.qcut(past, 3, labels=["Vol. ex ante basse", "Vol. ex ante moyenne", "Vol. ex ante haute"])


def diebold_mariano(fc: pd.DataFrame, var: pd.Series) -> pd.DataFrame:
    """Tests de DM par période : globale, régimes, années, terciles de vol ex ante."""
    groups = dict(regime_masks(fc.index))
    for year in sorted(set(fc.index.year)):
        groups[f"Année {year}"] = fc.index.year == year
    regime = vol_regime(var, fc.index)
    for level in regime.cat.categories:
        groups[level] = (regime == level).to_numpy()
    pairs = DM_PAIRS + [p for p in DM_PAIRS_VARIANTS + DM_PAIRS_GARCH + DM_PAIRS_PRETRAINED
                        + DM_PAIRS_EXOGENOUS + DM_PAIRS_EXOGENOUS_DL
                        if p[0] in fc.columns and p[1] in fc.columns]
    return pd.concat({k: dm_table(fc[m], pairs) for k, m in groups.items()},
                     names=["Période"])


def plot_forecasts(fc: pd.DataFrame, names: list[str]) -> None:
    colors = {"Naïf": "#7f8c8d", "HAR": "#1f4e79", "PatchTST": "#d68910", "GARCH": "#1e8449"}
    ann = lambda v: np.sqrt(v * 252) * 100  # variance journalière -> vol annualisée en %

    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    ax = axes[0]
    ax.plot(fc.index, ann(fc["var"]), color="#b03a2e", lw=0.4, alpha=0.5, label="Réalisée (Garman-Klass)")
    for n in [n for n in names if n in ("HAR", "PatchTST")]:
        ax.plot(fc.index, ann(fc[f"{n}_var"]), color=colors.get(n), lw=0.7, alpha=0.9, label=f"Prévision {n}")
    ax.set_title("Volatilité du S&P 500 : prévisions vs réalité (hors échantillon)")
    ax.set_ylabel("Vol. annualisée (%)")
    ax.legend(loc="upper left")

    z = fc.loc["2020-01-15":"2020-06-30"]
    ax = axes[1]
    ax.plot(z.index, ann(z["var"]), color="#b03a2e", lw=1.2, label="Réalisée")
    for n in names:
        if n in colors:
            ax.plot(z.index, ann(z[f"{n}_var"]), color=colors.get(n), lw=1, label=n)
    ax.set_title("Zoom sur le krach Covid de 2020")
    ax.set_ylabel("Vol. annualisée (%)")
    ax.legend(loc="upper right")
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "03_forecasts.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main(reuse="--reuse" in sys.argv)
