"""Relance toute l'expérience : python run_all.py

Étapes :
1. Charge les cours nettoyés (data/download.py doit avoir été lancé une fois).
2. Calcule la variance de Garman-Klass.
3. Walk-forward : chaque modèle est réestimé sur tout le passé, puis prévoit
   la période suivante jour par jour (HAR : chaque mois ; PatchTST : chaque année,
   avec early stopping sur les 2 années précédant le test ; naïf : rien à estimer).
4. Écrit les prévisions, les métriques et les figures dans results/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluate import metrics_table
from src.features import build_volatility, load_prices
from src.models.har import HAR
from src.models.naive import Naive
from src.models.patchtst import PatchTST
from src.splits import walk_forward

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

FIRST_TEST = "2017-01-01"
# (modèle, fréquence de réestimation)
MODELS = [(Naive, "YS"), (HAR, "MS"), (PatchTST, "YS")]
REGIMES = {
    "Krach Covid (20/02-30/04/2020)": ("2020-02-20", "2020-04-30"),
    "Année 2022": ("2022-01-01", "2022-12-31"),
}


def run_model(model_cls, freq: str, var: pd.Series) -> pd.DataFrame:
    """Prévisions hors échantillon (log et variance) d'un modèle, en walk-forward."""
    parts = []
    for fold in walk_forward(var.index, first_test=FIRST_TEST, freq=freq):
        model = model_cls().fit(var[fold.fit_mask(var.index)], val_start=fold.val_start)
        log_fc = model.predict(var)[fold.test_mask(var.index)]
        parts.append(pd.DataFrame({
            "log": log_fc,
            "var": np.exp(log_fc + model.bias_correction),
        }))
    return pd.concat(parts)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    vol = build_volatility(load_prices("gspc"))
    var = vol["gk_var"]

    fc = pd.DataFrame({"log_var": vol["log_gk_var"], "var": var}).loc[FIRST_TEST:]
    names = []
    for model_cls, freq in MODELS:
        print(f"{model_cls.name} ...", flush=True)
        out = run_model(model_cls, freq, var)
        name = model_cls.name
        fc[name], fc[f"{name}_var"] = out["log"], out["var"]
        names.append(name)
    fc = fc.dropna()
    fc.to_csv(RESULTS / "forecasts.csv")

    # Tableau global et par régime
    tables = {"Toute la période de test": metrics_table(fc, names)}
    crisis = pd.Series(False, index=fc.index)
    for label, (a, b) in REGIMES.items():
        tables[label] = metrics_table(fc.loc[a:b], names)
        crisis |= (fc.index >= a) & (fc.index <= b)
    tables["Hors crises"] = metrics_table(fc[~crisis], names)
    metrics = pd.concat(tables, names=["Période", "Modèle"])
    metrics.to_csv(RESULTS / "metrics.csv")

    print(f"Période de test : {fc.index.min().date()} -> {fc.index.max().date()} ({len(fc)} jours)\n")
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200, "display.max_columns", 20):
        print(metrics)

    plot_forecasts(fc, names)


def plot_forecasts(fc: pd.DataFrame, names: list[str]) -> None:
    colors = {"Naïf": "#7f8c8d", "HAR": "#1f4e79", "PatchTST": "#d68910"}
    ann = lambda v: np.sqrt(v * 252) * 100  # variance journalière -> vol annualisée en %

    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    ax = axes[0]
    ax.plot(fc.index, ann(fc["var"]), color="#b03a2e", lw=0.4, alpha=0.5, label="Réalisée (Garman-Klass)")
    for n in [n for n in names if n != "Naïf"]:
        ax.plot(fc.index, ann(fc[f"{n}_var"]), color=colors.get(n), lw=0.7, alpha=0.9, label=f"Prévision {n}")
    ax.set_title("Volatilité du S&P 500 : prévisions vs réalité (hors échantillon)")
    ax.set_ylabel("Vol. annualisée (%)")
    ax.legend(loc="upper left")

    z = fc.loc["2020-01-15":"2020-06-30"]
    ax = axes[1]
    ax.plot(z.index, ann(z["var"]), color="#b03a2e", lw=1.2, label="Réalisée")
    for n in names:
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
    main()
