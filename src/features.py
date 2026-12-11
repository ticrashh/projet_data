"""Calcul de la volatilité journalière à partir des cours OHLC.

Cible du projet : le logarithme de la variance de Garman-Klass,
    sigma2_GK = 1/2 * ln(H/L)^2 - (2 ln 2 - 1) * ln(C/O)^2

La variance de Garman-Klass est toujours strictement positive quand H > L,
car |ln(C/O)| <= ln(H/L) : le log est donc toujours défini.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"

TRADING_DAYS = 252  # jours de bourse par an, pour annualiser


def load_prices(name: str = "gspc") -> pd.DataFrame:
    """Charge les cours nettoyés écrits par data/download.py."""
    path = PROCESSED_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : lancer d'abord `python data/download.py`.")
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def load_vix(index: pd.DatetimeIndex) -> pd.Series:
    """Clôture du VIX, alignée sur les jours de bourse `index`.

    On part des cours bruts (le nettoyage OHLC de data/download.py sert à Garman-Klass, pas
    à une simple clôture). Un jour manquant reprend la dernière valeur connue, jamais la suivante.
    """
    path = RAW_DIR / "vix_raw.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : lancer d'abord `python data/download.py --ticker ^VIX`.")
    close = pd.read_csv(path, index_col="Date", parse_dates=True)["Close"].dropna()
    close = close[~close.index.duplicated(keep="last")].sort_index()
    return close.reindex(close.index.union(index)).ffill().reindex(index).rename("vix")


def log_returns(close: pd.Series) -> pd.Series:
    """Rendements logarithmiques r_t = ln(P_t / P_{t-1})."""
    return np.log(close).diff()


def garman_klass_variance(df: pd.DataFrame) -> pd.Series:
    """Variance journalière de Garman-Klass (Garman et Klass, 1980)."""
    hl = np.log(df["High"] / df["Low"])
    co = np.log(df["Close"] / df["Open"])
    return 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2


def parkinson_variance(df: pd.DataFrame) -> pd.Series:
    """Variance de Parkinson (1980) : n'utilise que H et L, pas l'ouverture.

    Sert de contrôle pour les jours où l'Open de yfinance est douteux.
    """
    return np.log(df["High"] / df["Low"]) ** 2 / (4 * np.log(2))


def annualize(variance: pd.Series) -> pd.Series:
    """Volatilité annualisée (écart-type) à partir d'une variance journalière."""
    return np.sqrt(variance * TRADING_DAYS)


def build_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """Tableau des grandeurs de volatilité utilisées dans le projet.

    Colonnes :
        ret         rendement log journalier
        gk_var      variance de Garman-Klass (cible, en niveau, utile pour QLIKE)
        log_gk_var  log de gk_var (cible prédite par les modèles)
        gk_vol_ann  volatilité Garman-Klass annualisée (pour les figures)
        pk_var      variance de Parkinson (contrôle)
    """
    out = pd.DataFrame(index=df.index)
    out["ret"] = log_returns(df["Close"])
    out["gk_var"] = garman_klass_variance(df)
    out["log_gk_var"] = np.log(out["gk_var"])
    out["gk_vol_ann"] = annualize(out["gk_var"])
    out["pk_var"] = parkinson_variance(df)
    if "open_is_prev_close" in df.columns:
        out["open_is_prev_close"] = df["open_is_prev_close"]

    if not np.isfinite(out["log_gk_var"]).all():
        bad = out.index[~np.isfinite(out["log_gk_var"])]
        raise ValueError(f"log de la variance non fini pour {len(bad)} jours, ex. {list(bad[:3])}")
    return out


if __name__ == "__main__":
    vol = build_volatility(load_prices())
    print(vol.describe().T.round(5))
