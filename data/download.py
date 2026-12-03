"""Téléchargement et nettoyage des cours journaliers du S&P 500 (^GSPC).

Usage (depuis la racine du projet) :
    python data/download.py
    python data/download.py --ticker ^VIX --start 2000-01-01

Sorties (non versionnées dans Git) :
    data/raw/<nom>_raw.csv        cours bruts tels que renvoyés par yfinance
    data/processed/<nom>.csv      cours nettoyés, prêts pour le calcul de la volatilité
"""

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

OHLC = ["Open", "High", "Low", "Close"]


def download(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Télécharge les cours OHLC journaliers via yfinance."""
    # auto_adjust=False : on garde les prix bruts (un indice n'a ni dividende ni split).
    df = yf.Ticker(ticker).history(start=start, end=end, interval="1d", auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"Aucune donnée reçue pour {ticker} : vérifier la connexion ou le ticker.")
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    cols = OHLC + (["Volume"] if "Volume" in df.columns else [])
    return df[cols]


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Supprime les jours inexploitables et renvoie un rapport des suppressions."""
    report = {"lignes brutes": len(df)}
    df = df.sort_index()

    # 1. Doublons de dates
    dup = df.index.duplicated(keep="last")
    report["dates en double"] = int(dup.sum())
    df = df[~dup]

    # 2. Jours sans cotation : valeurs manquantes
    missing = df[OHLC].isna().any(axis=1)
    report["jours sans cotation (NaN)"] = int(missing.sum())
    df = df[~missing]

    # 3. Prix nuls ou négatifs
    non_positive = (df[OHLC] <= 0).any(axis=1)
    report["prix nuls ou négatifs"] = int(non_positive.sum())
    df = df[~non_positive]

    # 4. Incohérences : plus haut < plus bas
    h_below_l = df["High"] < df["Low"]
    report["High < Low"] = int(h_below_l.sum())
    df = df[~h_below_l]

    # 5. Open ou Close en dehors de [Low, High] (tolérance pour les arrondis)
    tol = 1e-6 * df["Close"]
    outside = (
        (df[["Open", "Close"]].max(axis=1) > df["High"] + tol)
        | (df[["Open", "Close"]].min(axis=1) < df["Low"] - tol)
    )
    report["Open/Close hors de [Low, High]"] = int(outside.sum())
    df = df[~outside]

    # 6. Journées « plates » (High == Low) : le log(H/L) vaut 0, l'estimateur
    #    Garman-Klass donnerait une volatilité nulle ou négative, puis log(0) = -inf.
    flat = np.isclose(df["High"], df["Low"])
    report["journées plates (High == Low)"] = int(flat.sum())
    df = df[~flat]

    # 7. Week-ends (ne devrait pas arriver sur un indice actions)
    weekend = df.index.day_of_week >= 5
    report["week-ends"] = int(weekend.sum())
    df = df[~weekend]

    # 8. Signalement (sans suppression) : sur ^GSPC, yfinance renvoie souvent un
    #    Open égal à la clôture de la veille (presque tous les jours avant 2006,
    #    une partie de 2011-2013). Ce n'est alors pas un vrai prix d'ouverture,
    #    ce qui fausse le terme ln(C/O) de Garman-Klass. On marque ces jours.
    df = df.copy()
    df["open_is_prev_close"] = (df["Open"] - df["Close"].shift()).abs() < 1e-6
    report["(signalé) Open = clôture veille"] = int(df["open_is_prev_close"].sum())

    report["lignes conservées"] = len(df)
    return df, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ticker", default="^GSPC", help="ticker yfinance (défaut : ^GSPC)")
    parser.add_argument("--start", default="2000-01-01", help="date de début AAAA-MM-JJ")
    parser.add_argument("--end", default=date.today().isoformat(), help="date de fin exclue (défaut : aujourd'hui)")
    args = parser.parse_args()

    name = args.ticker.lstrip("^").lower()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Téléchargement de {args.ticker} du {args.start} au {args.end} (exclu)...")
    raw = download(args.ticker, args.start, args.end)
    raw_path = RAW_DIR / f"{name}_raw.csv"
    raw.to_csv(raw_path)
    print(f"  brut      -> {raw_path.relative_to(DATA_DIR.parent)}")

    clean_df, report = clean(raw)
    clean_path = PROCESSED_DIR / f"{name}.csv"
    clean_df.to_csv(clean_path)
    print(f"  nettoyé   -> {clean_path.relative_to(DATA_DIR.parent)}")

    print("\nRapport de nettoyage :")
    for k, v in report.items():
        print(f"  {k:<32} {v}")
    print(f"\nPériode : {clean_df.index.min().date()} -> {clean_df.index.max().date()}")


if __name__ == "__main__":
    main()
