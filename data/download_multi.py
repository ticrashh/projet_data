"""Téléchargement des autres indices boursiers pour le pré-entraînement multi-actifs.

Usage (depuis la racine du projet) :
    python data/download_multi.py

Même source (yfinance), même nettoyage et même format que le S&P 500 (data/download.py).
Sorties : data/raw/<nom>_raw.csv, data/processed/<nom>.csv (non versionnées),
et un résumé dans results/multi_assets_data.csv (versionné).

Ces séries ne servent QU'À l'entraînement : au moment de prévoir le S&P 500, le modèle ne
voit que le passé du S&P 500. Le walk-forward coupe chaque indice à la dernière date
d'entraînement du fold (voir src/models/patchtst_multi.py).
"""

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download import PROCESSED_DIR, RAW_DIR, clean, download  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# nom de fichier -> (ticker yfinance, description)
INDICES = {
    "fchi": ("^FCHI", "CAC 40 (France)"),
    "gdaxi": ("^GDAXI", "DAX (Allemagne)"),
    "ftse": ("^FTSE", "FTSE 100 (Royaume-Uni)"),
    "stoxx50e": ("^STOXX50E", "Euro Stoxx 50 (zone euro)"),
    "n225": ("^N225", "Nikkei 225 (Japon)"),
    "hsi": ("^HSI", "Hang Seng (Hong Kong)"),
    "ixic": ("^IXIC", "Nasdaq Composite (États-Unis)"),
    "rut": ("^RUT", "Russell 2000 (États-Unis)"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2000-01-01")
    parser.add_argument("--end", default=date.today().isoformat())
    args = parser.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, (ticker, label) in INDICES.items():
        print(f"{ticker:<11} {label} ...", flush=True)
        try:
            raw = download(ticker, args.start, args.end)
        except Exception as exc:  # un indice manquant ne bloque pas les autres
            print(f"  ÉCHEC : {exc}")
            continue
        raw.to_csv(RAW_DIR / f"{name}_raw.csv")
        df, report = clean(raw)
        df.to_csv(PROCESSED_DIR / f"{name}.csv")
        rows.append({
            "nom": name, "ticker": ticker, "indice": label,
            "début": df.index.min().date(), "fin": df.index.max().date(),
            "jours bruts": report["lignes brutes"], "jours conservés": len(df),
            "journées plates": report["journées plates (High == Low)"],
            "Open = clôture veille (%)": round(100 * df["open_is_prev_close"].mean(), 1),
        })
        print(f"  {len(df)} jours, {df.index.min().date()} -> {df.index.max().date()}")
    summary = pd.DataFrame(rows).set_index("nom")
    out = ROOT / "results" / "multi_assets_data.csv"
    summary.to_csv(out)
    print(f"\nRésumé -> {out.relative_to(ROOT)}")
    print(summary.to_string())


if __name__ == "__main__":
    main()
