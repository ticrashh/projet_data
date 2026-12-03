"""Métriques de prévision de volatilité.

- MSE sur le log de la variance.
- QLIKE (Patton, 2011) sur la variance : sigma2 / h - ln(sigma2 / h) - 1,
  nulle si la prévision est parfaite, et plus sévère pour la sous-estimation du risque.
"""

import numpy as np
import pandas as pd


def mse_log(log_actual: pd.Series, log_forecast: pd.Series) -> float:
    return float(np.mean((log_actual - log_forecast) ** 2))


def qlike(var_actual: pd.Series, var_forecast: pd.Series) -> float:
    ratio = var_actual / var_forecast
    return float(np.mean(ratio - np.log(ratio) - 1))


def metrics_table(forecasts: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """forecasts : colonnes 'log_var', 'var', '<m>' (log) et '<m>_var' pour chaque modèle."""
    rows = {}
    for m in models:
        rows[m] = {
            "MSE (log)": mse_log(forecasts["log_var"], forecasts[m]),
            "QLIKE": qlike(forecasts["var"], forecasts[f"{m}_var"]),
            "n": forecasts[m].notna().sum(),
        }
    table = pd.DataFrame(rows).T
    table["n"] = table["n"].astype(int)
    ref = table.loc[models[0]]
    table["MSE / naïf"] = table["MSE (log)"] / ref["MSE (log)"]
    table["QLIKE / naïf"] = table["QLIKE"] / ref["QLIKE"]
    return table
