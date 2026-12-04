"""Modèle HAR (Corsi, 2009) sur le log de la variance.

    log RV_t = b0 + b_d log RV_{t-1} + b_w log RV^(5)_{t-1} + b_m log RV^(22)_{t-1} + e_t

où RV^(5)_{t-1} et RV^(22)_{t-1} sont les moyennes de la variance sur les 5 et 22
derniers jours connus (jusqu'à t-1 inclus). Estimation par moindres carrés.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm


def har_features(var: pd.Series) -> pd.DataFrame:
    """Régresseurs HAR, indexés par la date cible : n'utilisent que les jours < t."""
    past = var.shift(1)
    return pd.DataFrame({
        "const": 1.0,
        "log_rv_d": np.log(past),
        "log_rv_w": np.log(past.rolling(5).mean()),
        "log_rv_m": np.log(past.rolling(22).mean()),
    }, index=var.index)


class HAR:
    name = "HAR"

    def __init__(self):
        self.params = None
        self.bias_correction = 0.0

    def fit(self, var: pd.Series, val_start=None) -> "HAR":
        X = har_features(var)
        y = np.log(var)
        ok = X.notna().all(axis=1) & y.notna()
        res = sm.OLS(y[ok], X[ok]).fit()
        self.params = res.params
        # exp(E[log]) sous-estime E[variance] : correction log-normale 0.5 * s^2,
        # avec s^2 la variance des résidus d'entraînement (utilisée pour QLIKE).
        self.bias_correction = 0.5 * res.resid.var()
        return self

    def predict(self, var: pd.Series) -> pd.Series:
        """Prévision du log de la variance, indexée par la date cible."""
        return har_features(var) @ self.params
