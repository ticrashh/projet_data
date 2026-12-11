"""HAR-X : HAR augmenté de variables exogènes connues la veille (rendements passés, VIX).

    log RV_t = HAR_{t-1} + c' x_{t-1} + e_t

Deux groupes de régresseurs, évalués séparément puis ensemble :

- rendements (effet de levier, dans l'esprit du LHAR de Corsi et Renò, 2012) : le rendement
  de la veille, sa partie négative, et la partie négative du rendement moyen sur 5 et 22 jours.
  Une baisse augmente la volatilité future plus qu'une hausse de même taille ;
- VIX : log de la variance journalière implicite, log((VIX/100)^2 / 252), à la clôture de la
  veille. C'est la prévision de volatilité à 30 jours du marché des options.

Tout est décalé d'un jour : la ligne t n'utilise que des informations connues à la clôture
de t-1. Spécifications fixées a priori, sans réglage sur la période de test.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.models.har import har_features

TRADING_DAYS = 252


def return_features(ret: pd.Series) -> pd.DataFrame:
    """Rendements (en %) connus à t-1, indexés par la date cible t."""
    r = 100 * ret.shift(1)
    return pd.DataFrame({
        "ret_d": r,
        "ret_neg_d": r.clip(upper=0),
        "ret_neg_w": r.rolling(5).mean().clip(upper=0),
        "ret_neg_m": r.rolling(22).mean().clip(upper=0),
    }, index=ret.index)


def vix_features(vix: pd.Series) -> pd.DataFrame:
    """log de la variance journalière implicite du VIX à t-1, indexé par la date cible t."""
    return pd.DataFrame({"log_vix": np.log((vix / 100) ** 2 / TRADING_DAYS).shift(1)}, index=vix.index)


class HARX:
    """exog : DataFrame aligné sur `var` avec les colonnes "ret" et "vix", datées du jour où
    elles sont observées (NON décalées : c'est le modèle qui les décale)."""
    name = "HAR-X"
    needs_exog = True  # run_all passe aussi exog à fit / predict
    use_returns = True
    use_vix = True

    def __init__(self):
        self.params = None
        self.bias_correction = 0.0

    def features(self, var: pd.Series, exog: pd.DataFrame) -> pd.DataFrame:
        parts = [har_features(var)]
        if self.use_returns:
            parts.append(return_features(exog["ret"]))
        if self.use_vix:
            parts.append(vix_features(exog["vix"]))
        return pd.concat(parts, axis=1)

    def fit(self, var: pd.Series, val_start=None, exog: pd.DataFrame | None = None) -> "HARX":
        if exog is None:
            raise ValueError("HAR-X a besoin des variables exogènes (argument exog)")
        X, y = self.features(var, exog), np.log(var)
        ok = X.notna().all(axis=1) & y.notna()
        res = sm.OLS(y[ok], X[ok]).fit()
        self.params = res.params
        self.bias_correction = 0.5 * res.resid.var()  # même correction que HAR
        return self

    def predict(self, var: pd.Series, exog: pd.DataFrame | None = None) -> pd.Series:
        """Prévision du log de la variance, indexée par la date cible."""
        if exog is None:
            raise ValueError("HAR-X a besoin des variables exogènes (argument exog)")
        return self.features(var, exog) @ self.params


class HARReturns(HARX):
    name = "HAR-R"
    use_vix = False


class HARVIX(HARX):
    name = "HAR-VIX"
    use_returns = False
