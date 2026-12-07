"""Modèle GARCH(1,1) (Bollerslev, 1986) sur les rendements journaliers.

    r_t = mu + e_t,   e_t = sqrt(h_t) z_t,   z_t ~ N(0, 1)
    h_t = omega + alpha e_{t-1}^2 + beta h_{t-1}

h_t ne dépend que des rendements jusqu'à t-1 : c'est la prévision à un jour de la
variance du jour t. Estimation par (quasi-)maximum de vraisemblance avec `arch`.

Différence avec les autres modèles : GARCH modélise la variance des rendements
clôture-à-clôture, alors que la cible du projet est la variance de Garman-Klass
(intrajournalière, sans le saut de la nuit). Les deux n'ont pas le même niveau.
Deux versions sont donc évaluées :

- « GARCH brut » : la prévision est h_t telle quelle ;
- « GARCH » : h_t est recalée sur le niveau de la cible, avec un décalage constant
  estimé sur l'échantillon d'entraînement uniquement :
      log prévision = log h_t + c,   c = moyenne(log RV_GK - log h) sur le passé.
  C'est l'équivalent, pour GARCH, de la constante de HAR (pente fixée à 1).
"""

import numpy as np
import pandas as pd
from arch import arch_model

SCALE = 100.0  # rendements en % : l'optimiseur de `arch` converge mieux


class GARCH:
    name = "GARCH"
    needs_returns = True  # run_all passe aussi les rendements à fit / predict
    calibrate = True

    def __init__(self):
        self.params = None
        self.offset = 0.0
        self.bias_correction = 0.0

    @staticmethod
    def _model(ret: pd.Series):
        return arch_model(ret.dropna() * SCALE, mean="Constant", vol="GARCH", p=1, q=1, dist="normal")

    def conditional_variance(self, ret: pd.Series) -> pd.Series:
        """h_t (variance journalière, en unités de rendement) avec les paramètres estimés,
        filtrée sur toute la série : h_t n'utilise que les rendements < t."""
        res = self._model(ret).fix(self.params)
        h = (res.conditional_volatility / SCALE) ** 2
        return h.reindex(ret.index)

    def fit(self, var: pd.Series, val_start=None, ret: pd.Series | None = None) -> "GARCH":
        if ret is None:
            raise ValueError("GARCH a besoin des rendements (argument ret)")
        res = self._model(ret).fit(disp="off", options={"maxiter": 500})
        self.params = res.params
        if self.calibrate:
            gap = (np.log(var) - np.log(self.conditional_variance(ret))).dropna()
            self.offset = float(gap.mean())
            # Même correction log-normale que HAR pour repasser du log à la variance.
            self.bias_correction = 0.5 * float(gap.var())
        return self

    def predict(self, var: pd.Series, ret: pd.Series | None = None) -> pd.Series:
        """Prévision du log de la variance, indexée par la date cible."""
        if ret is None:
            raise ValueError("GARCH a besoin des rendements (argument ret)")
        return np.log(self.conditional_variance(ret)) + self.offset


class GARCHRaw(GARCH):
    """GARCH sans recalage : la variance prévue est h_t telle quelle."""
    name = "GARCH brut"
    calibrate = False
