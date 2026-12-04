"""Marche aléatoire : la volatilité de demain est celle d'aujourd'hui."""

import numpy as np
import pandas as pd


class Naive:
    name = "Naïf"
    # Pas de correction : la prévision de variance est la variance de la veille.
    bias_correction = 0.0

    def fit(self, var: pd.Series, val_start=None) -> "Naive":
        return self  # rien à estimer

    def predict(self, var: pd.Series) -> pd.Series:
        """Prévision du log de la variance, indexée par la date cible."""
        return np.log(var).shift(1)
