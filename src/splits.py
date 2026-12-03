"""Découpage walk-forward à fenêtre croissante.

Convention du projet : chaque ligne est indexée par la date qu'on PRÉDIT (date cible).
Les entrées d'une ligne n'utilisent que des informations antérieures à cette date.
Un fold est donc entièrement défini par des intervalles de dates cibles :

    train : [début des données, val_start)
    val   : [val_start, test_start)        (early stopping, hyperparamètres)
    test  : [test_start, test_end)         (prévisions hors échantillon)

Exemple avec le cahier des charges (freq="YS", val_years=2) :
    fold 2017 : train 2000-2014, val 2015-2016, test 2017
    fold 2018 : train 2000-2015, val 2016-2017, test 2018 ...
Les modèles sans hyperparamètres (naïf, HAR) s'entraînent sur train + val.
"""

from dataclasses import dataclass
from typing import Iterator

import pandas as pd


@dataclass(frozen=True)
class Fold:
    val_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp  # exclu

    def train_mask(self, index: pd.DatetimeIndex):
        return index < self.val_start

    def val_mask(self, index: pd.DatetimeIndex):
        return (index >= self.val_start) & (index < self.test_start)

    def fit_mask(self, index: pd.DatetimeIndex):
        """Train + val : tout ce qui précède la période de test."""
        return index < self.test_start

    def test_mask(self, index: pd.DatetimeIndex):
        return (index >= self.test_start) & (index < self.test_end)

    def __str__(self) -> str:
        return f"test {self.test_start.date()} -> {self.test_end.date()} (val depuis {self.val_start.date()})"


def walk_forward(
    index: pd.DatetimeIndex,
    first_test: str = "2017-01-01",
    freq: str = "YS",
    val_years: int = 2,
) -> Iterator[Fold]:
    """Génère les folds walk-forward.

    freq : "YS" pour réentraîner chaque année (PatchTST), "MS" chaque mois (HAR).
    """
    last = index.max() + pd.Timedelta(days=1)
    starts = pd.date_range(first_test, last, freq=freq)
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else last
        yield Fold(
            val_start=start - pd.DateOffset(years=val_years),
            test_start=start,
            test_end=end,
        )
