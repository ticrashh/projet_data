"""Tests anti-fuite : aucune prévision ne doit dépendre d'une information future.

Lancer avec : python -m pytest
"""

import numpy as np
import pandas as pd
import pytest

from src.models.har import HAR, har_features
from src.models.naive import Naive
from src.models.patchtst import PatchTST, PatchTSTConfig, make_windows
from src.splits import walk_forward


@pytest.fixture
def var():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2000-01-03", "2026-12-02")
    log_v = np.zeros(len(idx))
    for t in range(1, len(idx)):  # AR(1) sur le log : série persistante
        log_v[t] = 0.95 * log_v[t - 1] + 0.3 * rng.standard_normal()
    return pd.Series(np.exp(log_v - 10), index=idx)


def test_folds_are_chronological(var):
    folds = list(walk_forward(var.index, freq="MS"))
    assert len(folds) > 100
    for f in folds:
        train, test = var.index[f.fit_mask(var.index)], var.index[f.test_mask(var.index)]
        assert train.max() < test.min()
        assert f.val_start < f.test_start
    # Les périodes de test se suivent sans trou ni chevauchement
    tests = [var.index[f.test_mask(var.index)] for f in folds]
    assert sum(len(t) for t in tests) == (var.index >= "2017-01-01").sum()


def tiny_patchtst():
    """PatchTST minuscule : le test vérifie la causalité, pas la qualité."""
    return PatchTST(PatchTSTConfig(lookback=32, patch_len=8, stride=4, d_model=16, n_heads=2,
                                   n_layers=1, d_ff=32, max_epochs=2, n_seeds=1))


@pytest.mark.parametrize("make_model", [Naive, HAR, tiny_patchtst], ids=["naif", "har", "patchtst"])
def test_forecast_ignores_target_day_and_future(make_model, var):
    """Modifier la valeur du jour d et après ne doit pas changer la prévision du jour d."""
    d = pd.Timestamp("2020-03-16")
    model = make_model().fit(var[var.index < "2020-01-01"])
    before = model.predict(var).loc[d]

    shocked = var.copy()
    shocked[shocked.index >= d] *= 50
    after = model.predict(shocked).loc[d]
    assert before == pytest.approx(after)


def test_har_features_use_only_past(var):
    X = har_features(var)
    d = var.index[100]
    past = var.iloc[:100]
    assert X.loc[d, "log_rv_d"] == pytest.approx(np.log(past.iloc[-1]))
    assert X.loc[d, "log_rv_w"] == pytest.approx(np.log(past.iloc[-5:].mean()))
    assert X.loc[d, "log_rv_m"] == pytest.approx(np.log(past.iloc[-22:].mean()))


def test_patchtst_windows_use_only_past(var):
    X = make_windows(np.log(var), lookback=10)
    d = var.index[200]
    expected = np.log(var.iloc[190:200]).to_numpy()  # les 10 jours avant d, du plus ancien au plus récent
    np.testing.assert_allclose(X.loc[d].to_numpy(), expected)
