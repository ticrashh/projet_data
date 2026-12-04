"""Tests du test de Diebold-Mariano (src/evaluate.py)."""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import dm_table, dm_test, long_run_variance, loss_series, qlike


def test_hln_formula_without_autocorrelation_correction():
    """Avec lags = 0 et h = 1 : DM = moyenne / (écart-type / sqrt(T)), puis facteur HLN."""
    rng = np.random.default_rng(1)
    d = rng.normal(0.1, 1, 300)
    res = dm_test(d, np.zeros_like(d), h=1, lags=0)
    n = len(d)
    dm = d.mean() / np.sqrt(np.var(d) / n)
    assert res["stat"] == pytest.approx(dm * np.sqrt((n - 1) / n))
    assert res["écart moyen"] == pytest.approx(d.mean())


def test_long_run_variance_bartlett():
    d = np.array([1.0, -1.0, 2.0, 0.5, -0.5])
    u = d - d.mean()
    g0, g1 = u @ u / 5, u[1:] @ u[:-1] / 5
    assert long_run_variance(d, 1) == pytest.approx(g0 + 2 * 0.5 * g1)


def test_equal_models_not_rejected_and_better_model_detected():
    rng = np.random.default_rng(2)
    a, b = rng.chisquare(1, 2000), rng.chisquare(1, 2000)
    assert dm_test(a, b)["p_value"] > 0.01
    res = dm_test(0.8 * a, a)
    assert res["stat"] < 0 and res["p_value"] < 1e-6 and res["p_a_better"] < 1e-6


def test_size_under_autocorrelated_null():
    """Sous H0 avec des écarts AR(1), le HAC garde un taux de rejet proche de 5 %."""
    rng = np.random.default_rng(3)
    rejections = 0
    for _ in range(300):
        e = rng.standard_normal(1000)
        d = np.zeros(1000)
        for t in range(1, 1000):
            d[t] = 0.5 * d[t - 1] + e[t]
        rejections += dm_test(d, np.zeros(1000))["p_value"] < 0.05
    assert rejections / 300 < 0.10


def test_antisymmetry_and_table():
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2020-01-01", periods=500)
    log_var = pd.Series(rng.normal(-10, 1, 500), index=idx)
    fc = pd.DataFrame({"log_var": log_var, "var": np.exp(log_var)})
    for name, noise in [("A", 0.3), ("B", 1.0)]:
        fc[name] = log_var + rng.normal(0, noise, 500)
        fc[f"{name}_var"] = np.exp(fc[name])
    assert loss_series(fc, "A", "QLIKE").mean() == pytest.approx(qlike(fc["var"], fc["A_var"]))
    ab = dm_test(loss_series(fc, "A", "MSE"), loss_series(fc, "B", "MSE"))
    ba = dm_test(loss_series(fc, "B", "MSE"), loss_series(fc, "A", "MSE"))
    assert ab["stat"] == pytest.approx(-ba["stat"]) and ab["p_value"] == pytest.approx(ba["p_value"])
    table = dm_table(fc, [("A", "B")])
    assert list(table.index) == [("A vs B", "MSE"), ("A vs B", "QLIKE")]
    assert (table["gagnant"] == "A").all()
