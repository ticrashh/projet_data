"""Tests anti-fuite : aucune prévision ne doit dépendre d'une information future.

Lancer avec : python -m pytest
"""

import numpy as np
import pandas as pd
import pytest

from src.models.garch import GARCH, GARCHRaw
from src.models.har import HAR, har_features
from src.models.harx import HARReturns, HARVIX, HARX
from src.models.naive import Naive
from src.models.patchtst import PatchTST, PatchTSTConfig, make_windows
from src.models.patchtst_x import CHANNELS, PatchTSTX, PatchTSTXAttention, PatchTSTXWindow, exog_windows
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


def tiny_patchtst(**kw):
    """PatchTST minuscule : le test vérifie la causalité, pas la qualité."""
    return PatchTST(PatchTSTConfig(lookback=32, patch_len=8, stride=4, d_model=16, n_heads=2,
                                   n_layers=1, d_ff=32, max_epochs=2, n_seeds=1, **kw))


PATCHTST_VARIANTS = {
    "patchtst": {},
    "patchtst_refit": {"refit": True},
    "patchtst_global": {"refit": True, "norm": "global"},
    "patchtst_revin_stats": {"refit": True, "norm": "revin+stats"},
}
MODELS = [Naive, HAR] + [lambda kw=kw: tiny_patchtst(**kw) for kw in PATCHTST_VARIANTS.values()]


@pytest.mark.parametrize("make_model", MODELS, ids=["naif", "har", *PATCHTST_VARIANTS])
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


@pytest.mark.parametrize("norm", ["global", "revin+stats"])
def test_global_stats_come_from_fit_data_only(norm, var):
    """Les statistiques globales sont figées au fit, sur les seules données d'entraînement."""
    fit = var[var.index < "2015-01-01"]
    model = tiny_patchtst(refit=True, norm=norm).fit(fit)
    log_fit = np.log(fit)
    for net in model.nets:
        # réentraînement sur train + val : stats sur toutes les cibles disponibles du fit
        assert float(net.mu) == pytest.approx(log_fit.iloc[32:].mean(), rel=1e-4)
        assert float(net.sd) == pytest.approx(log_fit.iloc[32:].std(), rel=1e-3)


def test_refit_uses_train_and_val(var):
    """En mode refit, les réseaux finaux voient aussi la période de validation."""
    model = tiny_patchtst(refit=True).fit(var[var.index < "2015-01-01"], val_start=pd.Timestamp("2013-01-01"))
    assert 1 <= model.n_epochs <= 2
    assert all(len(h["refit_train"]) == model.n_epochs for h in model.history)


@pytest.mark.parametrize("model_cls", [GARCH, GARCHRaw], ids=["garch", "garch_brut"])
def test_garch_ignores_target_day_and_future(model_cls, var):
    """GARCH : choquer les rendements et la variance du jour d et après ne change pas
    la prévision du jour d."""
    rng = np.random.default_rng(1)
    ret = pd.Series(np.sqrt(var) * rng.standard_normal(len(var)), index=var.index)
    d = pd.Timestamp("2020-03-16")
    fit = var.index < "2020-01-01"
    model = model_cls().fit(var[fit], ret=ret[fit])
    before = model.predict(var, ret=ret).loc[d]

    shocked_var, shocked_ret = var.copy(), ret.copy()
    shocked_var[shocked_var.index >= d] *= 50
    shocked_ret[shocked_ret.index >= d] *= 50
    after = model.predict(shocked_var, ret=shocked_ret).loc[d]
    assert before == pytest.approx(after)


@pytest.fixture
def exog(var):
    rng = np.random.default_rng(3)
    noise = rng.standard_normal((2, len(var)))
    return pd.DataFrame({"ret": np.sqrt(var) * noise[0],
                         "vix": 100 * np.sqrt(252 * var) * np.exp(0.1 * noise[1])}, index=var.index)


HARX_MODELS = [HARReturns, HARVIX, HARX]


@pytest.mark.parametrize("model_cls", HARX_MODELS, ids=["har_r", "har_vix", "har_x"])
def test_harx_ignores_target_day_and_future(model_cls, var, exog):
    """HAR-X : choquer la variance, les rendements et le VIX du jour d et après ne change pas
    la prévision du jour d... mais change celle du lendemain (le test a bien de la puissance)."""
    d = pd.Timestamp("2020-03-16")
    fit = var.index < "2020-01-01"
    model = model_cls().fit(var[fit], exog=exog[fit])
    before = model.predict(var, exog=exog)

    shocked = exog.copy()
    shocked.loc[shocked.index >= d, "ret"] = -0.10
    shocked.loc[shocked.index >= d, "vix"] *= 5
    after_exog = model.predict(var, exog=shocked)          # exogènes seules
    shocked_var = var.where(var.index < d, var * 50)
    after_all = model.predict(shocked_var, exog=shocked)   # tout
    assert before.loc[d] == pytest.approx(after_exog.loc[d], rel=1e-12)
    assert before.loc[d] == pytest.approx(after_all.loc[d], rel=1e-12)
    next_day = var.index[var.index.get_loc(d) + 1]
    assert abs(before.loc[next_day] - after_exog.loc[next_day]) > 1e-3


def test_harx_exogenous_features_are_lagged(var, exog):
    """Les régresseurs de la date d valent bien les observations de la veille."""
    X = HARX().features(var, exog)
    d, past = var.index[100], exog.iloc[:100]
    assert X.loc[d, "ret_d"] == pytest.approx(100 * past["ret"].iloc[-1])
    assert X.loc[d, "ret_neg_d"] == pytest.approx(min(100 * past["ret"].iloc[-1], 0))
    assert X.loc[d, "ret_neg_w"] == pytest.approx(min(100 * past["ret"].iloc[-5:].mean(), 0))
    assert X.loc[d, "ret_neg_m"] == pytest.approx(min(100 * past["ret"].iloc[-22:].mean(), 0))
    assert X.loc[d, "log_vix"] == pytest.approx(np.log((past["vix"].iloc[-1] / 100) ** 2 / 252))


def test_load_vix_fills_gaps_with_past_only(tmp_path, monkeypatch):
    """Un jour sans VIX reprend la dernière valeur connue, pas la suivante."""
    from src import features
    days = pd.bdate_range("2020-01-06", periods=4)
    pd.DataFrame({"Close": [10.0, 40.0]}, index=pd.Index(days[[0, 3]], name="Date")).to_csv(tmp_path / "vix_raw.csv")
    monkeypatch.setattr(features, "RAW_DIR", tmp_path)
    assert features.load_vix(days).tolist() == [10.0, 10.0, 10.0, 40.0]


# ---------------------------------------------------------------- pré-entraînement multi-actifs

def tiny_pretrained(panel, **kw):
    from src.models.patchtst_multi import PatchTSTPretrained, PretrainConfig
    cfg = PretrainConfig(lookback=32, patch_len=8, stride=4, d_model=16, n_heads=2, n_layers=1, d_ff=32,
                         max_epochs=2, pretrain_max_epochs=2, probe_epochs=1, n_seeds=1,
                         assets=tuple(panel), **kw)
    return PatchTSTPretrained(cfg, panel=panel)


@pytest.fixture
def panel(var):
    """Deux « autres indices » : des versions bruitées de la série cible, sur des calendriers
    différents (jours fériés propres à chaque place)."""
    rng = np.random.default_rng(2)
    out = {}
    for k, name in enumerate(["idx_a", "idx_b"]):
        v = var * np.exp(0.3 * rng.standard_normal(len(var)))
        out[name] = v.drop(v.index[k::37])
    return out


PRETRAIN_VARIANTS = {
    "ssl_multi": {"pretrain": "ssl"},
    "supervise_multi": {"pretrain": "supervised"},
    "zero_shot": {"pretrain": "supervised", "include_target": False, "finetune": False},
}


@pytest.mark.parametrize("kw", PRETRAIN_VARIANTS.values(), ids=list(PRETRAIN_VARIANTS))
def test_pretraining_ignores_other_assets_after_cutoff(kw, var, panel):
    """Choquer les autres indices à partir du 1er jour de test (et même la veille au soir
    pour les places asiatiques : date >= début du test) ne change ni l'entraînement ni la
    prévision : le panel est coupé à la dernière date d'entraînement du S&P 500."""
    test_start = pd.Timestamp("2015-01-01")
    fit = var[var.index < test_start]
    d = pd.Timestamp("2015-03-16")
    shocked = {k: v.where(v.index < test_start, v * 50) for k, v in panel.items()}
    a = tiny_pretrained(panel, **kw).fit(fit)
    b = tiny_pretrained(shocked, **kw).fit(fit)
    assert a.pretrain_sizes == b.pretrain_sizes
    assert a.predict(var).loc[d] == pytest.approx(b.predict(var).loc[d], rel=1e-6)


def test_pretraining_windows_stop_before_val_start(var, panel):
    """Le pré-entraînement s'arrête à val_start ; la période [val_start, test) ne sert qu'à
    l'early stopping."""
    model = tiny_pretrained(panel, pretrain="ssl")
    fit = var[var.index < "2015-01-01"]
    val_start = pd.Timestamp("2013-01-01")
    Xtr, _, Xva, _ = model._pretrain_windows(fit, val_start)
    n_tr = sum((v.index < val_start).sum() - 32 for v in [*panel.values(), fit])
    n_va = sum(((v.index >= val_start) & (v.index <= fit.index.max())).sum() for v in [*panel.values(), fit])
    assert len(Xtr) == n_tr and len(Xva) == n_va


@pytest.mark.parametrize("kw", PRETRAIN_VARIANTS.values(), ids=list(PRETRAIN_VARIANTS))
def test_pretrained_forecast_ignores_target_day_and_future(kw, var, panel):
    d = pd.Timestamp("2020-03-16")
    model = tiny_pretrained(panel, **kw).fit(var[var.index < "2020-01-01"])
    before = model.predict(var).loc[d]
    shocked = var.copy()
    shocked[shocked.index >= d] *= 50
    assert before == pytest.approx(model.predict(shocked).loc[d])


def test_ssl_mask_hides_values_from_every_patch():
    """Une valeur masquée ne doit apparaître dans aucun patch d'entrée (patchs chevauchants)."""
    import torch
    from src.models.patchtst_multi import block_mask
    m = block_mask(64, 96, 8, 0.4, torch.Generator().manual_seed(0))
    assert m.shape == (64, 96)
    blocks = m.view(64, 12, 8)
    assert (blocks.all(-1) | ~blocks.any(-1)).all()   # blocs entiers alignés sur le pas
    assert (blocks.all(-1).sum(1) == 5).all()          # 40 % de 12 blocs


TINY = dict(lookback=32, patch_len=8, stride=4, d_model=16, n_heads=2, n_layers=1, d_ff=32,
            max_epochs=2, n_seeds=1, refit=True)


@pytest.mark.parametrize("model_cls", [PatchTSTX, PatchTSTXWindow, PatchTSTXAttention],
                         ids=["patchtst_x", "patchtst_x_fenetre", "patchtst_x_attn"])
def test_patchtst_x_ignores_target_day_and_future(model_cls, var, exog):
    """PatchTST-X : choquer variance, rendements et VIX du jour d et après ne change pas la
    prévision du jour d, mais change celle du lendemain (via les canaux exogènes seuls)."""
    d = pd.Timestamp("2020-03-16")
    fit = var.index < "2020-01-01"
    model = model_cls(PatchTSTConfig(**TINY)).fit(var[fit], exog=exog[fit])
    before = model.predict(var, exog=exog)

    shocked = exog.copy()
    shocked.loc[shocked.index >= d, "ret"] = -0.10
    shocked.loc[shocked.index >= d, "vix"] *= 5
    after_exog = model.predict(var, exog=shocked)
    after_all = model.predict(var.where(var.index < d, var * 50), exog=shocked)
    assert before.loc[d] == pytest.approx(after_exog.loc[d], rel=1e-6)
    assert before.loc[d] == pytest.approx(after_all.loc[d], rel=1e-6)
    next_day = var.index[var.index.get_loc(d) + 1]
    assert abs(before.loc[next_day] - after_exog.loc[next_day]) > 1e-4


def test_patchtst_x_windows_use_only_past(var, exog):
    L = 10
    X = exog_windows(var, exog, L)
    d = var.index[200]
    np.testing.assert_allclose(X.loc[d, [f"log_var_lag_{k}" for k in range(L, 0, -1)]],
                               np.log(var.iloc[190:200]))
    np.testing.assert_allclose(X.loc[d, [f"ret_lag_{k}" for k in range(L, 0, -1)]],
                               100 * exog["ret"].iloc[190:200])
    np.testing.assert_allclose(X.loc[d, [f"log_vix_lag_{k}" for k in range(L, 0, -1)]],
                               np.log((exog["vix"].iloc[190:200] / 100) ** 2 / 252))
    assert X.shape[1] == len(CHANNELS) * L


def test_patchtst_x_return_scale_comes_from_fit_data(var, exog):
    """L'échelle des rendements est figée au fit, sur les seules données d'entraînement."""
    fit = var.index < "2015-01-01"
    shocked = exog.copy()
    shocked.loc[~fit, "ret"] *= 100  # le futur ne doit pas compter
    model = PatchTSTX(PatchTSTConfig(**TINY)).fit(var[fit], exog=shocked)
    expected = (100 * exog.loc[fit, "ret"]).std()
    assert model.ret_sd == pytest.approx(expected)
    assert all(float(net.ret_sd) == pytest.approx(expected) for net in model.nets)
