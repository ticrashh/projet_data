"""Métriques de prévision de volatilité.

- MSE sur le log de la variance.
- QLIKE (Patton, 2011) sur la variance : sigma2 / h - ln(sigma2 / h) - 1,
  nulle si la prévision est parfaite, et plus sévère pour la sous-estimation du risque.
- Test de Diebold-Mariano (1995) avec la correction de petit échantillon de
  Harvey, Leybourne et Newbold (1997) : l'écart de perte entre deux modèles
  est-il significativement différent de zéro ?
"""

import numpy as np
import pandas as pd
from scipy import stats


def mse_log(log_actual: pd.Series, log_forecast: pd.Series) -> float:
    return float(np.mean((log_actual - log_forecast) ** 2))


def qlike(var_actual: pd.Series, var_forecast: pd.Series) -> float:
    return float(np.mean(qlike_loss(var_actual, var_forecast)))


def qlike_loss(var_actual, var_forecast):
    """QLIKE jour par jour (la moyenne donne `qlike`)."""
    ratio = var_actual / var_forecast
    return ratio - np.log(ratio) - 1


def loss_series(forecasts: pd.DataFrame, model: str, loss: str) -> pd.Series:
    """Perte journalière d'un modèle : loss = "MSE" (sur le log) ou "QLIKE" (sur la variance)."""
    if loss == "MSE":
        return (forecasts["log_var"] - forecasts[model]) ** 2
    if loss == "QLIKE":
        return qlike_loss(forecasts["var"], forecasts[f"{model}_var"])
    raise ValueError(f"perte inconnue : {loss}")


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


# --------------------------------------------------------------------------
# Test de Diebold-Mariano
# --------------------------------------------------------------------------

def newey_west_lags(n: int) -> int:
    """Nombre de retards de Newey-West (1994) : floor(4 (T/100)^(2/9))."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def long_run_variance(d: np.ndarray, lags: int) -> float:
    """Variance de long terme de d (noyau de Bartlett, Newey-West 1987)."""
    u = d - d.mean()
    n = len(u)
    lrv = u @ u / n
    for k in range(1, min(lags, n - 1) + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    return float(lrv)


def dm_test(loss_a, loss_b, h: int = 1, lags: int | None = None) -> dict:
    """Test de Diebold-Mariano, H0 : E[L_a - L_b] = 0.

    d_t = L_a,t - L_b,t. Statistique DM = moyenne(d) / sqrt(V / T), où V est la
    variance de long terme de d, estimée par Newey-West (HAC, noyau de Bartlett).
    On utilise un HAC même à h = 1 car les écarts de perte en volatilité sont
    autocorrélés (les grosses erreurs arrivent en grappes). Par défaut
    lags = max(h - 1, floor(4 (T/100)^(2/9))).

    Correction de Harvey, Leybourne et Newbold (1997) : DM est multipliée par
    sqrt((T + 1 - 2h + h(h - 1) / T) / T) et comparée à une loi de Student à T - 1 ddl.

    Lecture : stat < 0 => le modèle a a une perte plus faible (il est meilleur).
    p_value est bilatérale ; p_a_better est la p-valeur unilatérale de H1 : a meilleur que b.
    """
    d = (np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float))
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 3:
        raise ValueError("pas assez d'observations pour un test de Diebold-Mariano")
    if lags is None:
        lags = max(h - 1, newey_west_lags(n))
    lrv = long_run_variance(d, lags)
    if lrv <= 0:  # rare : autocovariances négatives qui dominent
        lrv = long_run_variance(d, h - 1)
    dm = d.mean() / np.sqrt(lrv / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    return {
        "écart moyen": float(d.mean()),
        "stat": float(stat),
        "p_value": float(2 * stats.t.sf(abs(stat), df=n - 1)),
        "p_a_better": float(stats.t.cdf(stat, df=n - 1)),
        "n": n,
        "lags": lags,
    }


def dm_table(forecasts: pd.DataFrame, pairs: list[tuple[str, str]],
             losses: tuple[str, ...] = ("MSE", "QLIKE"), h: int = 1) -> pd.DataFrame:
    """Tests de DM pour chaque paire (a, b) et chaque perte, sur les lignes de `forecasts`.

    Colonne "gagnant" : le modèle à plus faible perte si p < 5 % (bilatéral), sinon "égalité".
    """
    rows = []
    for a, b in pairs:
        for loss in losses:
            res = dm_test(loss_series(forecasts, a, loss), loss_series(forecasts, b, loss), h=h)
            winner = (a if res["stat"] < 0 else b) if res["p_value"] < 0.05 else "égalité"
            rows.append({"Comparaison": f"{a} vs {b}", "Perte": loss, **res, "gagnant": winner})
    return pd.DataFrame(rows).set_index(["Comparaison", "Perte"])
