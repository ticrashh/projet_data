"""PatchTST-X : PatchTST avec les mêmes variables exogènes que HAR-X (rendements, VIX).

Entrée : trois canaux sur les L derniers jours connus (jours < t), tous décalés d'un jour
comme dans HAR-X :

    canal 0 : log de la variance de Garman-Klass (la cible) ;
    canal 1 : log de la variance journalière implicite du VIX, log((VIX/100)^2 / 252) ;
    canal 2 : rendement journalier (en %).

Le réseau voit les 96 derniers rendements et VIX bruts, pas les agrégats de HAR-X
(moyennes 5 / 22 jours, parties négatives) : c'est à lui d'en tirer l'effet de levier et
d'éventuelles non-linéarités. L'information disponible contient celle de HAR-X.

Intégration des covariables (choix fixé a priori) :

    patchs par canal --Linear partagée--> tokens + position + embedding de canal
      --> encodeur Transformer PARTAGÉ, appliqué à chaque canal séparément
      --> aplatissement des C canaux (C * N * d) --Linear--> log variance de t

Le mélange des canaux se fait dans la tête linéaire, pas dans l'attention :
- on garde le biais inductif de PatchTST (indépendance des canaux, Nie et al., 2023), qui
  généralise mieux que le mélange dans leurs essais, avec ~4 000 jours d'entraînement ;
- la tête combine linéairement des représentations non linéaires de chaque canal : c'est
  HAR-X (combinaison linéaire de passé de la cible, rendements et VIX) avec des
  régresseurs appris. L'asymétrie des rendements ou l'effet d'un VIX élevé peuvent y
  apparaître sans être imposés.
La variante mix="attention" met les patchs des trois canaux dans une même séquence
(attention croisée entre canaux) pour vérifier ce choix.

Normalisation (RevIN sur la cible, comme PatchTST refit) :
- canal 0 : RevIN de la fenêtre (moyenne m, écart-type s), sortie dénormalisée ;
- canal 1 : (log VIX - m) / s avec les statistiques DE LA CIBLE, car même unité. On garde
  l'écart entre variance implicite et réalisée (prime de variance), que normaliser le VIX
  par ses propres statistiques effacerait ;
- canal 2 : rendement (en %) divisé par l'écart-type des rendements des données
  d'entraînement, figé au fit (ret_scale="global"). Les valeurs extrêmes d'un krach
  ressemblent alors à celles de 2008, vues à l'entraînement.
Rien ne vient du futur : m et s sont ceux de la fenêtre, déjà connue ; l'échelle des
rendements vient des seules données d'entraînement.

Première version, conservée pour mémoire (ret_scale="window", « PatchTST-X norm. fenêtre ») :
rendement / exp(m / 2), en écarts-types typiques de la fenêtre. Échec constaté sur le test :
après un mois calme, les rendements de mars 2020 valent 15 à 20 de ces écarts-types, hors
de tout ce que le réseau a vu, et il prévoit des variances absurdes (MSE Covid 3,7 contre
0,7 pour HAR-X). Correction faite après avoir vu ce résultat : à lire comme telle.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.models.patchtst import PatchEmbedding, PatchTST, PatchTSTConfig, RevIN, make_windows

TRADING_DAYS = 252
CHANNELS = ("log_var", "log_vix", "ret")


def exog_windows(var: pd.Series, exog: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Fenêtres des 3 canaux indexées par la date cible t (colonnes : canal puis retard).

    exog : colonnes "ret" et "vix", datées du jour où elles sont observées (non décalées).
    La ligne t ne contient que des valeurs des jours t-L à t-1.
    """
    series = {
        "log_var": np.log(var),
        "log_vix": np.log((exog["vix"] / 100) ** 2 / TRADING_DAYS),
        "ret": 100 * exog["ret"],
    }
    parts = []
    for name in CHANNELS:
        w = make_windows(series[name].reindex(var.index), lookback)
        w.columns = [f"{name}_{c}" for c in w.columns]
        parts.append(w)
    return pd.concat(parts, axis=1)


class PatchTSTXNet(nn.Module):
    def __init__(self, cfg: PatchTSTConfig, n_channels: int = len(CHANNELS), mix: str = "head",
                 ret_sd: float | None = None, horizon: int = 1):
        """ret_sd : écart-type des rendements (%) à l'entraînement ; None = échelle de la fenêtre."""
        super().__init__()
        if mix not in ("head", "attention"):
            raise ValueError(f"mix inconnu : {mix}")
        if cfg.norm != "revin":
            raise ValueError("PatchTST-X n'existe qu'avec norm='revin'")
        self.C, self.L, self.mix = n_channels, cfg.lookback, mix
        self.ret_global = ret_sd is not None
        self.register_buffer("ret_sd", torch.tensor(float(ret_sd or 1.0)))
        self.revin = RevIN()
        self.embed = PatchEmbedding(cfg)  # partagé entre canaux
        self.channel = nn.Parameter(torch.randn(n_channels, 1, cfg.d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model, nhead=cfg.n_heads, dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers, enable_nested_tensor=False)
        self.head_drop = nn.Sequential(nn.Flatten(start_dim=1), nn.Dropout(cfg.head_dropout))
        self.head_out = nn.Linear(n_channels * cfg.n_patches * cfg.d_model, horizon)

    def normalize(self, x):  # (B, C*L) -> (B, C, L)
        x = x.view(-1, self.C, self.L)
        target = self.revin.normalize(x[:, 0])
        m, s = self.revin.mean, self.revin.std
        vix = (x[:, 1] - m) / s
        ret = x[:, 2] / self.ret_sd if self.ret_global else x[:, 2] / torch.exp(m / 2)
        return torch.stack([target, vix, ret], dim=1)

    def forward(self, x):  # (B, C*L) -> (B, H)
        z = self.normalize(x)
        B, C, L = z.shape
        tok = self.embed(z.reshape(B * C, L)).view(B, C, -1, self.channel.shape[-1]) + self.channel
        N, d = tok.shape[2], tok.shape[3]
        if self.mix == "head":  # chaque canal encodé seul, poids partagés
            h = self.encoder(tok.reshape(B * C, N, d)).view(B, C, N, d)
        else:  # une seule séquence de C * N patchs : attention entre canaux
            h = self.encoder(tok.reshape(B, C * N, d))
        return self.revin.denormalize(self.head_out(self.head_drop(h)))


class PatchTSTX(PatchTST):
    """Même protocole que PatchTST refit (early stopping, réentraînement sur train + val,
    5 graines, réentraînement annuel), avec rendements et VIX en entrée."""

    name = "PatchTST-X"
    needs_exog = True  # run_all passe exog à fit / predict
    mix = "head"
    ret_scale = "global"  # "global" | "window"

    def __init__(self, cfg: PatchTSTConfig | None = None, verbose: bool = False):
        super().__init__(cfg or PatchTSTConfig(refit=True), verbose)
        self.ret_sd = None

    def fit(self, var, val_start=None, exog=None):
        if exog is None:
            raise ValueError("PatchTST-X a besoin des variables exogènes (argument exog)")
        # échelle des rendements : données d'entraînement seulement (var est déjà coupé au test)
        self.ret_sd = float((100 * exog["ret"].reindex(var.index)).std())
        return super().fit(var, val_start=val_start, exog=exog)

    def _inputs(self, var, exog=None):
        if exog is None:
            raise ValueError("PatchTST-X a besoin des variables exogènes (argument exog)")
        return exog_windows(var, exog, self.cfg.lookback)

    def _make_net(self, mu=0.0, sd=1.0):
        return PatchTSTXNet(self.cfg, mix=self.mix,
                            ret_sd=self.ret_sd if self.ret_scale == "global" else None)


class PatchTSTXWindow(PatchTSTX):
    name = "PatchTST-X norm. fenêtre"
    ret_scale = "window"


class PatchTSTXAttention(PatchTSTX):
    name = "PatchTST-X attention croisée"
    mix = "attention"
