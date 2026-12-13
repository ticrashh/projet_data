"""PatchTST (Nie et al., 2023) adapté à la prévision de volatilité à 1 jour.

Entrée : les L derniers jours connus du log de la variance de Garman-Klass (jours < t).
Sortie : le log de la variance du jour t.

Architecture (la même que dans l'article, en version univariée et réduite) :

    fenêtre (L,) --RevIN--> patchs (N, P) --Linear--> tokens (N, d) + position
                 --> encodeur Transformer (couches empilées)
                 --> aplatissement (N * d) --Linear--> 1 valeur --RevIN inverse--> log variance

- RevIN : chaque fenêtre est centrée-réduite avec SES PROPRES moyenne et écart-type,
  puis la sortie est remise à l'échelle. Aucune statistique ne vient du futur, et le modèle
  apprend la dynamique relative plutôt que le niveau absolu de la volatilité.
- Patchs : découpe de la fenêtre en segments de longueur P avec un pas S. Comme dans le
  code officiel, on répète la dernière valeur S fois à la fin (padding) pour ajouter un patch.
- Early stopping sur la période de validation du fold (val_start -> test_start).
- Plusieurs graines entraînées et moyennées (n_seeds) pour réduire la variance du deep learning.

Variantes (champs de PatchTSTConfig) :
- refit=True : après l'early stopping, chaque graine est réentraînée de zéro sur
  train + validation pendant le nombre d'époques retenu (médiane des graines). Le modèle
  voit alors tout le passé, comme HAR, au lieu de s'arrêter 2 ans avant le test.
- norm="global" : pas de RevIN ; la fenêtre est centrée-réduite avec la moyenne et
  l'écart-type du log de la variance sur les données d'entraînement (figés au fit).
  Le réseau voit le niveau absolu de la volatilité.
- norm="revin+stats" : RevIN, mais la moyenne et l'écart-type de la fenêtre (exprimés
  avec les statistiques globales d'entraînement) sont réinjectés dans la tête linéaire.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


@dataclass
class PatchTSTConfig:
    lookback: int = 96       # L : jours d'historique en entrée
    patch_len: int = 16      # P
    stride: int = 8          # S
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    dropout: float = 0.2
    head_dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    max_epochs: int = 60
    patience: int = 8        # early stopping
    n_seeds: int = 5         # modèles moyennés
    seed: int = 42
    norm: str = "revin"      # "revin" | "global" | "revin+stats"
    refit: bool = False      # réentraîner sur train + val avec le nombre d'époques trouvé

    @property
    def n_patches(self) -> int:
        return (self.lookback - self.patch_len) // self.stride + 2  # +1 grâce au padding


# --------------------------------------------------------------------------- réseau

class RevIN(nn.Module):
    """Normalisation par instance réversible (Kim et al., 2022), avec affine apprise."""

    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.zeros(1))

    def normalize(self, x):  # x : (B, L)
        self.mean = x.mean(dim=1, keepdim=True).detach()
        self.std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        return (x - self.mean) / self.std * self.gamma + self.beta

    def denormalize(self, y):  # y : (B, H)
        return (y - self.beta) / (self.gamma + self.eps) * self.std + self.mean


class PatchEmbedding(nn.Module):
    def __init__(self, cfg: PatchTSTConfig):
        super().__init__()
        self.P, self.S = cfg.patch_len, cfg.stride
        self.pad = nn.ReplicationPad1d((0, cfg.stride))
        self.proj = nn.Linear(cfg.patch_len, cfg.d_model)
        self.pos = nn.Parameter(torch.randn(cfg.n_patches, cfg.d_model) * 0.02)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):  # (B, L) -> (B, N, d)
        x = self.pad(x.unsqueeze(1)).squeeze(1)
        patches = x.unfold(dimension=1, size=self.P, step=self.S)  # (B, N, P)
        return self.drop(self.proj(patches) + self.pos)


class PatchTSTNet(nn.Module):
    """mu, sd : moyenne et écart-type du log de la variance sur l'entraînement
    (utilisés par norm="global" et "revin+stats", ignorés par "revin")."""

    def __init__(self, cfg: PatchTSTConfig, horizon: int = 1, mu: float = 0.0, sd: float = 1.0):
        super().__init__()
        if cfg.norm not in ("revin", "global", "revin+stats"):
            raise ValueError(f"norm inconnue : {cfg.norm}")
        self.norm = cfg.norm
        self.register_buffer("mu", torch.tensor(float(mu)))
        self.register_buffer("sd", torch.tensor(float(sd)))
        self.revin = RevIN()
        self.embed = PatchEmbedding(cfg)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model, nhead=cfg.n_heads, dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers, enable_nested_tensor=False)
        n_extra = 2 if cfg.norm == "revin+stats" else 0
        self.head_drop = nn.Sequential(nn.Flatten(start_dim=1), nn.Dropout(cfg.head_dropout))
        self.head_out = nn.Linear(cfg.n_patches * cfg.d_model + n_extra, horizon)

    def forward(self, x):  # (B, L) -> (B, H)
        if self.norm == "global":
            z = self.encoder(self.embed((x - self.mu) / self.sd))
            return self.head_out(self.head_drop(z)) * self.sd + self.mu
        z = self.revin.normalize(x)
        h = self.head_drop(self.encoder(self.embed(z)))
        if self.norm == "revin+stats":  # niveau et dispersion de la fenêtre, échelle globale
            stats = torch.cat([(self.revin.mean - self.mu) / self.sd, self.revin.std / self.sd], dim=1)
            h = torch.cat([h, stats], dim=1)
        return self.revin.denormalize(self.head_out(h))


# --------------------------------------------------------------------------- données

def make_windows(log_var: pd.Series, lookback: int) -> pd.DataFrame:
    """Fenêtres d'entrée indexées par la date cible t : colonnes = log var de t-L à t-1.

    La ligne t ne contient QUE des jours strictement antérieurs à t.
    """
    cols = {f"lag_{k}": log_var.shift(k) for k in range(lookback, 0, -1)}
    return pd.DataFrame(cols, index=log_var.index)


def _tensors(X: pd.DataFrame, y: pd.Series | None = None):
    ok = X.notna().all(axis=1)
    if y is not None:
        ok &= y.notna()
    Xt = torch.tensor(X[ok].to_numpy(), dtype=torch.float32)
    yt = None if y is None else torch.tensor(y[ok].to_numpy(), dtype=torch.float32).unsqueeze(1)
    return Xt, yt, X.index[ok]


# --------------------------------------------------------------------------- modèle

class PatchTST:
    """Interface identique aux baselines : fit(var) puis predict(var) -> log variance."""

    name = "PatchTST"

    def __init__(self, cfg: PatchTSTConfig | None = None, verbose: bool = False):
        self.cfg = cfg or PatchTSTConfig()
        self.verbose = verbose
        self.nets: list[PatchTSTNet] = []
        self.bias_correction = 0.0
        self.history: list[dict] = []  # courbes d'apprentissage, une par graine

    def _inputs(self, var: pd.Series, exog: pd.DataFrame | None = None) -> pd.DataFrame:
        """Fenêtres d'entrée indexées par la date cible (une ligne par date cible).
        Point d'extension : PatchTST-X y ajoute ses canaux exogènes."""
        return make_windows(np.log(var), self.cfg.lookback)

    def _make_net(self, mu: float = 0.0, sd: float = 1.0) -> nn.Module:
        return PatchTSTNet(self.cfg, mu=mu, sd=sd)

    def fit(self, var: pd.Series, val_start: pd.Timestamp | None = None,
            exog: pd.DataFrame | None = None) -> "PatchTST":
        """var : variance jusqu'au début du test. Les dates cibles >= val_start servent à
        l'early stopping ; si val_start est absent, les 2 dernières années.
        """
        cfg = self.cfg
        log_var = np.log(var)
        X, y = self._inputs(var, exog), log_var
        if val_start is None:
            val_start = var.index.max() - pd.DateOffset(years=2)
        is_val = X.index >= val_start
        Xtr, ytr, _ = _tensors(X[~is_val], y[~is_val])
        Xva, yva, _ = _tensors(X[is_val], y[is_val])

        torch.set_num_threads(max(1, torch.get_num_threads()))
        # Statistiques globales (norm="global" / "revin+stats") : sur les cibles d'entraînement
        # de la phase d'early stopping, puis sur train + val lors du réentraînement.
        stats_es = (float(ytr.mean()), float(ytr.std()))
        self.nets, self.history = [], []
        val_preds = []
        for k in range(cfg.n_seeds):
            net, hist = self._train_one(Xtr, ytr, Xva, yva, seed=cfg.seed + k, stats=stats_es)
            self.nets.append(net)
            self.history.append(hist)
            with torch.no_grad():
                val_preds.append(net(Xva))
        # Correction log-normale (comme HAR) : 0.5 * variance des résidus de validation,
        # plus honnête que les résidus d'entraînement d'un réseau qui peut surapprendre.
        # En mode refit, on garde cette estimation (les réseaux réentraînés n'ont plus de
        # données hors échantillon avant le test).
        resid = (yva - torch.stack(val_preds).mean(0)).squeeze(1).numpy()
        self.bias_correction = 0.5 * float(np.var(resid))

        if cfg.refit:
            self.n_epochs = max(1, int(round(np.median([h["best_epoch"] for h in self.history]))))
            Xall, yall = torch.cat([Xtr, Xva]), torch.cat([ytr, yva])
            stats_all = (float(yall.mean()), float(yall.std()))
            self.nets = []
            for k in range(cfg.n_seeds):
                net, hist = self._train_one(Xall, yall, None, None, seed=cfg.seed + k,
                                            stats=stats_all, n_epochs=self.n_epochs)
                self.nets.append(net)
                self.history[k]["refit_train"] = hist["train"]
        return self

    def _train_one(self, Xtr, ytr, Xva, yva, seed: int, stats=(0.0, 1.0), n_epochs: int | None = None):
        """Early stopping sur (Xva, yva) ; si n_epochs est donné, entraînement à durée fixe
        sans validation (réentraînement sur train + val)."""
        cfg = self.cfg
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = self._make_net(mu=stats[0], sd=stats[1])
        opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs, eta_min=1e-5)
        loss_fn = nn.MSELoss()
        gen = torch.Generator().manual_seed(seed)

        best, best_state, wait = np.inf, None, 0
        hist = {"train": [], "val": []}
        for epoch in range(n_epochs or cfg.max_epochs):
            net.train()
            perm = torch.randperm(len(Xtr), generator=gen)
            tot = 0.0
            for i in range(0, len(Xtr), cfg.batch_size):
                idx = perm[i:i + cfg.batch_size]
                opt.zero_grad()
                loss = loss_fn(net(Xtr[idx]), ytr[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                tot += loss.item() * len(idx)
            sched.step()
            hist["train"].append(tot / len(Xtr))
            if n_epochs is not None:
                continue
            net.eval()
            with torch.no_grad():
                val = loss_fn(net(Xva), yva).item()
            hist["val"].append(val)
            if val < best - 1e-5:
                best, wait = val, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait >= cfg.patience:
                    break
        if n_epochs is not None:
            net.eval()
            if self.verbose:
                print(f"  graine {seed} : réentraînée sur train + val, {n_epochs} époques")
            return net, hist
        net.load_state_dict(best_state)
        net.eval()
        hist["best_epoch"] = int(np.argmin(hist["val"])) + 1
        if self.verbose:
            print(f"  graine {seed} : {epoch + 1} époques, meilleure {hist['best_epoch']}, val MSE {best:.4f}")
        return net, hist

    def predict(self, var: pd.Series, exog: pd.DataFrame | None = None) -> pd.Series:
        """Prévision du log de la variance, indexée par la date cible."""
        X = self._inputs(var, exog)
        Xt, _, idx = _tensors(X)
        with torch.no_grad():
            pred = torch.stack([net(Xt) for net in self.nets]).mean(0).squeeze(1).numpy()
        return pd.Series(pred, index=idx).reindex(var.index)

    def config_dict(self) -> dict:
        return asdict(self.cfg)

    @classmethod
    def variant(cls, name: str, **cfg_kwargs) -> type:
        """Sous-classe nommée avec une configuration modifiée, utilisable comme les
        autres modèles du walk-forward : V = PatchTST.variant("X", refit=True); V().fit(...)."""
        def __init__(self, cfg: PatchTSTConfig | None = None, verbose: bool = False):
            cls.__init__(self, cfg or PatchTSTConfig(**cfg_kwargs), verbose)
        return type(f"PatchTST_{name}", (cls,), {"name": name, "__init__": __init__})
