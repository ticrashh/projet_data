"""PatchTST pré-entraîné (multi-actifs et/ou auto-supervisé), puis affiné sur le S&P 500.

Trois phases, comme dans PatchTST (Nie et al., 2023, section « representation learning ») :

1. Pré-entraînement, sur un panel de séries de log-variance de Garman-Klass :
   - pretrain="ssl" : auto-supervisé par masquage. On masque ~40 % des blocs de S jours de
     la fenêtre (S = pas des patchs) et le réseau reconstruit les valeurs masquées à partir
     des autres. Les patchs se chevauchent (P = 2S), donc on masque les VALEURS (blocs
     alignés sur le pas) et pas des patchs entiers : une valeur masquée est nulle dans
     tous les patchs qui la contiennent, aucun patch voisin ne la révèle.
   - pretrain="supervised" : la tâche finale (log-variance du lendemain) directement,
     sur toutes les séries du panel.
   Early stopping sur la même perte, calculée sur les 2 années de validation du fold.
2. Sonde linéaire : encodeur gelé, seule la tête de prévision est entraînée (probe_epochs).
3. Fine-tuning complet sur le S&P 500 avec un taux d'apprentissage plus faible (ft_lr),
   early stopping sur la validation du S&P 500 ; puis, comme « PatchTST refit », les phases
   2 et 3 sont refaites depuis les poids pré-entraînés sur train + val, avec le nombre
   d'époques retenu.

finetune=False : pas de phases 2-3, le réseau pré-entraîné (supervisé) prévoit directement
le S&P 500. Avec include_target=False (S&P 500 exclu du panel), c'est un test « zéro-shot » :
le modèle n'a jamais vu le S&P 500.

Walk-forward strict : `fit(var)` reçoit le S&P 500 jusqu'à la veille du test. Chaque série du
panel est coupée à cette même date (index <= dernière date de `var`), et le pré-entraînement
lui-même n'utilise que les dates < val_start (les 2 années suivantes servent à l'early
stopping). Les clôtures asiatiques et européennes d'une date d précèdent celle de New York,
mais toutes les dates utilisées sont strictement antérieures au premier jour de test : aucun
indice n'apporte d'information sur la période prévue. Au moment de prévoir, le modèle ne voit
que le passé du S&P 500 (modèle univarié).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.models.patchtst import PatchTST, PatchTSTConfig, PatchTSTNet, _tensors, make_windows

DEFAULT_ASSETS = ("fchi", "gdaxi", "ftse", "stoxx50e", "n225", "hsi", "ixic", "rut")


@dataclass
class PretrainConfig(PatchTSTConfig):
    pretrain: str = "ssl"            # "ssl" | "supervised"
    assets: tuple = DEFAULT_ASSETS   # autres indices du panel (fichiers data/processed/<nom>.csv)
    include_target: bool = True      # le S&P 500 (jusqu'à val_start) fait partie du panel
    mask_ratio: float = 0.4          # part des blocs masqués (SSL)
    pretrain_max_epochs: int = 40
    pretrain_patience: int = 5
    finetune: bool = True
    probe_epochs: int = 5            # phase 2 : tête seule
    ft_lr: float = 2e-4              # phase 3 : tout le réseau
    refit: bool = True


class SSLHead(nn.Module):
    """Tête de reconstruction : chaque token prédit les P valeurs de son patch."""

    def __init__(self, cfg: PatchTSTConfig):
        super().__init__()
        self.drop = nn.Dropout(cfg.head_dropout)
        self.out = nn.Linear(cfg.d_model, cfg.patch_len)

    def forward(self, z):  # (B, N, d) -> (B, N, P)
        return self.out(self.drop(z))


def block_mask(B: int, L: int, S: int, ratio: float, gen: torch.Generator) -> torch.Tensor:
    """Masque (B, L) booléen : blocs de S jours consécutifs, alignés sur le pas des patchs.
    Au moins un bloc masqué et un bloc visible par fenêtre."""
    n_blocks = -(-L // S)
    k = min(max(1, int(round(ratio * n_blocks))), n_blocks - 1)
    scores = torch.rand(B, n_blocks, generator=gen)
    masked_blocks = scores.argsort(dim=1)[:, :k]
    mb = torch.zeros(B, n_blocks, dtype=torch.bool)
    mb.scatter_(1, masked_blocks, True)
    return mb.repeat_interleave(S, dim=1)[:, -L:]


def ssl_loss(net: PatchTSTNet, head: SSLHead, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE de reconstruction sur les seules valeurs masquées (échelle normalisée).

    La normalisation par instance utilise uniquement les valeurs visibles : la moyenne et
    l'écart-type de la fenêtre ne trahissent pas les valeurs masquées."""
    vis = (~mask).float()
    n = vis.sum(1, keepdim=True)
    mean = (x * vis).sum(1, keepdim=True) / n
    std = torch.sqrt(((x - mean) ** 2 * vis).sum(1, keepdim=True) / n + net.revin.eps)
    z = (x - mean) / std
    inp = torch.where(mask, torch.zeros_like(z), z * net.revin.gamma + net.revin.beta)
    tokens = net.encoder(net.embed(inp))                     # (B, N, d)
    pred = head(tokens)                                      # (B, N, P)
    pad = net.embed.pad
    target = pad(z.unsqueeze(1)).squeeze(1).unfold(1, net.embed.P, net.embed.S)
    m = pad(mask.float().unsqueeze(1)).squeeze(1).unfold(1, net.embed.P, net.embed.S)
    return ((pred - target) ** 2 * m).sum() / m.sum().clamp(min=1.0)


def train_loop(params, batch_loss, Xtr, ytr, Xva, yva, *, lr, weight_decay, batch_size,
               max_epochs, patience, seed, n_epochs=None, state_of=None, nets=()):
    """Boucle d'entraînement générique (AdamW + cosinus, comme PatchTST).

    batch_loss(X, y, train: bool) -> perte. Early stopping sur (Xva, yva) si n_epochs est
    None ; sinon durée fixe. state_of() renvoie l'état à sauvegarder/restaurer."""
    params = [p for p in params if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr / 100)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait, hist = np.inf, None, 0, {"train": [], "val": []}
    for _ in range(n_epochs or max_epochs):
        for net in nets:
            net.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        tot = 0.0
        for i in range(0, len(Xtr), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = batch_loss(Xtr[idx], None if ytr is None else ytr[idx], True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        hist["train"].append(tot / len(Xtr))
        if n_epochs is not None:
            continue
        for net in nets:
            net.eval()
        with torch.no_grad():
            val = float(np.mean([batch_loss(Xva[i:i + 4096], None if yva is None else yva[i:i + 4096], False).item()
                                 for i in range(0, len(Xva), 4096)]))
        hist["val"].append(val)
        if val < best - 1e-5:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in state_of().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if n_epochs is None:
        hist["best_epoch"] = int(np.argmin(hist["val"])) + 1
        hist["best_val"] = best
    for net in nets:
        net.eval()
    return best_state, hist


class PatchTSTPretrained(PatchTST):
    """Même interface que PatchTST : fit(var, val_start) puis predict(var)."""

    name = "PatchTST pré-entraîné"
    panel: dict | None = None  # {nom: série de variance} ; chargé depuis data/processed si None

    def __init__(self, cfg: PretrainConfig | None = None, verbose: bool = False, panel: dict | None = None):
        super().__init__(cfg or PretrainConfig(), verbose)
        if panel is not None:
            self.panel = panel

    # ------------------------------------------------------------------ données
    def _panel(self) -> dict:
        if self.panel is None:  # cache partagé par toutes les instances
            PatchTSTPretrained.panel = {}
        missing = [a for a in self.cfg.assets if a not in self.panel]
        if missing:
            from src.features import build_volatility, load_prices
            for a in missing:  # FileNotFoundError si data/download_multi.py n'a pas été lancé
                self.panel[a] = build_volatility(load_prices(a))["gk_var"]
        return {a: self.panel[a] for a in self.cfg.assets}

    def _pretrain_windows(self, var: pd.Series, val_start: pd.Timestamp):
        """Fenêtres du panel, chaque série coupée à la dernière date de `var` (veille du test).
        Renvoie (Xtr, ytr) : cibles < val_start, et (Xva, yva) : cibles dans [val_start, fin]."""
        cutoff = var.index.max()
        series = dict(self._panel())
        if self.cfg.include_target:
            series["gspc"] = var
        tr, va = [], []
        for name, v in series.items():
            v = v[v.index <= cutoff]
            log_v = np.log(v)
            X = make_windows(log_v, self.cfg.lookback)
            is_val = X.index >= val_start
            tr.append(_tensors(X[~is_val], log_v[~is_val])[:2])
            va.append(_tensors(X[is_val], log_v[is_val])[:2])
        cat = lambda parts, j: torch.cat([p[j] for p in parts if len(p[0])])
        self.pretrain_sizes = {"train": int(sum(len(p[0]) for p in tr)), "val": int(sum(len(p[0]) for p in va))}
        return cat(tr, 0), cat(tr, 1), cat(va, 0), cat(va, 1)

    # ------------------------------------------------------------------ phases
    def _pretrain(self, data, seed: int):
        cfg = self.cfg
        torch.manual_seed(seed)
        net = PatchTSTNet(cfg)
        Xtr, ytr, Xva, yva = data
        common = dict(weight_decay=cfg.weight_decay, batch_size=cfg.batch_size * 2,
                      max_epochs=cfg.pretrain_max_epochs, patience=cfg.pretrain_patience, seed=seed)
        if cfg.pretrain == "ssl":
            head = SSLHead(cfg)
            gen = torch.Generator().manual_seed(seed + 1000)
            # masques de validation fixes : la perte de validation est comparable d'une époque à l'autre
            val_mask = block_mask(len(Xva), cfg.lookback, cfg.stride, cfg.mask_ratio,
                                  torch.Generator().manual_seed(seed + 2000))
            val_pos = {"i": 0}

            def loss(X, y, train):
                if train:
                    m = block_mask(len(X), cfg.lookback, cfg.stride, cfg.mask_ratio, gen)
                else:
                    i = val_pos["i"]
                    m = val_mask[i:i + len(X)]
                    val_pos["i"] = (i + len(X)) % len(Xva)
                return ssl_loss(net, head, X, m)

            state_of = lambda: {**{f"net.{k}": v for k, v in net.state_dict().items()},
                                **{f"head.{k}": v for k, v in head.state_dict().items()}}
            best, hist = train_loop(list(net.parameters()) + list(head.parameters()), loss,
                                    Xtr, None, Xva, None, lr=cfg.lr, nets=(net, head),
                                    state_of=state_of, **common)
            net.load_state_dict({k[4:]: v for k, v in best.items() if k.startswith("net.")})
        elif cfg.pretrain == "supervised":
            mse = nn.MSELoss()
            best, hist = train_loop(net.parameters(), lambda X, y, train: mse(net(X), y),
                                    Xtr, ytr, Xva, yva, lr=cfg.lr, nets=(net,),
                                    state_of=net.state_dict, **common)
            net.load_state_dict(best)
        else:
            raise ValueError(f"pré-entraînement inconnu : {cfg.pretrain}")
        if self.verbose:
            print(f"  graine {seed} : pré-entraînement {cfg.pretrain}, {len(hist['val'])} époques, "
                  f"meilleure {hist['best_epoch']}, val {hist['best_val']:.4f}", flush=True)
        return net.state_dict(), hist

    def _finetune(self, state, Xtr, ytr, Xva, yva, seed: int, n_epochs: int | None = None):
        """Phases 2 (sonde linéaire) et 3 (tout le réseau) depuis les poids pré-entraînés."""
        cfg = self.cfg
        torch.manual_seed(seed)
        net = PatchTSTNet(cfg)
        net.load_state_dict(state)
        mse = nn.MSELoss()
        loss = lambda X, y, train: mse(net(X), y)
        common = dict(weight_decay=cfg.weight_decay, batch_size=cfg.batch_size, seed=seed, nets=(net,),
                      state_of=net.state_dict)
        # phase 2 : tête seule
        for name, p in net.named_parameters():
            p.requires_grad = name.startswith("head_out")
        train_loop(net.parameters(), loss, Xtr, ytr, None, None, lr=cfg.lr,
                   max_epochs=cfg.probe_epochs, patience=0, n_epochs=cfg.probe_epochs, **common)
        # phase 3 : tout le réseau
        for p in net.parameters():
            p.requires_grad = True
        best, hist = train_loop(net.parameters(), loss, Xtr, ytr, Xva, yva, lr=cfg.ft_lr,
                                max_epochs=cfg.max_epochs, patience=cfg.patience,
                                n_epochs=n_epochs, **common)
        if n_epochs is None:
            net.load_state_dict(best)
        net.eval()
        return net, hist

    # ------------------------------------------------------------------ interface
    def fit(self, var: pd.Series, val_start: pd.Timestamp | None = None) -> "PatchTSTPretrained":
        cfg = self.cfg
        if val_start is None:
            val_start = var.index.max() - pd.DateOffset(years=2)
        data = self._pretrain_windows(var, val_start)
        log_var = np.log(var)
        X = make_windows(log_var, cfg.lookback)
        is_val = X.index >= val_start
        Xtr, ytr, _ = _tensors(X[~is_val], log_var[~is_val])
        Xva, yva, _ = _tensors(X[is_val], log_var[is_val])

        self.nets, self.history, self.pretrain_history, states = [], [], [], []
        for k in range(cfg.n_seeds):
            state, phist = self._pretrain(data, seed=cfg.seed + k)
            states.append(state)
            self.pretrain_history.append(phist)
            if cfg.finetune:
                net, hist = self._finetune(state, Xtr, ytr, Xva, yva, seed=cfg.seed + k)
                if self.verbose:
                    print(f"    fine-tuning : meilleure époque {hist['best_epoch']}, val MSE {hist['best_val']:.4f}",
                          flush=True)
            else:
                net, hist = PatchTSTNet(cfg), {}
                net.load_state_dict(state)
                net.eval()
            self.nets.append(net)
            self.history.append(hist)
        with torch.no_grad():
            pred = torch.stack([net(Xva) for net in self.nets]).mean(0)
        self.bias_correction = 0.5 * float(np.var((yva - pred).squeeze(1).numpy()))

        if cfg.finetune and cfg.refit:
            self.n_epochs = max(1, int(round(np.median([h["best_epoch"] for h in self.history]))))
            Xall, yall = torch.cat([Xtr, Xva]), torch.cat([ytr, yva])
            self.nets = [self._finetune(states[k], Xall, yall, None, None, seed=cfg.seed + k,
                                        n_epochs=self.n_epochs)[0] for k in range(cfg.n_seeds)]
        return self

    @classmethod
    def variant(cls, name: str, **cfg_kwargs) -> type:
        def __init__(self, cfg=None, verbose: bool = False, panel=None):
            cls.__init__(self, cfg or PretrainConfig(**cfg_kwargs), verbose, panel)
        return type(f"PatchTSTPretrained_{name}", (cls,), {"name": name, "__init__": __init__})
