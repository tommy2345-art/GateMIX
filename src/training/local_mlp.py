#!/usr/bin/env python3
"""
local_mlp.py — the paired two-direction Local MLP, with the direction explicit.

The model is f(x).  A mutation and its reverse are not just y -> -y: LLR, dV, dH
and the ESM difference are odd, while RSA / SS / pLDDT are even.  `signs` carries
that per-column parity.  The loss is

    0.5 * ( MSE(f(xf), y) + MSE(f(xr), -y) ),   xr = xf * signs

so the reverse branch is a real second sample, not a copy of the forward one.

Scaling is fitted on whatever rows are passed to `fit_scale`; the caller fits it
on the inner training split for epoch selection, then refits it on the full outer
training pool before the final fit.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCALE = 5.0
DEV = "cpu"


def rowset_sha256(X: np.ndarray) -> str:
    """Stable hash of the exact rows passed to a scaler (order included)."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    h = hashlib.sha256()
    h.update(str(X.shape).encode("ascii"))
    h.update(X.tobytes())
    return h.hexdigest()


def mlp(d: int, hidden: int = 128, dropout: float = 0.2) -> nn.Module:
    return nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(hidden, 1)).to(DEV)


def reverse_features(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Flip the odd columns, leave the even ones; an involution."""
    return x * signs


def paired_loss(model: nn.Module, xf: torch.Tensor, xr: torch.Tensor,
                yf: torch.Tensor, yr: torch.Tensor) -> torch.Tensor:
    """Mean of the forward and reverse MSEs; both targets are already scaled."""
    pf = model(xf).squeeze(-1)
    pr = model(xr).squeeze(-1)
    return 0.5 * (F.mse_loss(pf, yf) + F.mse_loss(pr, yr))


def fit_scale(X: np.ndarray) -> np.ndarray:
    """Column scale on exactly the rows given; constant columns get scale 1."""
    s = np.asarray(X, dtype=float).std(axis=0)
    s[s == 0] = 1.0
    assert np.isfinite(s).all(), "non-finite scaler"
    return s


def _tensors(X: np.ndarray, signs: np.ndarray, y: np.ndarray | None = None):
    xt = torch.tensor(X, dtype=torch.float32, device=DEV)
    xr = reverse_features(xt, torch.tensor(signs, dtype=torch.float32, device=DEV))
    yt = None if y is None else torch.tensor(y / SCALE, dtype=torch.float32,
                                             device=DEV)
    return xt, xr, yt


def fit_with_early_stop(Xa: np.ndarray, Xb: np.ndarray, ya: np.ndarray,
                        yb: np.ndarray, signs: np.ndarray, max_epochs: int = 300,
                        eval_every: int = 10, seed: int = 42,
                        paired: bool = True):
    """Train on the inner split, select an epoch count on the inner validation."""
    torch.manual_seed(seed)
    model = mlp(Xa.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    xa, xar, ya_t = _tensors(Xa, signs, ya)
    xb = torch.tensor(Xb, dtype=torch.float32, device=DEV)

    best, state, best_epoch = float("inf"), None, 0
    for ep in range(max_epochs):
        model.train()
        opt.zero_grad()
        if paired:
            loss = paired_loss(model, xa, xar, ya_t, -ya_t)
        else:
            loss = F.mse_loss(model(xa).squeeze(-1), ya_t)
        loss.backward()
        opt.step()
        if (ep + 1) % eval_every == 0:
            model.eval()
            with torch.inference_mode():
                pv = model(xb).squeeze(-1).cpu().numpy() * SCALE
            mae = float(np.abs(yb - pv).mean())
            if mae < best:
                best, best_epoch = mae, ep + 1
                state = {k: v.clone() for k, v in model.state_dict().items()}
    assert state is not None, "no epoch was evaluated"
    return state, best_epoch, best


def refit_predict(Xtr: np.ndarray, Xte: np.ndarray, ytr: np.ndarray,
                  signs: np.ndarray, epochs: int, seed: int = 42,
                  paired: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Fresh model on the full outer-training pool; forward and reverse predictions."""
    torch.manual_seed(seed)
    model = mlp(Xtr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    xt, xtr, yt = _tensors(Xtr, signs, ytr)
    for _ in range(max(1, int(epochs))):
        model.train()
        opt.zero_grad()
        if paired:
            loss = paired_loss(model, xt, xtr, yt, -yt)
        else:
            loss = F.mse_loss(model(xt).squeeze(-1), yt)
        loss.backward()
        opt.step()
    model.eval()
    xte = torch.tensor(Xte, dtype=torch.float32, device=DEV)
    xte_r = reverse_features(xte, torch.tensor(signs, dtype=torch.float32, device=DEV))
    with torch.inference_mode():
        pf = model(xte).squeeze(-1).cpu().numpy() * SCALE
        pr = model(xte_r).squeeze(-1).cpu().numpy() * SCALE
    return pf, pr


def predict_both(X: np.ndarray, state: dict, signs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward and reverse-direction predictions from a saved state."""
    model = mlp(X.shape[1])
    model.load_state_dict(state)
    model.eval()
    xt = torch.tensor(X, dtype=torch.float32, device=DEV)
    xr = reverse_features(xt, torch.tensor(signs, dtype=torch.float32, device=DEV))
    with torch.inference_mode():
        pf = model(xt).squeeze(-1).cpu().numpy() * SCALE
        pr = model(xr).squeeze(-1).cpu().numpy() * SCALE
    return pf, pr
