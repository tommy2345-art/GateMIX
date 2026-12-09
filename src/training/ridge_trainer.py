#!/usr/bin/env python3
"""
ridge_trainer.py — one training entry point, with the leaking paths closed.

Protocols
    raw          no scaling
    forward_std  scaler fitted INSIDE each inner CV fold on training rows only
    aug_rms      scaler fitted on the augmented [X, -X] matrix (legal, different)
    grouped      two penalties: lambda_ESM = alpha*rho, lambda_prior = alpha.
                 Both blocks are scaled on the training rows only, then the ESM
                 block is divided by sqrt(rho) before a single Ridge.  rho=1 is
                 exactly the forward_std model (asserted in the test suite).
                 The grouped branch returns (predictions, alpha, rho); every
                 other branch returns (predictions, alpha).

The trainer never receives the outer test labels, which the isolation test exploits.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ALPHAS = [0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]
RHOS = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]


class GroupedScaler(BaseEstimator, TransformerMixin):
    """Standardise each block on the rows given to fit, then divide ESM by sqrt(rho).

    Used inside the Pipeline, so every inner-CV fold fits its own block scales.
    At rho=1 this is numerically the same as StandardScaler(with_mean=False).
    """

    def __init__(self, n_esm: int = 1280, rho: float = 1.0):
        self.n_esm = n_esm
        self.rho = rho

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if not 0 < self.n_esm < X.shape[1]:
            raise ValueError(f"n_esm={self.n_esm} outside [1, {X.shape[1] - 1}]")
        self.scale_e_ = StandardScaler(with_mean=False) \
            .fit(X[:, :self.n_esm]).scale_
        self.scale_p_ = StandardScaler(with_mean=False) \
            .fit(X[:, self.n_esm:]).scale_
        self.root_ = float(np.sqrt(self.rho))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.c_[X[:, :self.n_esm] / (self.scale_e_ * self.root_),
                     X[:, self.n_esm:] / self.scale_p_]


def _grid(scale: str):
    if scale == "none":
        return GridSearchCV(Ridge(fit_intercept=False), {"alpha": ALPHAS},
                            cv=GroupKFold(n_splits=3),
                            scoring="neg_mean_absolute_error", n_jobs=1)
    pipe = Pipeline([("sc", StandardScaler(with_mean=False)),
                     ("r", Ridge(fit_intercept=False))])
    return GridSearchCV(pipe, {"r__alpha": ALPHAS}, cv=GroupKFold(n_splits=3),
                        scoring="neg_mean_absolute_error", n_jobs=1)


def _grouped_fit(Xtr, ytr, gtr, Xte, n_esm: int, rhos, augment: bool):
    """Fit the two-penalty model; rho is selected by the inner CV, never by Xte/yte."""
    best = None
    if not augment:
        # GroupedScaler lives inside the pipeline, so the block scales are fitted
        # per inner fold, exactly like forward_std's StandardScaler.
        for rho in rhos:
            pipe = Pipeline([("gs", GroupedScaler(n_esm, rho)),
                             ("r", Ridge(fit_intercept=False))])
            s = GridSearchCV(pipe, {"r__alpha": ALPHAS},
                             cv=GroupKFold(n_splits=3),
                             scoring="neg_mean_absolute_error", n_jobs=1)
            s.fit(Xtr, ytr, groups=gtr)
            score = float(s.best_score_)      # higher is better (neg MAE)
            if best is None or score > best[0]:
                best = (score, float(rho), s)
        _, rho, s = best
        return s.predict(Xte), s.best_params_["r__alpha"], rho

    # Augmented variant: scale on the real training rows, then add (-Z, -y).
    se = StandardScaler(with_mean=False).fit(Xtr[:, :n_esm]).scale_
    sp = StandardScaler(with_mean=False).fit(Xtr[:, n_esm:]).scale_
    Ze_tr, Zp_tr = Xtr[:, :n_esm] / se, Xtr[:, n_esm:] / sp
    Ze_te, Zp_te = Xte[:, :n_esm] / se, Xte[:, n_esm:] / sp
    for rho in rhos:
        root = np.sqrt(float(rho))
        Ztr = np.c_[Ze_tr / root, Zp_tr]
        Zte = np.c_[Ze_te / root, Zp_te]
        Ztr = np.vstack([Ztr, -Ztr])
        ya = np.concatenate([ytr, -ytr])
        ga = np.concatenate([gtr, gtr])
        s = GridSearchCV(Ridge(fit_intercept=False), {"alpha": ALPHAS},
                         cv=GroupKFold(n_splits=3),
                         scoring="neg_mean_absolute_error", n_jobs=1)
        s.fit(Ztr, ya, groups=ga)
        score = float(s.best_score_)
        if best is None or score > best[0]:
            best = (score, float(rho), s, Zte)
    _, rho, s, Zte = best
    return s.predict(Zte), s.best_params_["alpha"], rho


def fit_predict(Xtr, ytr, gtr, Xte, protocol: str = "forward_std", *,
                n_esm: int | None = None, rho: float = 1.0,
                rhos=None, augment: bool = False):
    """Train on (Xtr, ytr) only and return (predictions, alpha).

    For protocol="grouped" the return value is (predictions, alpha, rho); rho is
    chosen from `rhos` (or the single value `rho`) by the same inner GroupKFold
    that chooses alpha.  `n_esm` is the number of leading ESM columns; the
    remaining columns form the prior block.  `augment=True` adds the paired
    (-X, -y) rows, which makes rho=1 reproduce the augmented scaled model rather
    than forward_std.
    """
    if protocol == "raw":
        s = _grid("none")
        s.fit(Xtr, ytr, groups=gtr)
        return s.predict(Xte), s.best_params_["alpha"]
    if protocol == "forward_std":
        s = _grid("std")
        s.fit(Xtr, ytr, groups=gtr)
        return s.predict(Xte), s.best_params_["r__alpha"]
    if protocol == "aug_rms":
        Xa = np.vstack([Xtr, -Xtr])
        ya = np.concatenate([ytr, -ytr])
        ga = np.concatenate([gtr, gtr])
        s = _grid("std")
        s.fit(Xa, ya, groups=ga)
        return s.predict(Xte), s.best_params_["r__alpha"]
    if protocol == "grouped":
        if n_esm is None:
            raise ValueError("protocol='grouped' requires n_esm")
        n_esm = int(n_esm)
        if not 0 < n_esm < Xtr.shape[1]:
            raise ValueError(f"n_esm={n_esm} outside [1, {Xtr.shape[1] - 1}]")
        grid = [float(rho)] if rhos is None else [float(r) for r in rhos]
        if not grid or any(r <= 0 for r in grid):
            raise ValueError(f"rho grid must be positive, got {grid}")
        return _grouped_fit(Xtr, ytr, gtr, Xte, n_esm, grid, augment)
    raise ValueError(protocol)


def fit_predict_paired(Xtr, ytr, gtr, Xte, protocol: str = "forward_std"):
    """Forward+reverse augmentation with no intercept (odd features only)."""
    Xa = np.vstack([Xtr, -Xtr])
    ya = np.concatenate([ytr, -ytr])
    ga = np.concatenate([gtr, gtr])
    s = _grid("none" if protocol == "raw" else "std")
    s.fit(Xa, ya, groups=ga)
    key = "alpha" if protocol == "raw" else "r__alpha"
    return s.predict(Xte), s.best_params_[key]
