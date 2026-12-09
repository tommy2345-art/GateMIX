"""
metrics.py — the single evaluation entry point.

Contract: `y_true` and `y_pred` are BOTH in kcal/mol.  Callers that train on
ddg/5 must multiply back before calling, and must never do it twice.

`evaluate_predictions` is the only place a metric is computed, so a Ridge and a
BiGRU can never again be compared across different units.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _safe_corr(fn, a, b) -> float:
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(fn(a, b)[0])


def evaluate_predictions(y_true, y_pred, prefix: str = "") -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    assert y_true.shape == y_pred.shape, "shape mismatch"
    assert np.isfinite(y_true).all(), "non-finite truth"
    assert np.isfinite(y_pred).all(), "non-finite prediction"
    out = {
        "n": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "pcc": _safe_corr(pearsonr, y_true, y_pred),
        "scc": _safe_corr(spearmanr, y_true, y_pred),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        "bias": float(np.mean(y_pred - y_true)),
        "pred_std": float(np.std(y_pred)),
        "true_std": float(np.std(y_true)),
    }
    return {f"{prefix}{k}": v for k, v in out.items()} if prefix else out


def per_group_mae(df, y_col="y_true", p_col="y_pred", group="protein_id") -> dict:
    """Macro-averaged MAE over proteins, so a 482-mutation protein cannot dominate."""
    g = df.groupby(group).apply(
        lambda d: float(np.abs(d[y_col] - d[p_col]).mean()), include_groups=False)
    return {"macro_mae": float(g.mean()), "n_groups": int(len(g)),
            "worst_group": str(g.idxmax()) if len(g) else None,
            "worst_group_mae": float(g.max()) if len(g) else float("nan")}
