#!/usr/bin/env python3
"""
stage4b_gr_rerun.py — honest grouped-regularisation rerun.

The first GR pass chose rho by looking at the outer-test MAE, so its 0.8297 was
not an out-of-fold number.  This rerun uses the verified trainer: rho and alpha
are both selected by the inner GroupKFold on the outer-training pool only, and
rho=1 is asserted elsewhere to reproduce forward_std value by value.

Two variants are reported:
  * GR      — no augmentation, directly comparable to forward_std
  * GR-aug  — the old forward+reverse augmentation, now with nested rho
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from metrics import evaluate_predictions  # noqa: E402
from training.ridge_trainer import RHOS, fit_predict  # noqa: E402

RES = REPO / "results"
PROC = REPO / "data" / "processed"


def load():
    idx = pd.read_csv(PROC / "s2450_structure_feature_index.tsv", sep="\t")
    fwd = idx[~idx.direction.astype(str).str.lower().str.startswith("rev")].copy()
    D = np.load(RES / "_local_diff_all.npy")
    pairs = pd.read_csv(REPO / "data/splits/outer_fold_assignments.tsv", sep="\t")
    pairs = pairs.drop_duplicates("pair_id").set_index("pair_id")
    fwd = fwd.set_index("pair_id").loc[pairs.index]
    U = np.c_[fwd.llr.to_numpy(float), fwd.delta_v.to_numpy(float),
              fwd.delta_h.to_numpy(float)]
    V = np.c_[fwd.rsa.to_numpy(float), fwd.ss_h.to_numpy(float),
              fwd.ss_e.to_numpy(float), fwd.ss_c.to_numpy(float),
              fwd.plddt.fillna(0.0).to_numpy(float),
              fwd.plddt_valid.to_numpy(float)]
    return D, U, V, pairs


def boot(pa: pd.DataFrame, pb: pd.DataFrame, fmap: pd.Series, label: str) -> dict:
    j = pa.join(pb, lsuffix="_a", rsuffix="_b", how="inner",
                validate="one_to_one")
    gs = fmap.reindex(j.index)
    assert gs.notna().all() and len(j) == 2450, (len(j), gs.isna().sum())
    g = gs.astype(str).to_numpy()
    y = j.y_true_a.to_numpy(float)
    ya, yb = j.y_pred_a.to_numpy(float), j.y_pred_b.to_numpy(float)
    uniq = np.unique(g)
    where = {k: np.where(g == k)[0] for k in uniq}
    rng = np.random.default_rng(42)
    dm = []
    for _ in range(2000):
        s = np.concatenate([where[k] for k in rng.choice(uniq, len(uniq),
                                                         replace=True)])
        yy = y[s]
        if np.std(yy) == 0:
            continue
        dm.append(np.abs(yb[s] - yy).mean() - np.abs(ya[s] - yy).mean())
    dm = np.array(dm)
    fa = pd.Series(np.abs(ya - y), index=j.index).groupby(g).mean()
    fb = pd.Series(np.abs(yb - y), index=j.index).groupby(g).mean()
    return {"label": label,
            "observed_delta_mae": float(np.abs(yb - y).mean()
                                        - np.abs(ya - y).mean()),
            "ci95": [float(np.percentile(dm, 2.5)),
                     float(np.percentile(dm, 97.5))],
            "crosses_zero": bool(np.percentile(dm, 2.5) < 0
                                 < np.percentile(dm, 97.5)),
            "p_b_better": float((dm < 0).mean()),
            "families_improved": int((fb < fa).sum()),
            "family_macro_delta_mae": float((fb - fa).mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="gr2")
    ap.add_argument("--protocols", default="std,gr,gr_aug")
    args = ap.parse_args()
    protocols = tuple(p.strip() for p in args.protocols.split(",") if p.strip())

    D, U, V, pairs = load()
    y = pairs.ddg.to_numpy(float)
    fold = pairs.verified_fold.to_numpy(int)
    g = pairs.homology_group_id.to_numpy()
    pid = pairs.index.to_numpy()

    sets = {"C4": np.c_[D, U[:, :1]], "C4P": np.c_[D, U]}
    rows, preds = [], []
    t0 = time.perf_counter()
    for name, X in sets.items():
        for proto in protocols:
            for k in range(5):
                tr, te = fold != k, fold == k
                if proto == "std":
                    p, alpha = fit_predict(X[tr], y[tr], g[tr], X[te],
                                           "forward_std")
                    rho = None
                else:
                    p, alpha, rho = fit_predict(
                        X[tr], y[tr], g[tr], X[te], "grouped", n_esm=1280,
                        rhos=RHOS, augment=(proto == "gr_aug"))
                model = name if proto == "std" else f"{name}-GR"
                if proto == "gr_aug":
                    model += "-aug"
                rows.append({"protocol": proto, "model": model, "fold": k,
                             "alpha": alpha, "rho": rho,
                             "n_features": X.shape[1],
                             **evaluate_predictions(y[te], p)})
                preds.append(pd.DataFrame({"protocol": proto, "model": model,
                                           "fold": k, "pair_id": pid[te],
                                           "y_true": y[te], "y_pred": p}))
                print(f"{model:<14} fold {k}  alpha {alpha:>6}  rho {str(rho):>6}  "
                      f"MAE {rows[-1]['mae']:.4f}  PCC {rows[-1]['pcc']:.4f}  "
                      f"{time.perf_counter() - t0:6.1f}s", flush=True)

    df = pd.DataFrame(rows)
    pr = pd.concat(preds)
    df.to_csv(RES / f"stage4b_{args.tag}_folds.tsv", sep="\t", index=False)
    pr.to_csv(RES / f"stage4b_{args.tag}_predictions.tsv", sep="\t", index=False)

    summary = {}
    for (proto, m), d in df.groupby(["protocol", "model"]):
        q = pr[(pr.protocol == proto) & (pr.model == m)]
        summary[m] = {
            "protocol": proto,
            "n_features": int(d.n_features.iloc[0]),
            "fold_mean_mae": float(d.mae.mean()),
            "fold_mean_pcc": float(d.pcc.mean()),
            "pooled_pcc": float(pearsonr(q.y_true, q.y_pred)[0]),
            "pooled_mae": float(np.abs(q.y_pred - q.y_true).mean()),
            "rho_chosen": d.rho.dropna().tolist(),
            "alpha_chosen": d.alpha.tolist(),
        }

    # family bootstrap: each GR variant against its own forward_std baseline
    fmap = pairs.homology_group_id
    have = set(pr.model)

    def sel(model):
        d = pr[pr.model == model][["pair_id", "y_true", "y_pred"]]
        return d.set_index("pair_id")

    comparisons = []

    def add(label, model_a, model_b):
        if model_a in have and model_b in have:
            comparisons.append((label, sel(model_a), sel(model_b)))

    add("C4_GR_vs_C4_std", "C4", "C4-GR")
    add("C4P_GR_vs_C4P_std", "C4P", "C4P-GR")
    add("C4_GRaug_vs_C4_std", "C4", "C4-GR-aug")
    add("C4P_GRaug_vs_C4P_std", "C4P", "C4P-GR-aug")
    b07_path = RES / "stage4b_mlp_fixed_predictions.tsv"
    if b07_path.exists() and "C4P-GR" in have:
        b07 = pd.read_csv(b07_path, sep="\t")
        b07 = b07[b07.model == "B07-N_inter"][["pair_id", "y_true", "y_pred"]] \
            .set_index("pair_id")
        comparisons.append(("C4P_GR_vs_B07_mlp", b07, sel("C4P-GR")))
        if "C4P-GR-aug" in have:
            comparisons.append(("C4P_GRaug_vs_B07_mlp", b07,
                                sel("C4P-GR-aug")))
    boots = [boot(a, b, fmap, label) for label, a, b in comparisons]
    summary["bootstrap"] = {b["label"]: b for b in boots}
    (RES / f"stage4b_{args.tag}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    print()
    for k, v in sorted(((k, v) for k, v in summary.items() if k != "bootstrap"),
                       key=lambda kv: kv[1]["pooled_mae"]):
        print(f"{k:<14} dim {v['n_features']:>5}  PCC {v['pooled_pcc']:.4f}  "
              f"MAE {v['pooled_mae']:.4f}  rho {v['rho_chosen']}")
    print()
    for b in boots:
        print(f"{b['label']:<22} delta_MAE {b['observed_delta_mae']:+.4f}  "
              f"CI [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]  "
              f"crosses0 {b['crosses_zero']}  p_b_better {b['p_b_better']:.3f}")
    print(f"done ({time.perf_counter() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
