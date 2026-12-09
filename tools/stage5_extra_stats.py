#!/usr/bin/env python3
"""
stage5_extra_stats.py — CPU-only additions requested after the M2 report:

  * ΔPCC family bootstrap for M2 vs M1-Global (forward and projected);
  * M2 vs historical M1-Hybrid128 (forward and projected), with the caveat that
    this is an architecture comparison, not a pure local-width ablation;
  * SCC, bias, prediction std, R2 and anti-symmetry MAE for all three.

Uses the stored 2450-row OOF predictions; trains nothing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))
from metrics import evaluate_predictions  # noqa: E402
from stage4b_gr_rerun import boot  # noqa: E402

RES = REPO / "results"
SPLITS = REPO / "data" / "splits"


def metrics(y, p, anti=None):
    d = evaluate_predictions(y, p)
    out = {k: d[k] for k in ("mae", "pcc", "scc", "rmse", "r2", "bias",
                             "pred_std")}
    if anti is not None:
        out["anti_mae"] = float(np.abs(anti).mean())
    return out


def pcc_boot(a, b, fmap, reps=2000, seed=42):
    """Paired family bootstrap of ΔPCC = PCC_b - PCC_a."""
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner",
               validate="one_to_one")
    g = fmap.reindex(j.index).astype(str).to_numpy()
    y = j.y_true_a.to_numpy(float)
    pa, pb = j.y_pred_a.to_numpy(float), j.y_pred_b.to_numpy(float)
    uniq = np.unique(g)
    where = {k: np.where(g == k)[0] for k in uniq}
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(reps):
        s = np.concatenate([where[k] for k in rng.choice(uniq, len(uniq),
                                                         replace=True)])
        yy = y[s]
        if np.std(yy) == 0:
            continue
        deltas.append(float(pearsonr(pb[s], yy)[0] - pearsonr(pa[s], yy)[0]))
    d = np.array(deltas)
    return {"observed_delta_pcc": float(pearsonr(pb, y)[0] - pearsonr(pa, y)[0]),
            "ci95": [float(np.percentile(d, 2.5)),
                     float(np.percentile(d, 97.5))],
            "crosses_zero": bool(np.percentile(d, 2.5) < 0
                                 < np.percentile(d, 97.5)),
            "p_b_better": float((d > 0).mean())}


def main() -> int:
    pairs = pd.read_csv(SPLITS / "outer_fold_assignments.tsv", sep="\t")
    pairs = pairs.drop_duplicates("pair_id").set_index("pair_id")
    fmap = pairs.homology_group_id

    m2 = pd.read_csv(RES / "stage5_M2_oof_predictions.tsv", sep="\t") \
        .set_index("pair_id")
    mg = pd.read_csv(RES / "stage5_M1-Global_oof_predictions.tsv", sep="\t") \
        .set_index("pair_id")
    h = pd.read_csv(RES / "stage4a_oof_predictions.tsv", sep="\t") \
        .set_index("pair_id")

    # normalise the three prediction tables to common columns
    mg_f = mg[["y_true", "y_pred", "y_pred_rev", "y_projected"]].copy()
    m2_f = m2[["y_true", "y_pred", "y_pred_rev", "y_projected"]].copy()
    h_f = h[["y_true_f", "y_pred_f", "y_pred_r", "proj_f", "proj_r"]].copy()
    h_f = h_f.rename(columns={"y_true_f": "y_true", "y_pred_f": "y_pred",
                              "y_pred_r": "y_pred_rev"})
    h_f["y_projected"] = h_f["proj_f"]
    h_f = h_f[["y_true", "y_pred", "y_pred_rev", "y_projected"]]

    def aligned(df):
        return df.loc[mg_f.index]

    h_f = aligned(h_f)
    m2_f = aligned(m2_f)

    table = {
        "M1-Hybrid128": {"forward": metrics(h_f.y_true, h_f.y_pred,
                                            h_f.y_pred + h_f.y_pred_rev),
                         "projected": metrics(h_f.y_true, h_f.y_projected,
                                               h_f.y_projected - h_f.y_projected)},
        "M1-Global": {"forward": metrics(mg_f.y_true, mg_f.y_pred,
                                          mg_f.y_pred + mg_f.y_pred_rev),
                      "projected": metrics(mg_f.y_true, mg_f.y_projected,
                                            mg_f.y_projected - mg_f.y_projected)},
        "M2-Slice": {"forward": metrics(m2_f.y_true, m2_f.y_pred,
                                         m2_f.y_pred + m2_f.y_pred_rev),
                     "projected": metrics(m2_f.y_true, m2_f.y_projected,
                                           m2_f.y_projected - m2_f.y_projected)},
    }

    def frame(df, col):
        return df[["y_true", col]].rename(columns={col: "y_pred"})

    comparisons = {}
    for base_name, base in (("M1-Global", mg_f), ("M1-Hybrid128", h_f)):
        for tag, a_col, b_col in (("forward", "y_pred", "y_pred"),
                                  ("projected", "y_projected", "y_projected")):
            a = frame(base, a_col)
            b = frame(m2_f, b_col)
            key = f"M2_vs_{base_name}_{tag}"
            comparisons[key] = {
                "mae": boot(a, b, fmap, key),
                "pcc": pcc_boot(a, b, fmap),
            }

    out = {"metrics": table, "bootstrap": comparisons,
           "note": ("M2 vs M1-Hybrid128 changes local input representation "
                    "(2560 [d,p] vs 1280 mut), local width (256 vs 128) and "
                    "parameter count; it is not a pure width ablation.")}
    (RES / "stage5_extra_stats.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
