#!/usr/bin/env python3
"""M3 Fold-4 paired error attribution + non-P00644 and Anti-MAE bootstrap."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))
from stage4b_gr_rerun import boot  # noqa: E402
from stage5_extra_stats import pcc_boot  # noqa: E402

RES = REPO / "results"
SPLITS = REPO / "data" / "splits"


def fam_boot_mean(delta, fmap, reps=2000, seed=42):
    g = fmap.reindex(delta.index).astype(str).to_numpy()
    v = delta.to_numpy(float)
    uniq = np.unique(g)
    where = {k: np.where(g == k)[0] for k in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        s = np.concatenate([where[k] for k in rng.choice(uniq, len(uniq),
                                                         replace=True)])
        vals.append(float(v[s].mean()))
    vals = np.array(vals)
    return {"mean_delta": float(v.mean()),
            "ci95": [float(np.percentile(vals, 2.5)),
                     float(np.percentile(vals, 97.5))],
            "crosses_zero": bool(np.percentile(vals, 2.5) < 0
                                 < np.percentile(vals, 97.5))}


def fam_boot_mae(a, b, fmap, reps=2000, seed=42):
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner",
               validate="one_to_one")
    g = fmap.reindex(j.index).astype(str).to_numpy()
    y = j.y_true_a.to_numpy(float)
    ea = np.abs(j.y_pred_a.to_numpy(float) - y)
    eb = np.abs(j.y_pred_b.to_numpy(float) - y)
    uniq = np.unique(g)
    where = {k: np.where(g == k)[0] for k in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        s = np.concatenate([where[k] for k in rng.choice(uniq, len(uniq),
                                                         replace=True)])
        vals.append(float(eb[s].mean() - ea[s].mean()))
    vals = np.array(vals)
    return {"n": int(len(j)),
            "observed_delta_mae": float(eb.mean() - ea.mean()),
            "ci95": [float(np.percentile(vals, 2.5)),
                     float(np.percentile(vals, 97.5))],
            "crosses_zero": bool(np.percentile(vals, 2.5) < 0
                                 < np.percentile(vals, 97.5))}


def frame(d, col="y_pred"):
    return d[["y_true", col]].rename(columns={col: "y_pred"})


def main() -> int:
    pairs = pd.read_csv(SPLITS / "outer_fold_assignments.tsv", sep="\t")
    pairs = pairs.drop_duplicates("pair_id").set_index("pair_id")
    m2 = pd.read_csv(RES / "stage5_M2_oof_predictions.tsv", sep="\t") \
        .set_index("pair_id")
    m3 = pd.read_csv(RES / "stage5_M3_oof_predictions.tsv", sep="\t") \
        .set_index("pair_id")
    m2 = m2.join(pairs[["canonical_protein_id", "homology_group_id"]])
    m3 = m3.join(pairs[["canonical_protein_id", "homology_group_id"]])

    d4 = m3[m3.fold == 4].join(
        m2[["y_pred", "y_pred_rev"]], rsuffix="_m2", how="inner")
    d4["err_m3"] = (d4.y_pred - d4.y_true).abs()
    d4["err_m2"] = (d4.y_pred_m2 - d4.y_true).abs()
    d4["delta"] = d4.err_m3 - d4.err_m2
    by_p = d4.groupby("canonical_protein_id").agg(
        n=("delta", "size"), mae_m3=("err_m3", "mean"),
        mae_m2=("err_m2", "mean"), delta_sum=("delta", "sum"),
        delta_mean=("delta", "mean")).sort_values("delta_sum", ascending=False)
    by_f = d4.groupby("homology_group_id").agg(
        n=("delta", "size"), delta_sum=("delta", "sum"),
        delta_mean=("delta", "mean")).sort_values("delta_sum", ascending=False)
    by_p.to_csv(RES / "stage5_M3_fold4_delta_by_protein.tsv", sep="\t")
    by_f.to_csv(RES / "stage5_M3_fold4_delta_by_family.tsv", sep="\t")

    top3 = by_p.head(3)
    total_abs = float(d4.err_m3.sum())
    top3_abs = float(d4[d4.canonical_protein_id.isin(top3.index)].err_m3.sum())
    # same 1968 records, non-P00644
    keep = ~m3.canonical_protein_id.astype(str).str.contains("P00644")
    m2n, m3n = m2[keep], m3[keep]
    fmap = pairs.homology_group_id
    out = {
        "fold4": {
            "n": int(len(d4)),
            "total_abs_error_m3": total_abs,
            "top3_proteins": top3.reset_index().to_dict("records"),
            "top3_abs_error_share": top3_abs / total_abs,
            "delta_sum": float(d4.delta.sum()),
            "delta_mean": float(d4.delta.mean()),
            "n_proteins_worse": int((by_p.delta_sum > 0).sum()),
            "n_proteins_better": int((by_p.delta_sum < 0).sum()),
            "top_worse": by_p.head(10).reset_index().to_dict("records"),
            "top_better": by_p.tail(10).sort_values(
                "delta_sum").reset_index().to_dict("records"),
        },
        "non_P00644": {
            "n": int(len(m3n)),
            "m2_forward": float(np.abs(m2n.y_pred - m2n.y_true).mean()),
            "m3_forward": float(np.abs(m3n.y_pred - m3n.y_true).mean()),
            "mae": fam_boot_mae(frame(m2n), frame(m3n), fmap),
            "pcc": pcc_boot(frame(m2n), frame(m3n), fmap),
        },
        "anti_mae": {
            "all": fam_boot_mean(
                (m3.y_pred + m3.y_pred_rev).abs()
                - (m2.y_pred + m2.y_pred_rev).abs(), fmap),
            "non_P00644": fam_boot_mean(
                (m3n.y_pred + m3n.y_pred_rev).abs()
                - (m2n.y_pred + m2n.y_pred_rev).abs(), fmap),
        },
    }
    (RES / "stage5_M3_fold4_delta_summary.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["fold4"], indent=2))
    print(json.dumps(out["non_P00644"], indent=2))
    print(json.dumps(out["anti_mae"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
