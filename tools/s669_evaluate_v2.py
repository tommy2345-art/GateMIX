#!/usr/bin/env python3
"""Audited S669 evaluation v2: strict 5-fold integrity + full paired statistics."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from stage5_m3_delta_diagnostics import fam_boot_mae, fam_boot_mean  # noqa: E402

RES = REPO / "results"
PROC = REPO / "data" / "processed"
OUT = RES / "s669"
PRED = OUT / "predictions"
DEEP = ["M1-Global", "M2", "M3", "M4", "M5",
        "M5-StaticGate", "M5-noSym", "M5-noLLR", "M5-noLocal"]
BASE = ["B02e", "LLR-only", "B06", "C4P-GR", "B07-paired", "C4-GR"]
MODELS = DEEP + BASE
BIDI = {"M1-Global", "M2", "M3", "M4", "M5", "M5-StaticGate",
        "M5-noSym", "M5-noLLR", "M5-noLocal", "B07-paired"}


def labels_and_fmap():
    seq = pd.read_csv(PROC / "s669_sequence_verified.tsv", sep="\t")
    feats = pd.read_csv(PROC / "s669_structure_feature_index.tsv", sep="\t")
    hg = pd.read_csv(REPO / "data/splits/homology_groups.tsv", sep="\t")
    fam = feats[["sample_id", "reference_sequence_id"]].merge(
        hg[["reference_sequence_id", "homology_group_id"]],
        on="reference_sequence_id", how="left")
    d = seq[["sample_id", "pair_id", "ddg"]].merge(fam, on="sample_id")
    assert len(d) == 669 and d.sample_id.is_unique
    assert d.homology_group_id.notna().all()
    return d.set_index("sample_id"), d.set_index("sample_id").homology_group_id


def load_model(name, ids):
    files = sorted(PRED.glob(f"deep_{name}_fold*.tsv"))
    if not files:
        files = sorted(PRED.glob(f"baseline_{name}_fold*.tsv"))
    assert len(files) == 5, (name, len(files))
    assert [p.name for p in files] == [
        (f"deep_{name}_fold{k}.tsv" if name in DEEP
         else f"baseline_{name}_fold{k}.tsv") for k in range(5)], name
    frames, per_fold = [], []
    for k, p in enumerate(files):
        x = pd.read_csv(p, sep="\t")
        assert len(x) == 669 and x.sample_id.is_unique, (p, len(x))
        x = x.set_index("sample_id")
        assert set(x.index) == set(ids), p
        assert np.isfinite(x.y_pred.to_numpy(float)).all(), p
        if name in BIDI:
            assert np.isfinite(x.y_pred_rev.to_numpy(float)).all(), p
        else:
            assert x.y_pred_rev.isna().all(), p
        frames.append(x)
        per_fold.append({"model": name, "fold": k,
                         "n": int(len(x)),
                         "mae": float(np.abs(x.y_pred - x.ddg
                                             if "ddg" in x else np.nan).mean())
                         if "ddg" in x else None})
    f = pd.concat([x.y_pred.rename(f"f{k}") for k, x in enumerate(frames)],
                  axis=1)
    r = pd.concat([x.y_pred_rev.rename(f"r{k}") for k, x in enumerate(frames)],
                  axis=1)
    assert f.notna().all().all(), name
    assert (r.notna().sum(axis=1) == 5).all() if name in BIDI else r.isna().all().all()
    return (f.mean(axis=1), r.mean(axis=1) if name in BIDI
            else pd.Series(np.nan, index=f.index), frames)


def base_metrics(y, p, r):
    y = np.asarray(y, float); p = np.asarray(p, float)
    slope, intercept = np.polyfit(y, p, 1)
    ss = ((y - y.mean()) ** 2).sum()
    out = {"n": int(len(y)), "mae": float(np.abs(p - y).mean()),
           "rmse": float(np.sqrt(((p - y) ** 2).mean())),
           "pcc": float(pearsonr(p, y)[0]),
           "scc": float(spearmanr(p, y)[0]),
           "r2": float(1 - ((p - y) ** 2).sum() / ss) if ss else None,
           "bias": float((p - y).mean()), "slope": float(slope),
           "pred_std": float(np.std(p, ddof=0))}
    if r is not None and np.isfinite(r).all():
        r = np.asarray(r, float)
        out["reverse_mae"] = float(np.abs(r + y).mean())
        out["reverse_pcc"] = float(pearsonr(r, -y)[0])
        out["total_mae"] = float(0.5 * (out["mae"] + out["reverse_mae"]))
        out["total_pcc"] = float(pearsonr(
            np.r_[p, r], np.r_[y, -y])[0])
        out["projected_mae"] = float(np.abs(0.5 * (p - r) - y).mean())
        out["anti_mae"] = float(np.abs(p + r).mean())
        out["anti_ratio"] = float(np.abs(p + r).sum()
                                  / (np.abs(p).sum() + np.abs(r).sum()))
    return out


def macro_boot(a, b, fmap, col, reps=2000, seed=42):
    """Family-mean metric delta b-a with family bootstrap."""
    j = pd.concat([a[col].rename("a"), b[col].rename("b")], axis=1) \
        .join(fmap.rename("fam"))
    g = j.groupby("fam")[["a", "b"]].mean()
    delta = (g.b - g.a).to_numpy(float)
    rng = np.random.default_rng(seed)
    vals = np.array([delta[rng.integers(0, len(delta), len(delta))].mean()
                     for _ in range(reps)])
    return {"delta": float(delta.mean()),
            "ci95": [float(np.percentile(vals, 2.5)),
                     float(np.percentile(vals, 97.5))],
            "crosses_zero": bool(np.percentile(vals, 2.5) < 0
                                 < np.percentile(vals, 97.5))}


def ratio_boot(a, b, fmap, reps=2000, seed=42):
    """Family bootstrap of anti_ratio(b)-anti_ratio(a)."""
    j = pd.concat([a[["anti_abs", "amp"]].add_suffix("_a"),
                   b[["anti_abs", "amp"]].add_suffix("_b")], axis=1) \
        .join(fmap.rename("fam"))
    g = j.fam.astype(str).to_numpy()
    uniq = np.unique(g)
    where = {k: np.where(g == k)[0] for k in uniq}
    rng = np.random.default_rng(seed)

    def rat(x, suf):
        anti = x[f"anti_abs_{suf}"].sum()
        amp = x[f"amp_{suf}"].sum()
        return anti / amp if amp else np.nan
    vals = []
    for _ in range(reps):
        s = np.concatenate([where[k] for k in rng.choice(uniq, len(uniq),
                                                         replace=True)])
        vals.append(rat(j.iloc[s], "b") - rat(j.iloc[s], "a"))
    vals = np.array(vals)
    return {"delta": float(rat(j, "b") - rat(j, "a")),
            "ci95": [float(np.percentile(vals, 2.5)),
                     float(np.percentile(vals, 97.5))],
            "crosses_zero": bool(np.percentile(vals, 2.5) < 0
                                 < np.percentile(vals, 97.5))}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Aggregate the shipped five-fold S669 predictions into "
                    "ensemble metrics, paired statistics and an integrity report.")
    ap.add_argument("--model", default=None,
                    help="evaluate a single model (e.g. M4); default: all 15")
    args = ap.parse_args()
    if args.model is not None and args.model not in MODELS:
        ap.error(f"unknown model {args.model!r}; choose from {', '.join(MODELS)}")
    models = [args.model] if args.model else MODELS
    if args.model:
        OUT_GLOB_DEEP = PRED.glob(f"deep_{args.model}_fold*.tsv")
        if not list(OUT_GLOB_DEEP) and not list(PRED.glob(f"baseline_{args.model}_fold*.tsv")):
            ap.error(f"no fold predictions found for {args.model} under {PRED}")

    labels, fmap = labels_and_fmap()
    ids = labels.index
    ens, frames = {}, {}
    fold_rows, integrity = [], {"models": {}, "files": 0, "ensemble_rows": 0}
    for name in models:
        f, r, fr = load_model(name, ids)
        e = pd.DataFrame({"y_pred": f, "y_pred_rev": r,
                          "y_true": labels.ddg}).loc[ids]
        e["ddg"] = e.y_true
        ens[name] = e
        frames[name] = fr
        integrity["files"] += len(fr)
        integrity["models"][name] = {
            "folds": len(fr), "n": int(len(e)),
            "forward_finite": bool(np.isfinite(e.y_pred).all()),
            "reverse_finite": (bool(np.isfinite(e.y_pred_rev).all())
                               if name in BIDI else "not_applicable"),
            "members_per_sample": 5}
        for z in fr:
            z["ddg"] = e.ddg
            z["mae"] = float(np.abs(z.y_pred - e.ddg).mean()) \
                if "y_pred" in z else None
        fold_rows.extend(fr)
    integrity["ensemble_rows"] = len(models) * 669
    (OUT / "s669_integrity_check.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8")

    rows = []
    for name, e in ens.items():
        m = base_metrics(e.ddg, e.y_pred,
                         e.y_pred_rev if name in BIDI else None)
        m["model"] = name
        m["per_fold_anti_mean"] = (
            float(np.mean([(x.y_pred + x.y_pred_rev).abs().mean()
                           for x in frames[name]])) if name in BIDI else None)
        rows.append(m)
    met = pd.DataFrame(rows)
    met.to_csv(OUT / "s669_metrics_v2.tsv", sep="\t", index=False)

    # per fold metrics
    pf = []
    for name, fr in frames.items():
        for k, x in enumerate(fr):
            x = x.copy()
            x["ddg"] = labels.ddg.reindex(x.index)
            d = base_metrics(x.ddg, x.y_pred,
                             x.y_pred_rev if name in BIDI else None)
            d.update({"model": name, "fold": k})
            pf.append(d)
    pd.DataFrame(pf).to_csv(OUT / "s669_per_fold_metrics_v2.tsv",
                            sep="\t", index=False)

    # long predictions
    long = []
    for name, e in ens.items():
        for sid, z in e.iterrows():
            rec = {"model": name, "sample_id": sid,
                   "y_true": z.y_true, "y_pred": z.y_pred}
            if name in BIDI:
                rec.update({"y_pred_rev": z.y_pred_rev,
                            "y_projected": 0.5 * (z.y_pred - z.y_pred_rev)})
            long.append(rec)
    pd.DataFrame(long).to_csv(OUT / "s669_predictions_v2.tsv", sep="\t",
                              index=False)

    # family metrics
    fam_rows = []
    for name, e in ens.items():
        x = e.join(fmap.rename("fam"))
        for fid, q in x.groupby("fam"):
            fam_rows.append({
                "model": name, "family": fid, "n": len(q),
                "mae": float(np.abs(q.y_pred - q.y_true).mean()),
                "anti_mae": (float((q.y_pred + q.y_pred_rev).abs().mean())
                             if name in BIDI else None)})
    pd.DataFrame(fam_rows).to_csv(OUT / "s669_family_metrics_v2.tsv",
                                  sep="\t", index=False)

    # all ordered pairs
    comps = []
    for ref in models:
        for name in models:
            if name == ref:
                continue
            c = {"candidate": name, "reference": ref}
            c["delta_mae"] = fam_boot_mae(
                ens[ref][["y_true", "y_pred"]].rename(
                    columns={"y_pred": "y_pred"}),
                ens[name][["y_true", "y_pred"]].rename(
                    columns={"y_pred": "y_pred"}),
                fmap)
            if ref in BIDI and name in BIDI:
                c["delta_anti"] = fam_boot_mean(
                    (ens[name].y_pred + ens[name].y_pred_rev).abs()
                    - (ens[ref].y_pred + ens[ref].y_pred_rev).abs(), fmap)
                aa = pd.DataFrame({"anti_abs": (ens[ref].y_pred
                                                + ens[ref].y_pred_rev).abs(),
                                   "amp": ens[ref].y_pred.abs()
                                   + ens[ref].y_pred_rev.abs()})
                bb = pd.DataFrame({"anti_abs": (ens[name].y_pred
                                                + ens[name].y_pred_rev).abs(),
                                   "amp": ens[name].y_pred.abs()
                                   + ens[name].y_pred_rev.abs()})
                c["delta_anti_ratio"] = ratio_boot(aa, bb, fmap)
            c["delta_macro_mae"] = macro_boot(
                ens[ref].assign(mae=(ens[ref].y_pred - ens[ref].y_true).abs()),
                ens[name].assign(mae=(ens[name].y_pred - ens[name].y_true).abs()),
                fmap, "mae")
            comps.append(c)
    pd.DataFrame(comps).to_csv(OUT / "s669_paired_comparison_v2.tsv",
                               sep="\t", index=False)

    out = {"n_records": len(labels),
           "n_families": int(labels.homology_group_id.nunique()),
           "n_models": len(models),
           "metrics": met.to_dict(orient="records"),
           "integrity": integrity,
           "note": ("S669 labels used only for evaluation after predictions "
                    "were frozen. All 210 ordered pairs computed.")}
    (OUT / "s669_results_v2.json").write_text(
        json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(met[["model", "mae", "pcc", "reverse_mae", "total_mae",
               "projected_mae", "anti_mae"]].round(4).to_string(index=False))
    print("files", integrity["files"], "ensemble", integrity["ensemble_rows"],
          "pairs", len(comps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
