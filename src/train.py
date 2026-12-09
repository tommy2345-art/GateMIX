#!/usr/bin/env python3
"""
train.py — stage 4A: baselines and Masked-BiGRU, one evaluation entry point.

All metrics are computed on kcal/mol through src/metrics.py; the model trains on
ddg/5 and the predictions are multiplied back exactly once here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from datasets.paired_ddg_dataset import (PairedDDGDataset, cache_path, collate,  # noqa: E402
                                        load_index, pair_table)
from metrics import evaluate_predictions, per_group_mae  # noqa: E402
from models.masked_bigru import MaskedBiGRU  # noqa: E402

RES = REPO / "results"
SPLITS = REPO / "data" / "splits"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SCALE, LAM_MAX = 5.0, 0.2
ALPHAS = [0.01, 0.1, 1, 10, 100, 1000, 10000, 100000, 1000000]


def inner_split(pairs, val_frac=0.2):
    g = (pairs.groupby("homology_group_id").size().reset_index(name="n")
         .sort_values(["n", "homology_group_id"], ascending=[False, True]))
    target, seen, val = int(round(len(pairs) * val_frac)), 0, []
    for _, row in g.iterrows():
        if seen >= target:
            break
        val.append(row.homology_group_id)
        seen += int(row.n)
    m = pairs.homology_group_id.isin(val)
    return pairs[~m].reset_index(drop=True), pairs[m].reset_index(drop=True)


def local_diff(pairs):
    out = []
    for _, r in pairs.iterrows():
        wt = torch.load(cache_path(r.source_cache_key), weights_only=True)
        mt = torch.load(cache_path(r.target_cache_key), weights_only=True)
        i = int(r.local_position0)
        out.append((mt[i] - wt[i]).numpy())
    return np.stack(out).astype(np.float64)


def fit_ridge(X, y, groups, centered=False, intercept=True):
    steps = [("scale", StandardScaler(with_mean=centered))] if centered or not intercept else []
    pipe = Pipeline(steps + [("ridge", Ridge(fit_intercept=intercept))])
    grid = {"ridge__alpha": ALPHAS}
    s = GridSearchCV(pipe, grid, cv=GroupKFold(n_splits=3),
                     scoring="neg_mean_absolute_error", n_jobs=1, refit=True)
    s.fit(X, y, groups=groups)
    return s, s.best_params_["ridge__alpha"]


def baselines(pairs: pd.DataFrame) -> tuple[list, pd.DataFrame]:
    tr, va = inner_split(pairs)
    y = pairs.ddg.to_numpy(float)
    idx_tr = pairs.pair_id.isin(set(tr.pair_id)).to_numpy()
    idx_va = ~idx_tr
    g_tr = pairs[idx_tr].homology_group_id.to_numpy()
    rows, preds = [], []

    def record(name, yt, yp, extra=None):
        m = evaluate_predictions(yt, yp)
        rows.append({"model": name, **m, **(extra or {})})

    record("B00_mean", y[idx_va], np.full(idx_va.sum(), y[idx_tr].mean()))
    record("B00_median", y[idx_va], np.full(idx_va.sum(), float(np.median(y[idx_tr]))))

    dv = pairs.delta_volume.to_numpy(float)
    dh = pairs.delta_hydropathy.to_numpy(float)
    X_dvh = np.c_[dv, dh]
    s, a = fit_ridge(X_dvh[idx_tr], y[idx_tr], g_tr)
    record("B01_ridge_dVdH", y[idx_va], s.predict(X_dvh[idx_va]), {"alpha": a})

    D = local_diff(pairs)
    np.save(RES / "_local_diff_fold.npy", D)

    # B02-a: the original, kept as the historical record of this attempt
    m0 = Ridge(alpha=1.0).fit(D[idx_tr], y[idx_tr])
    record("B02a_ridge_raw_alpha1", y[idx_va], m0.predict(D[idx_va]))

    for tag, centered, intercept in (("B02b_scaled_intercept", True, True),
                                     ("B02d_nomean_nointercept", False, False)):
        s, a = fit_ridge(D[idx_tr], y[idx_tr], g_tr, centered=centered, intercept=intercept)
        record(tag, y[idx_va], s.predict(D[idx_va]), {"alpha": a})

    if "llr_legacy" in pairs:
        llr = pairs.llr_legacy.astype(float).fillna(0.0).to_numpy()
        m = Ridge(alpha=1.0).fit(llr[idx_tr, None], y[idx_tr])
        record("B05_llr_only", y[idx_va], m.predict(llr[idx_va, None]))
        X3 = np.c_[llr, dv, dh]
        s, a = fit_ridge(X3[idx_tr], y[idx_tr], g_tr)
        record("B06_llr_dVdH", y[idx_va], s.predict(X3[idx_va]), {"alpha": a})

    # B03 local MLP on the same split
    torch.manual_seed(42)
    mlp = nn.Sequential(nn.Linear(D.shape[1], 128), nn.GELU(), nn.Dropout(0.2),
                        nn.Linear(128, 1)).to(DEV)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.tensor(D[idx_tr], dtype=torch.float32, device=DEV)
    yt = torch.tensor(y[idx_tr] / SCALE, dtype=torch.float32, device=DEV)
    Xv = torch.tensor(D[idx_va], dtype=torch.float32, device=DEV)
    best, state = 1e9, None
    for ep in range(300):
        mlp.train()
        loss = ((mlp(Xt).squeeze(-1) - yt) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep % 10 == 9:
            mlp.eval()
            with torch.inference_mode():
                pv = mlp(Xv).squeeze(-1).cpu().numpy() * SCALE
            mae = float(np.abs(y[idx_va] - pv).mean())
            if mae < best:
                best, state = mae, {k: v.clone() for k, v in mlp.state_dict().items()}
    mlp.load_state_dict(state)
    mlp.eval()
    with torch.inference_mode():
        pv = mlp(Xv).squeeze(-1).cpu().numpy() * SCALE
    record("B03_local_mlp", y[idx_va], pv)

    for name, yt_, yp_ in [("B03_local_mlp", y[idx_va], pv)]:
        preds.append(pd.DataFrame({"model": name, "pair_id": pairs[idx_va].pair_id.values,
                                   "y_true": yt_, "y_pred": yp_}))
    return rows, pd.concat(preds, ignore_index=True)


def run_fold(pairs, fold, epochs, patience=12, bs=4, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va = inner_split(pairs)
    (pd.concat([tr.assign(inner="train", outer_fold=fold)[["pair_id", "homology_group_id",
                                                          "inner", "outer_fold"]],
                va.assign(inner="val", outer_fold=fold)[["pair_id", "homology_group_id",
                                                        "inner", "outer_fold"]]])
     .to_csv(SPLITS / f"inner_validation_fold{fold}.tsv", sep="\t", index=False))

    dtr = DataLoader(PairedDDGDataset(tr), batch_size=bs, shuffle=True,
                     collate_fn=collate, drop_last=True)
    dva = DataLoader(PairedDDGDataset(va), batch_size=bs, shuffle=False, collate_fn=collate)

    model = MaskedBiGRU().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    mse = nn.MSELoss()
    best_mae, best_state, bad, curve = 1e9, None, 0, []

    for ep in range(epochs):
        model.train()
        lam = min(LAM_MAX, 0.02 * (ep + 1))
        t0, tot = time.time(), 0.0
        for b in dtr:
            wt, mt = b["wt"].to(DEV), b["mut"].to(DEV)
            y, pos, lens = b["y"].to(DEV), b["pos"].to(DEV), b["lens"]
            pf, pr = model(wt, mt, lens, pos), model(mt, wt, lens, pos)
            loss = 0.5 * (mse(pf, y) + mse(pr, -y)) + lam * ((pf + pr) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            tot += float(loss)

        model.eval()
        ys, ps, tr_p, tr_y = [], [], [], []
        with torch.inference_mode():
            for b in dva:
                ys += (b["y"] * SCALE).tolist()
                ps += (model(b["wt"].to(DEV), b["mut"].to(DEV), b["lens"],
                             b["pos"].to(DEV)).cpu() * SCALE).tolist()
            for b in dtr:
                tr_p += (model(b["wt"].to(DEV), b["mut"].to(DEV), b["lens"],
                               b["pos"].to(DEV)).cpu() * SCALE).tolist()
                tr_y += (b["y"] * SCALE).tolist()
        vm = evaluate_predictions(ys, ps)
        tm = evaluate_predictions(tr_y, tr_p)
        curve.append({"epoch": ep + 1, "train_loss": tot / max(1, len(dtr)),
                      "train_mae": tm["mae"], "train_pcc": tm["pcc"],
                      "val_mae": vm["mae"], "val_pcc": vm["pcc"], "val_rmse": vm["rmse"],
                      "pred_std": vm["pred_std"], "grad_norm": gn, "lam": lam,
                      "seconds": round(time.time() - t0, 1)})
        print(f"  ep{ep+1:02d} loss={curve[-1]['train_loss']:.4f} "
              f"train_mae={tm['mae']:.4f} val_mae={vm['mae']:.4f} "
              f"val_pcc={vm['pcc']:+.4f}", flush=True)
        if vm["mae"] < best_mae - 1e-4:
            best_mae, bad = vm["mae"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f"  early stop at epoch {ep+1}")
                break
    model.load_state_dict(best_state)
    model.eval()
    ys, ps = [], []
    with torch.inference_mode():
        for b in dva:
            ys += (b["y"] * SCALE).tolist()
            ps += (model(b["wt"].to(DEV), b["mut"].to(DEV), b["lens"],
                         b["pos"].to(DEV)).cpu() * SCALE).tolist()
    return {"fold": fold, "inner_train": len(tr), "inner_val": len(va),
            "best_val_mae": best_mae, "curve": curve,
            "final": evaluate_predictions(ys, ps)}, pd.DataFrame(
        {"pair_id": va.pair_id.values, "y_true": ys, "y_pred": ps})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--baselines-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    pairs = pair_table(load_index())
    outer = pairs[pairs.verified_fold == args.fold].reset_index(drop=True)
    p = pairs[pairs.verified_fold != args.fold].reset_index(drop=True)
    print(f"outer fold {args.fold} held out: {len(outer)} pairs "
          f"({outer.homology_group_id.nunique()} families)")
    print(f"training pool: {len(p)} pairs, {p.homology_group_id.nunique()} families")

    base_rows, base_pred = baselines(p)
    pd.DataFrame(base_rows).to_csv(RES / f"stage4a_baseline_fold{args.fold}.tsv",
                                   sep="\t", index=False)
    base_pred.to_csv(RES / f"stage4a_baseline_predictions_fold{args.fold}.tsv",
                     sep="\t", index=False)
    print(pd.DataFrame(base_rows)[["model", "n", "pcc", "mae", "rmse"]].to_string(index=False))
    if args.baselines_only:
        return 0

    res, pred = run_fold(p, args.fold, args.epochs)
    pred.to_csv(RES / f"stage4a_fold{args.fold}_predictions.tsv", sep="\t", index=False)
    pd.DataFrame(res["curve"]).to_csv(RES / f"stage4a_fold{args.fold}_learning_curve.tsv",
                                      sep="\t", index=False)
    (RES / f"stage4a_fold{args.fold}_metrics.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res["final"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
