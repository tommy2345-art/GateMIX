#!/usr/bin/env python3
"""
train_fold0.py — formal Fold 0 protocol for stage 4A.

Stage 1: fit on the frozen inner-train (1521 pairs), early-stop on inner-val (439)
         MAE, and record the selected epoch.
Stage 2: re-initialise and refit on the whole outer-train pool (1960 pairs) for
         that epoch count, with a fixed schedule.
Stage 3: evaluate the held-out outer fold (490 pairs, 980 directional records).

The outer fold is never used for any choice.  Every epoch appends to the learning
curve on disk and refreshes `last.pt`; an improving inner-val MAE refreshes
`best.pt`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from datasets.paired_ddg_dataset import (PairedDDGDataset, cache_path, collate,  # noqa: E402
                                        load_index, pair_table)
from metrics import evaluate_predictions  # noqa: E402
from models.masked_bigru import MaskedBiGRU  # noqa: E402
from preprocess.split_audit import inner_split, split_outer_fold  # noqa: E402

RES = REPO / "results"
CKPT_BASE = REPO / "checkpoints" / "masked_bigru" / "verified_p25" / "seed42"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SCALE, LAM_MAX, ALPHAS = 5.0, 0.2, [0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]


def atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def save_ckpt(obj, path: Path) -> None:
    """Atomic: a killed process must never leave a truncated checkpoint."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_tsv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, path)


def train_epochs(tr, va, epochs, patience, tag, curve_path, ckpt_dir, resume=False):
    torch.manual_seed(42)
    np.random.seed(42)
    dtr = DataLoader(PairedDDGDataset(tr), batch_size=4, shuffle=True,
                     collate_fn=collate, drop_last=False)
    dva = DataLoader(PairedDDGDataset(va), batch_size=4, shuffle=False, collate_fn=collate)

    model = MaskedBiGRU().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    mse = nn.MSELoss()
    best, best_ep, bad, curve, lr_seq = 1e9, 0, 0, [], []
    start_ep = 1
    if resume and (ckpt_dir / "last.pt").exists():
        st = torch.load(ckpt_dir / "last.pt", map_location=DEV, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optim"])
        start_ep = int(st["epoch"]) + 1
        best = float(st.get("best_val_mae", 1e9))
        bad = int(st.get("patience_left", patience))
        bad = patience - bad if bad <= patience else 0
        print(f"  [{tag}] resumed from epoch {start_ep - 1}", flush=True)
    for ep in range(start_ep, epochs + 1):
        model.train()
        lam = min(LAM_MAX, 0.02 * ep)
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
        lr_seq.append(opt.param_groups[0]["lr"])

        model.eval()
        ys, ps, ys_r, ps_r = [], [], [], []
        with torch.inference_mode():
            for b in dva:
                wt, mt = b["wt"].to(DEV), b["mut"].to(DEV)
                y, pos, lens = b["y"].to(DEV), b["pos"].to(DEV), b["lens"]
                ys += (y * SCALE).tolist()
                ps += (model(wt, mt, lens, pos).cpu() * SCALE).tolist()
                ys_r += (-y * SCALE).tolist()
                ps_r += (model(mt, wt, lens, pos).cpu() * SCALE).tolist()
        m = evaluate_predictions(ys, ps)
        mr = evaluate_predictions(ys_r, ps_r)
        rec = {"stage": tag, "epoch": ep, "train_loss": tot / max(1, len(dtr)),
               "val_mae": m["mae"], "val_rmse": m["rmse"], "val_pcc": m["pcc"],
               "val_mae_rev": mr["mae"], "val_pcc_rev": mr["pcc"],
               "pred_std": m["pred_std"], "grad_norm": gn, "lam": round(lam, 3),
               "lr": lr_seq[-1], "seconds": round(time.time() - t0, 1),
               "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)
               if DEV == "cuda" else None}
        curve.append(rec)
        old = pd.read_csv(curve_path, sep="\t") if curve_path.exists() else pd.DataFrame()
        atomic_tsv(pd.concat([old, pd.DataFrame([rec])], ignore_index=True), curve_path)

        state = {"model": model.state_dict(), "optim": opt.state_dict(), "epoch": ep,
                 "best_val_mae": best, "patience_left": patience - bad,
                 "config": {"seed": 42, "lr": 5e-4, "wd": 1e-4, "batch_pairs": 4,
                            "feat": "corrected_center1022", "split": "verified_p25",
                            "tag": tag}}
        save_ckpt(state, ckpt_dir / "last.pt")
        print(f"  [{tag}] ep{ep:02d} loss={rec['train_loss']:.4f} "
              f"val_mae={m['mae']:.4f} val_pcc={m['pcc']:+.4f} "
              f"({rec['seconds']}s)", flush=True)

        if m["mae"] < best - 1e-4:
            best, best_ep, bad = m["mae"], ep, 0
            save_ckpt(state | {"best_val_mae": best}, ckpt_dir / "best.pt")
        else:
            bad += 1
            if bad >= patience:
                print(f"  [{tag}] early stop at epoch {ep} (best {best_ep})", flush=True)
                break
    return {"best_val_mae": best, "best_epoch": best_ep, "epochs_run": len(curve),
            "lr_sequence": lr_seq, "curve": curve}


def refit(tr_all, epochs, tag, curve_path, ckpt_dir):
    """Stage 2: same schedule, all outer-train pairs, no validation-based choices."""
    torch.manual_seed(42)
    np.random.seed(42)
    dl = DataLoader(PairedDDGDataset(tr_all), batch_size=4, shuffle=True,
                    collate_fn=collate, drop_last=False)
    model = MaskedBiGRU().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    mse = nn.MSELoss()
    for ep in range(1, epochs + 1):
        model.train()
        lam = min(LAM_MAX, 0.02 * ep)
        t0, tot = time.time(), 0.0
        for b in dl:
            wt, mt = b["wt"].to(DEV), b["mut"].to(DEV)
            y, pos, lens = b["y"].to(DEV), b["pos"].to(DEV), b["lens"]
            pf, pr = model(wt, mt, lens, pos), model(mt, wt, lens, pos)
            loss = 0.5 * (mse(pf, y) + mse(pr, -y)) + lam * ((pf + pr) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
        rec = {"stage": tag, "epoch": ep, "train_loss": tot / max(1, len(dl)),
               "seconds": round(time.time() - t0, 1)}
        old = pd.read_csv(curve_path, sep="\t") if curve_path.exists() else pd.DataFrame()
        atomic_tsv(pd.concat([old, pd.DataFrame([rec])], ignore_index=True), curve_path)
        save_ckpt({"model": model.state_dict(), "optim": opt.state_dict(),
                   "epoch": ep, "config": {"tag": tag, "epochs": epochs}},
                  ckpt_dir / "last.pt")
        print(f"  [{tag}] ep{ep:02d} loss={rec['train_loss']:.4f} ({rec['seconds']}s)",
              flush=True)
    return model


def predict(model, pairs):
    dl = DataLoader(PairedDDGDataset(pairs), batch_size=8, shuffle=False,
                    collate_fn=collate)
    ys, ps, yr, pr_ = [], [], [], []
    model.eval()
    with torch.inference_mode():
        for b in dl:
            wt, mt = b["wt"].to(DEV), b["mut"].to(DEV)
            y, pos, lens = b["y"].to(DEV), b["pos"].to(DEV), b["lens"]
            ys += (y * SCALE).tolist()
            ps += (model(wt, mt, lens, pos).cpu() * SCALE).tolist()
            yr += (-y * SCALE).tolist()
            pr_ += (model(mt, wt, lens, pos).cpu() * SCALE).tolist()
    return np.array(ys), np.array(ps), np.array(yr), np.array(pr_)


def local_diff(pairs):
    out = []
    for _, r in pairs.iterrows():
        i = int(r.local_position0)
        w = torch.load(cache_path(r.source_cache_key), weights_only=True)
        m = torch.load(cache_path(r.target_cache_key), weights_only=True)
        out.append((m[i] - w[i]).numpy())
    return np.stack(out).astype(np.float64)


def baselines(tr, te):
    y_tr = tr.ddg.to_numpy(float)
    y_te = te.ddg.to_numpy(float)
    g = tr.homology_group_id.to_numpy()
    rows, preds = [], []

    def rec(name, yp):
        m = evaluate_predictions(y_te, yp)
        rows.append({"model": name, **m})
        preds.append(pd.DataFrame({"model": name, "pair_id": te.pair_id.values,
                                   "y_true": y_te, "y_pred": yp}))
        return m

    rec("B00_mean", np.full(len(te), y_tr.mean()))
    rec("B00_median", np.full(len(te), float(np.median(y_tr))))

    X = np.c_[tr.delta_volume.to_numpy(float), tr.delta_hydropathy.to_numpy(float)]
    Xt = np.c_[te.delta_volume.to_numpy(float), te.delta_hydropathy.to_numpy(float)]
    s = GridSearchCV(Pipeline([("sc", StandardScaler()), ("r", Ridge())]),
                     {"r__alpha": ALPHAS}, cv=GroupKFold(n_splits=3),
                     scoring="neg_mean_absolute_error", n_jobs=1).fit(X, y_tr, groups=g)
    rec("B01_ridge_dVdH", s.predict(Xt))

    D, Dt = local_diff(tr), local_diff(te)
    np.save(RES / "_local_diff_train.npy", D)
    np.save(RES / "_local_diff_test.npy", Dt)
    for name, centered, icept in (("B02b_scaled_ridge", True, True),
                                  ("B02d_nomean_nointercept", False, False)):
        steps = [("sc", StandardScaler(with_mean=centered))] if (centered or not icept) else []
        s = GridSearchCV(Pipeline(steps + [("r", Ridge(fit_intercept=icept))]),
                         {"r__alpha": ALPHAS}, cv=GroupKFold(n_splits=3),
                         scoring="neg_mean_absolute_error",
                         n_jobs=1).fit(D, y_tr, groups=g)
        rec(name, s.predict(Dt))
    from sklearn.model_selection import GroupShuffleSplit
    tr_i, va_i = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                      .split(np.zeros(len(y_tr)), y_tr, groups=g))
    torch.manual_seed(42)
    mlp = nn.Sequential(nn.Linear(D.shape[1], 128), nn.GELU(), nn.Dropout(0.2),
                        nn.Linear(128, 1)).to(DEV)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt_ = torch.tensor(D[tr_i], dtype=torch.float32, device=DEV)
    yt_ = torch.tensor(y_tr[tr_i] / SCALE, dtype=torch.float32, device=DEV)
    Xv_ = torch.tensor(D[va_i], dtype=torch.float32, device=DEV)
    best, state = 1e9, None
    for ep in range(400):
        mlp.train()
        loss = ((mlp(Xt_).squeeze(-1) - yt_) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep % 10 == 9:
            mlp.eval()
            with torch.inference_mode():
                pv = mlp(Xv_).squeeze(-1).cpu().numpy() * SCALE
            mae = float(np.abs(y_tr[va_i] - pv).mean())
            if mae < best:
                best, state = mae, {k: v.clone() for k, v in mlp.state_dict().items()}
    mlp.load_state_dict(state)
    mlp.eval()
    with torch.inference_mode():
        rec("B03_local_mlp", mlp(torch.tensor(Dt, dtype=torch.float32, device=DEV))
            .squeeze(-1).cpu().numpy() * SCALE)
    return rows, pd.concat(preds, ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--baselines-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    global CKPT
    CKPT = CKPT_BASE / f"fold{args.fold}"
    CKPT.mkdir(parents=True, exist_ok=True)

    pairs = pair_table(load_index())
    tr_pool, te = split_outer_fold(pairs, args.fold)
    itr, iva = inner_split(tr_pool, args.fold)
    print(f"inner train {len(itr)} / inner val {len(iva)} / outer pool {len(tr_pool)} "
          f"/ outer eval {len(te)}")

    manifest = {
        "fold": args.fold, "split": "verified_p25", "feature": "corrected_center1022",
        "inner_train_pairs": len(itr), "inner_val_pairs": len(iva),
        "outer_pool_pairs": len(tr_pool), "outer_eval_pairs": len(te),
        "inner_train_sha256": __import__("hashlib").sha256(
            ",".join(sorted(itr.pair_id)).encode()).hexdigest(),
        "outer_eval_sha256": __import__("hashlib").sha256(
            ",".join(sorted(te.pair_id)).encode()).hexdigest(),
        "outer_eval_families": int(te.homology_group_id.nunique()),
        "outer_eval_proteins": int(te.canonical_protein_id.nunique()),
    }
    atomic_json(RES / f"stage4a_identity_fold{args.fold}.json", manifest)

    curve_path = RES / f"stage4a_fold{args.fold}_learning_curve.tsv"
    base_rows, base_preds = baselines(tr_pool, te)
    atomic_tsv(pd.DataFrame(base_rows), RES / f"stage4a_fold{args.fold}_baselines.tsv")
    atomic_tsv(base_preds, RES / f"stage4a_fold{args.fold}_baseline_predictions.tsv")
    print(pd.DataFrame(base_rows)[["model", "n", "pcc", "mae"]].to_string(index=False))
    if args.baselines_only:
        return 0

    s1 = train_epochs(itr, iva, args.max_epochs, args.patience, "inner",
                      curve_path, CKPT, resume=args.resume)
    print(f"stage 1 best epoch {s1['best_epoch']} (val MAE {s1['best_val_mae']:.4f})")
    model = refit(tr_pool, s1["best_epoch"], "refit", curve_path, CKPT)

    ys, ps, yr, pr_ = predict(model, te)
    pred = pd.DataFrame({
        "pair_id": np.repeat(te.pair_id.values, 1), "protein_id": te.canonical_protein_id.values,
        "homology_group_id": te.homology_group_id.values, "fold": args.fold,
        "y_true_f": ys, "y_pred_f": ps, "y_true_r": yr, "y_pred_r": pr_})
    atomic_tsv(pred, RES / f"stage4a_fold{args.fold}_predictions.tsv")

    fwd = evaluate_predictions(ys, ps)
    rev = evaluate_predictions(yr, pr_)
    both = evaluate_predictions(np.r_[ys, yr], np.r_[ps, pr_])
    anti = ps + pr_
    metrics = {"fold": args.fold, "forward": fwd, "reverse": rev, "combined": both,
               "anti_bias": float(np.mean(anti)),
               "anti_mae": float(np.mean(np.abs(anti))),
               "anti_rmse": float(np.sqrt(np.mean(anti ** 2))),
               "selected_epoch": s1["best_epoch"],
               "stage1_best_val_mae": s1["best_val_mae"],
               "outer_fold_families": manifest["outer_eval_families"]}
    atomic_json(RES / f"stage4a_fold{args.fold}_metrics.json", metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k != "forward"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
