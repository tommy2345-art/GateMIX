#!/usr/bin/env python3
"""
train_stage5.py — one trainer for M1-Global, M1-Hybrid128, M2, M3, M4, M5.

The architecture is selected by name, not by the outer score.  Every model uses:

  * the same three BiGRU branches and the same local-slice construction;
  * the same paired forward/reverse loss and antisymmetry schedule as M1;
  * a scaler fitted on the inner-train rows for epoch selection, then refitted
    on the full outer-train pool before the final model;
  * the outer fold is touched only once, for prediction.

M3 uses [LLR, LLR_mask]; M4/M5 use the eight priors and eight masks.  Reverse
priors are sign-flipped only for the odd columns (LLR, dV, dH), then standardized
with the same forward scaler.

Smoke mode (`--smoke 16`) is a functional run, not a result: it limits the inner
train/val/outer rows and writes `_smoke` files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from datasets.paired_ddg_dataset import (PairedDDGDataset, collate,  # noqa: E402
                                         load_index, pair_table)
from datasets.paired_ddg_prior_dataset import (MASK1, MASK7, MASK8,  # noqa: E402
                                               PRIOR1, PRIOR7, PRIOR8,
                                               PairedDDGPriorDataset,
                                               collate_prior, fit_prior_scaler)
from metrics import evaluate_predictions  # noqa: E402
from models.gate_mix import GateMIX  # noqa: E402
from preprocess.split_audit import inner_split, split_outer_fold  # noqa: E402

RES = REPO / "results"
PROC = REPO / "data" / "processed"
CKPT = REPO / "checkpoints" / "stage5"
SCALE = 5.0
LAM_MAX = 0.2
DEV = "cuda" if torch.cuda.is_available() else "cpu"

MODELS = {
    "M1-Global": dict(local_dim=0, local_mode="mut", use_prior=False,
                      use_gate=False, prior_cols=[], mask_cols=[],
                      prior_signs=[], head=768),
    "M1-Hybrid128": dict(local_dim=128, local_mode="mut", use_prior=False,
                         use_gate=False, prior_cols=[], mask_cols=[],
                         prior_signs=[], head=896),
    "M2": dict(local_dim=256, local_mode="diff_prod", use_prior=False,
               use_gate=False, prior_cols=[], mask_cols=[],
               prior_signs=[], head=1024),
    "M3": dict(local_dim=256, local_mode="diff_prod", n_priors=1,
               use_prior=True, use_gate=False, prior_cols=PRIOR1,
               mask_cols=MASK1, prior_signs=[-1.0], head=1026),
    "M4": dict(local_dim=256, local_mode="diff_prod", n_priors=8,
               use_prior=True, use_gate=False, prior_cols=PRIOR8,
               mask_cols=MASK8,
               prior_signs=[-1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
               head=1040),
    "M5": dict(local_dim=256, local_mode="diff_prod", n_priors=8,
               use_prior=True, use_gate=True, prior_cols=PRIOR8,
               mask_cols=MASK8,
               prior_signs=[-1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
               head=1040),
    "M5-StaticGate": dict(local_dim=256, local_mode="diff_prod", n_priors=8,
                          use_prior=True, use_gate=True,
                          gate_mode="static", prior_cols=PRIOR8,
                          mask_cols=MASK8,
                          prior_signs=[-1.0, 1.0, 1.0, 1.0, 1.0,
                                       -1.0, -1.0, 1.0],
                          head=1040),
    "M5-noSym": dict(local_dim=256, local_mode="diff_prod", n_priors=8,
                     use_prior=True, use_gate=True, antisym=False,
                     prior_cols=PRIOR8, mask_cols=MASK8,
                     prior_signs=[-1.0, 1.0, 1.0, 1.0, 1.0,
                                  -1.0, -1.0, 1.0],
                     head=1040),
    "M5-noLLR": dict(local_dim=256, local_mode="diff_prod", n_priors=7,
                     use_prior=True, use_gate=True, prior_cols=PRIOR7,
                     mask_cols=MASK7,
                     prior_signs=[1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
                     head=1038),
    "M5-noLocal": dict(local_dim=0, local_mode="mut", n_priors=8,
                       use_prior=True, use_gate=True, prior_cols=PRIOR8,
                       mask_cols=MASK8,
                       prior_signs=[-1.0, 1.0, 1.0, 1.0, 1.0,
                                    -1.0, -1.0, 1.0],
                       head=784),
}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_tsv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, path)


def save_ckpt(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_status(path: Path, stage: str, **extra) -> None:
    payload = {"stage": stage,
               "updated": datetime.now(timezone.utc).isoformat(),
               **extra}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def config_sha256(cfg: dict, args) -> str:
    obj = {"model": args.model,
           "model_cfg": {k: v for k, v in cfg.items() if k != "prior_signs"},
           "prior_signs": cfg.get("prior_signs", []),
           "seed": args.seed, "lr": args.lr,
           "weight_decay": args.weight_decay,
           "batch_size": args.batch_size,
           "max_epochs": args.max_epochs, "patience": args.patience,
           "smoke": bool(args.smoke)}
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def prep_prior(raw, mask, mean, scale, signs=None):
    x = raw * signs if signs is not None else raw
    z = (x - mean) / scale
    return z * mask, mask


def run_model(model, b, device, mean, scale, signs=None, swap=False,
              return_gate=False):
    wt, mt = b["wt"].to(device), b["mut"].to(device)
    if swap:
        wt, mt = mt, wt
    prior = mask = None
    if model.use_prior:
        prior, mask = prep_prior(b["prior"].to(device), b["mask"].to(device),
                                 mean, scale, signs)
    return model(wt, mt, b["lens"], b["pos"], prior, mask,
                 return_gate=return_gate)


def make_ds(pairs, table, scaler, args=None):
    raw, mask = scaler.raw(table, pairs.pair_id)
    cache_root = None
    if args is not None and args.esm_root:
        cache_root = Path(args.esm_root)
    return PairedDDGPriorDataset(
        pairs, raw, mask, scale=SCALE,
        cache_mb=(args.cache_mb if args is not None else 0.0),
        cache_root=cache_root)


def make_loader(ds, args, shuffle: bool):
    kw = dict(batch_size=args.batch_size, shuffle=shuffle,
              collate_fn=collate_prior, drop_last=False)
    if args.num_workers > 0:
        kw.update(num_workers=args.num_workers, persistent_workers=True,
                  prefetch_factor=args.prefetch)
    return DataLoader(ds, **kw)


def val_mae(model, dl, device, mean, scale):
    model.eval()
    ys, ps = [], []
    with torch.inference_mode():
        for b in dl:
            p = run_model(model, b, device, mean, scale)
            ys += (b["y"] * SCALE).tolist()
            ps += (p.cpu() * SCALE).tolist()
    return float(np.abs(np.array(ys) - np.array(ps)).mean())


def train_inner(itr, iva, table, scaler, cfg, args, ckpt_dir, device,
                status_path: Path | None = None, config_sha: str = ""):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = GateMIX(**{k: v for k, v in cfg.items()
                       if k not in ("prior_signs", "antisym")}) \
        .to(device)
    assert model.head_input_dim == MODELS[args.model]["head"], (
        model.head_input_dim, MODELS[args.model]["head"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    mse = nn.MSELoss()
    mean = torch.tensor(scaler.mean, dtype=torch.float32, device=device)
    scale = torch.tensor(scaler.scale, dtype=torch.float32, device=device)
    signs = torch.tensor(cfg.get("prior_signs", []), dtype=torch.float32,
                         device=device) if cfg.get("use_prior") else None

    dl = make_loader(make_ds(itr, table, scaler, args), args, True)
    vdl = make_loader(make_ds(iva, table, scaler, args), args, False)
    curve, best, best_ep, bad, best_state = [], 1e9, 0, 0, None
    for ep in range(1, args.max_epochs + 1):
        model.train()
        lam = (min(LAM_MAX, 0.02 * ep)
               if cfg.get("antisym", True) else 0.0)
        t0, total, n = time.time(), 0.0, 0
        for b in dl:
            y = b["y"].to(device)
            pf = run_model(model, b, device, mean, scale)
            pr = run_model(model, b, device, mean, scale, signs=signs, swap=True)
            loss = 0.5 * (mse(pf, y) + mse(pr, -y)) \
                + lam * ((pf + pr) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            total += float(loss)
            n += 1
        mae = val_mae(model, vdl, device, mean, scale)
        rec = {"stage": "inner", "epoch": ep, "train_loss": total / max(1, n),
               "val_mae": mae, "lam": lam, "grad_norm": gn,
               "seconds": round(time.time() - t0, 2),
               "lr": opt.param_groups[0]["lr"]}
        curve.append(rec)
        atomic_tsv(pd.DataFrame(curve), ckpt_dir / "curve.tsv")
        if status_path is not None:
            write_status(status_path, "TRAINING", model=args.model,
                         fold=args.fold, epoch=ep,
                         max_epochs=args.max_epochs, best=best,
                         best_epoch=best_ep,
                         train_seconds=float(sum(r["seconds"] for r in curve)),
                         config_sha256=config_sha)
        print(f"  [{args.model} f{args.fold}] ep{ep:02d} loss={rec['train_loss']:.4f} "
              f"val_mae={mae:.4f} ({rec['seconds']}s)", flush=True)
        state = {"model": model.state_dict(), "optim": opt.state_dict(),
                 "epoch": ep, "best_val_mae": best,
                 "config": {"model": args.model, **cfg, "seed": args.seed,
                            "smoke": args.smoke}}
        save_ckpt(state, ckpt_dir / "last.pt")
        if mae < best - 1e-4:
            best, best_ep, bad = mae, ep, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            save_ckpt(state | {"best_val_mae": best}, ckpt_dir / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  [{args.model} f{args.fold}] early stop at {ep}, "
                      f"best {best_ep}", flush=True)
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, best_ep, best, curve


def refit_full(tr_pool, table, scaler, cfg, epochs, args, ckpt_dir, device,
               status_path: Path | None = None, config_sha: str = ""):
    torch.manual_seed(args.seed)
    model = GateMIX(**{k: v for k, v in cfg.items()
                       if k not in ("prior_signs", "antisym")}) \
        .to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    mse = nn.MSELoss()
    mean = torch.tensor(scaler.mean, dtype=torch.float32, device=device)
    scale = torch.tensor(scaler.scale, dtype=torch.float32, device=device)
    signs = torch.tensor(cfg.get("prior_signs", []), dtype=torch.float32,
                         device=device) if cfg.get("use_prior") else None
    dl = make_loader(make_ds(tr_pool, table, scaler, args), args, True)
    for ep in range(1, max(1, int(epochs)) + 1):
        model.train()
        lam = (min(LAM_MAX, 0.02 * ep)
               if cfg.get("antisym", True) else 0.0)
        for b in dl:
            y = b["y"].to(device)
            pf = run_model(model, b, device, mean, scale)
            pr = run_model(model, b, device, mean, scale, signs=signs, swap=True)
            loss = 0.5 * (mse(pf, y) + mse(pr, -y)) \
                + lam * ((pf + pr) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if status_path is not None:
            write_status(status_path, "REFITTING", model=args.model,
                         fold=args.fold, refit_epoch=ep,
                         refit_total=max(1, int(epochs)),
                         config_sha256=config_sha)
    save_ckpt({"model": model.state_dict(), "epoch": epochs,
               "config": {"model": args.model, **cfg, "refit": True,
                          "seed": args.seed}}, ckpt_dir / "refit.pt")
    model.eval()
    return model


def predict(model, pairs, table, scaler, cfg, device, args):
    mean = torch.tensor(scaler.mean, dtype=torch.float32, device=device)
    scale = torch.tensor(scaler.scale, dtype=torch.float32, device=device)
    signs = torch.tensor(cfg.get("prior_signs", []), dtype=torch.float32,
                         device=device) if cfg.get("use_prior") else None
    dl = make_loader(make_ds(pairs, table, scaler, args), args, False)
    rows, gates = [], []
    model.eval()
    with torch.inference_mode():
        for b in dl:
            pf = run_model(model, b, device, mean, scale)
            pr = run_model(model, b, device, mean, scale, signs=signs, swap=True)
            y = (b["y"] * SCALE).numpy()
            pf = (pf.cpu() * SCALE).numpy()
            pr = (pr.cpu() * SCALE).numpy()
            proj = 0.5 * (pf - pr)
            for i, pid in enumerate(b["pair_id"]):
                rows.append({"pair_id": pid, "y_true": y[i],
                             "y_pred": pf[i], "y_pred_rev": pr[i],
                             "y_projected": proj[i]})
            if model.use_gate:
                _, g = run_model(model, b, device, mean, scale,
                                 return_gate=True)
                _, g_rev = run_model(model, b, device, mean, scale,
                                     signs=signs, swap=True,
                                     return_gate=True)
                prior_z, mask = prep_prior(b["prior"].to(device),
                                           b["mask"].to(device), mean, scale)
                prior_z_rev, _ = prep_prior(b["prior"].to(device),
                                            b["mask"].to(device), mean, scale,
                                            signs)
                raw = b["prior"].to(device)
                raw_rev = raw * signs if signs is not None else raw
                g = g.cpu().numpy()
                g_rev = g_rev.cpu().numpy()
                pz = prior_z.cpu().numpy()
                pz_rev = prior_z_rev.cpu().numpy()
                msk = mask.cpu().numpy()
                praw = raw.cpu().numpy()
                praw_rev = raw_rev.cpu().numpy()
                for i, pid in enumerate(b["pair_id"]):
                    row = {"pair_id": pid}
                    row.update({f"gate_{j}": float(g[i, j])
                                for j in range(g.shape[1])})
                    row.update({f"gate_rev_{j}": float(g_rev[i, j])
                                for j in range(g_rev.shape[1])})
                    row.update({f"prior_{j}": float(pz[i, j])
                                for j in range(pz.shape[1])})
                    row.update({f"prior_reverse_{j}": float(pz_rev[i, j])
                                for j in range(pz_rev.shape[1])})
                    row.update({f"prior_raw_{j}": float(praw[i, j])
                                for j in range(praw.shape[1])})
                    row.update({f"prior_reverse_raw_{j}": float(praw_rev[i, j])
                                for j in range(praw_rev.shape[1])})
                    row.update({f"mask_{j}": float(msk[i, j])
                                for j in range(msk.shape[1])})
                    row.update({f"weighted_{j}": float(g[i, j] * pz[i, j]
                                                       * msk[i, j])
                                for j in range(g.shape[1])})
                    row.update({f"weighted_reverse_{j}":
                                float(g_rev[i, j] * pz_rev[i, j] * msk[i, j])
                                for j in range(g_rev.shape[1])})
                    gates.append(row)
    return pd.DataFrame(rows), pd.DataFrame(gates)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--smoke", type=int, default=0,
                    help="limit pairs for a functional run; 0 = formal")
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=DEV)
    ap.add_argument("--esm-root", default="",
                    help="override ESM tensor root (e.g. ext4 cache)")
    ap.add_argument("--cache-mb", type=float, default=0.0,
                    help="per-process LRU cache size in MiB; 0 = off")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--no-refit", action="store_true")
    args = ap.parse_args()
    device = args.device
    cfg = {k: v for k, v in MODELS[args.model].items()
           if k not in ("prior_cols", "mask_cols", "prior_signs", "head")}
    cfg["n_priors"] = len(MODELS[args.model]["prior_cols"]) or 8
    cfg["prior_signs"] = MODELS[args.model]["prior_signs"]
    cols = MODELS[args.model]["prior_cols"]
    masks = MODELS[args.model]["mask_cols"]

    pairs = pair_table(load_index())
    table = pd.read_csv(PROC / "s2450_structure_feature_index.tsv", sep="\t")
    table = table.drop_duplicates("pair_id").set_index("pair_id")
    assert set(pairs.pair_id) <= set(table.index), "feature table misses pairs"

    tr_pool, te = split_outer_fold(pairs, args.fold)
    itr, iva = inner_split(tr_pool, args.fold)
    assert set(itr.pair_id).isdisjoint(iva.pair_id)
    assert set(itr.homology_group_id).isdisjoint(iva.homology_group_id)
    assert set(tr_pool.homology_group_id).isdisjoint(te.homology_group_id)

    if args.smoke:
        itr = itr.head(args.smoke)
        iva = iva.head(max(4, args.smoke // 2))
        te = te.head(args.smoke)

    scaler_in = fit_prior_scaler(table, itr.pair_id, cols, masks)
    scaler_full = fit_prior_scaler(table, tr_pool.pair_id, cols, masks)
    for sc in (scaler_in, scaler_full):
        raw, mask = sc.raw(table, itr.pair_id if sc is scaler_in else tr_pool.pair_id)
        assert np.isfinite(raw).all() and np.isfinite(mask).all()

    tag = "smoke" if args.smoke else "formal"
    ckpt_dir = CKPT / args.model / "verified_p25" / f"seed{args.seed}" / tag \
        / f"fold{args.fold}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    status_path = ckpt_dir / "status.json"
    seed_suffix = "" if args.seed == 42 else f"_seed{args.seed}"
    stem = (f"stage5_{args.model}{seed_suffix}_fold{args.fold}"
            + ("_smoke" if args.smoke else ""))
    config_sha = config_sha256(cfg, args)
    feature_hashes = {
        "data/splits/outer_fold_assignments.tsv": sha(
            REPO / "data/splits/outer_fold_assignments.tsv"),
        "data/processed/s2450_structure_feature_index.tsv": sha(
            PROC / "s2450_structure_feature_index.tsv"),
        "data/processed/esm_feature_index.tsv": sha(
            PROC / "esm_feature_index.tsv"),
    }
    protocol_sha = hashlib.sha256(
        json.dumps(feature_hashes, sort_keys=True).encode()).hexdigest()
    t_start = time.time()
    started_utc = datetime.now(timezone.utc).isoformat()
    write_status(status_path, "STARTING", model=args.model, fold=args.fold,
                 smoke=bool(args.smoke), config_sha256=config_sha,
                 protocol_sha256=protocol_sha, started_utc=started_utc)
    write_status(status_path, "TRAINING", model=args.model, fold=args.fold,
                 epoch=0, max_epochs=args.max_epochs, best=1e9,
                 best_epoch=0, train_seconds=0.0,
                 config_sha256=config_sha)

    model, best_ep, best_mae, curve = train_inner(
        itr, iva, table, scaler_in, cfg, args, ckpt_dir, device,
        status_path=status_path, config_sha=config_sha)
    train_seconds = float(sum(r["seconds"] for r in curve))
    train_finished_utc = datetime.now(timezone.utc).isoformat()
    write_status(status_path, "REFITTING", model=args.model, fold=args.fold,
                 inner_epochs=len(curve), best_epoch=best_ep,
                 train_seconds=train_seconds, config_sha256=config_sha)
    refit_t0 = time.time()
    if args.no_refit:
        model_te = model
        scaler_te = scaler_in
        refit_ep = 0
        write_status(status_path, "EVALUATING", model=args.model,
                     fold=args.fold, inner_epochs=len(curve),
                     best_epoch=best_ep, train_seconds=train_seconds,
                     refit_seconds=0.0, config_sha256=config_sha)
    else:
        # smoke limits the refit pool too; formal uses the full outer-train pool
        refit_pairs = itr if args.smoke else tr_pool
        refit_scaler = scaler_in if args.smoke else scaler_full
        model_te = refit_full(refit_pairs, table, refit_scaler, cfg, best_ep,
                              args, ckpt_dir, device,
                              status_path=status_path, config_sha=config_sha)
        scaler_te = refit_scaler
        refit_ep = best_ep
        write_status(status_path, "EVALUATING", model=args.model,
                     fold=args.fold, inner_epochs=len(curve),
                     best_epoch=best_ep, train_seconds=train_seconds,
                     refit_seconds=time.time() - refit_t0,
                     config_sha256=config_sha)
    refit_seconds = time.time() - refit_t0
    eval_t0 = time.time()
    pred, gates = predict(model_te, te, table, scaler_te, cfg, device, args)
    eval_seconds = time.time() - eval_t0
    write_status(status_path, "VERIFYING", model=args.model, fold=args.fold,
                 inner_epochs=len(curve), best_epoch=best_ep,
                 train_seconds=train_seconds, refit_seconds=refit_seconds,
                 eval_seconds=eval_seconds, config_sha256=config_sha)
    assert np.isfinite(pred[["y_pred", "y_pred_rev", "y_projected"]].to_numpy()).all()
    assert len(pred) == len(te), (len(pred), len(te))
    assert set(pred.pair_id) == set(te.pair_id), "prediction pair identity changed"
    m = evaluate_predictions(pred.y_true, pred.y_pred)
    mr = evaluate_predictions(-pred.y_true, pred.y_pred_rev)
    mp = evaluate_predictions(pred.y_true, pred.y_projected)
    pred.insert(0, "model", args.model)
    pred.insert(1, "fold", args.fold)
    atomic_tsv(pred, RES / f"{stem}_predictions.tsv")
    atomic_tsv(pd.DataFrame(curve), RES / f"{stem}_curve.tsv")
    if gates is not None and len(gates):
        atomic_tsv(gates, RES / f"{stem}_gates.tsv")

    wall_seconds = time.time() - t_start
    summary = {
        "model": args.model,
        "fold": args.fold,
        "smoke": bool(args.smoke),
        "status": "DONE",
        "head_input_dim": model.head_input_dim,
        "n_parameters": int(sum(p.numel() for p in model_te.parameters())),
        "n_prior": len(cols),
        "inner_train_pairs": int(len(itr)),
        "inner_val_pairs": int(len(iva)),
        "outer_pool_pairs": int(len(tr_pool)),
        "outer_eval_pairs": int(len(te)),
        "inner_epochs": int(len(curve)),
        "best_epoch": int(best_ep),
        "best_inner_val_mae": float(best_mae),
        "refit_epochs": int(refit_ep),
        "train_seconds": train_seconds,
        "refit_seconds": refit_seconds,
        "eval_seconds": eval_seconds,
        "wall_clock_seconds": wall_seconds,
        "started_utc": started_utc,
        "train_finished_utc": train_finished_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": config_sha,
        "protocol_sha256": protocol_sha,
        "forward": m, "reverse": mr, "projected": mp,
        "config": {**cfg, "lr": args.lr, "weight_decay": args.weight_decay,
                   "batch_size": args.batch_size, "max_epochs": args.max_epochs,
                   "patience": args.patience, "seed": args.seed,
                   "prior_columns": cols, "mask_columns": masks},
        "scaler": {"inner": scaler_in.to_dict(), "full": scaler_full.to_dict()},
        "data_loading": {"esm_root": args.esm_root or "default",
                         "cache_mb": args.cache_mb,
                         "num_workers": args.num_workers,
                         "prefetch": args.prefetch},
        "hashes": feature_hashes,
    }
    summary_path = RES / f"{stem}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_status(status_path, "DONE", model=args.model, fold=args.fold,
                 summary=str(summary_path.relative_to(REPO)),
                 inner_epochs=len(curve), best_epoch=best_ep,
                 train_seconds=train_seconds, refit_seconds=refit_seconds,
                 eval_seconds=eval_seconds, wall_clock_seconds=wall_seconds,
                 config_sha256=config_sha, protocol_sha256=protocol_sha,
                 finished_utc=summary["finished_utc"])
    print(json.dumps({k: summary[k] for k in
                      ["model", "fold", "smoke", "head_input_dim",
                       "best_epoch", "best_inner_val_mae", "forward",
                       "train_seconds", "refit_seconds", "wall_clock_seconds"]},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
