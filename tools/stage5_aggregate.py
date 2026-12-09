#!/usr/bin/env python3
"""Aggregate five Stage-5 folds into OOF metrics and compare with M1-Global."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))
from metrics import evaluate_predictions  # noqa: E402
from stage4b_gr_rerun import boot  # noqa: E402

RES = REPO / "results"
SPLITS = REPO / "data" / "splits"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--baseline", default="M1-Global")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    seed_suffix = "" if args.seed == 42 else f"_seed{args.seed}"
    prefix = f"stage5_{args.model}{seed_suffix}"
    base_prefix = f"stage5_{args.baseline}{seed_suffix}"
    pairs = pd.read_csv(SPLITS / "outer_fold_assignments.tsv", sep="\t")
    pairs = pairs.drop_duplicates("pair_id").set_index("pair_id")
    frames, per_fold = [], []
    for k in range(5):
        p = RES / f"{prefix}_fold{k}_predictions.tsv"
        if not p.exists():
            raise SystemExit(f"missing {p}")
        d = pd.read_csv(p, sep="\t")
        if len(d) != 490 or not d.pair_id.is_unique:
            raise SystemExit(f"fold {k}: expected 490 unique, got {len(d)}")
        if not np.allclose(d.y_true.to_numpy(float),
                           pairs.loc[d.pair_id, "ddg"].to_numpy(float),
                           atol=1e-5, rtol=0):
            raise SystemExit(f"fold {k}: y_true mismatch")
        frames.append(d)
        per_fold.append({"fold": k,
                         "forward": evaluate_predictions(d.y_true, d.y_pred),
                         "projected": evaluate_predictions(d.y_true,
                                                           d.y_projected)})
    oof = pd.concat(frames, ignore_index=True)
    if len(oof) != 2450 or not oof.pair_id.is_unique:
        raise SystemExit(f"OOF identity: n={len(oof)} unique={oof.pair_id.nunique()}")
    oof.to_csv(RES / f"{prefix}_oof_predictions.tsv", sep="\t",
               index=False)
    out = {
        "model": args.model,
        "n_pairs": int(len(oof)),
        "n_folds": 5,
        "per_fold": per_fold,
        "pooled_forward": evaluate_predictions(oof.y_true, oof.y_pred),
        "pooled_projected": evaluate_predictions(oof.y_true, oof.y_projected),
        "mean_fold_forward_mae": float(np.mean(
            [f["forward"]["mae"] for f in per_fold])),
        "mean_fold_projected_mae": float(np.mean(
            [f["projected"]["mae"] for f in per_fold])),
    }
    base_path = RES / f"{base_prefix}_oof_predictions.tsv"
    if base_path.exists():
        b = pd.read_csv(base_path, sep="\t")
        fmap = pairs.homology_group_id
        for tag, bcol, mcol in (("forward", "y_pred", "y_pred"),
                                ("projected", "y_projected", "y_projected")):
            bd = b[["pair_id", "y_true", bcol]].rename(
                columns={bcol: "y_pred"}).set_index("pair_id")
            md = oof[["pair_id", "y_true", mcol]].rename(
                columns={mcol: "y_pred"}).set_index("pair_id")
            out[f"bootstrap_{tag}_vs_{args.baseline}"] = boot(
                bd, md, fmap, f"{args.model}_vs_{args.baseline}_{tag}")
    (RES / f"{prefix}_oof_summary.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({
        "model": out["model"],
        "forward_mae": out["pooled_forward"]["mae"],
        "forward_pcc": out["pooled_forward"]["pcc"],
        "projected_mae": out["pooled_projected"]["mae"],
        "projected_pcc": out["pooled_projected"]["pcc"],
        "bootstrap_forward": out.get(f"bootstrap_forward_vs_{args.baseline}"),
        "bootstrap_projected": out.get(f"bootstrap_projected_vs_{args.baseline}"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
