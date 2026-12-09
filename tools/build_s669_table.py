#!/usr/bin/env python3
"""Build the per-sample S669 table used by the figures.

Usage:
    python tools/build_s669_table.py --predictions /path/to/s669_predictions_v2.tsv

The predictions file is written by src/train_stage5.py + tools/s669_evaluate_v2.py
and is not shipped (it needs the 16 GB ESM-2 cache to regenerate).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
LABELS = REPO / "data" / "tables" / "S669.tsv"
OUT = REPO / "results" / "s669_predictions_m4.tsv"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--model", default="M4")
    args = ap.parse_args()

    pred = pd.read_csv(args.predictions, sep="\t")
    pred = pred[pred["model"] == args.model].reset_index(drop=True)
    labels = pd.read_csv(LABELS, sep="\t")

    assert len(pred) == len(labels) == 669, (len(pred), len(labels))
    assert abs(pred["y_true"].iloc[0] - labels["DDG"].iloc[0]) < 1e-6

    out = pd.DataFrame({
        "sample_id": pred["sample_id"],
        "protein": labels["PDB"],
        "wt": labels["WT"],
        "pos": labels["POS"],
        "mt": labels["MT"],
        "y_true": pred["y_true"].round(6),
        "y_pred": pred["y_pred"].round(6),
        "y_rev": pred["y_pred_rev"].round(6),
    })
    out.to_csv(OUT, sep="\t", index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"wrote {OUT} ({len(out)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
