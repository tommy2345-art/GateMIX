#!/usr/bin/env python3
"""
verify_stage2.py — independent check of the new split, from disk.

The important one: do not only check that each homology group sits in one fold
(that only tests the bookkeeping).  Re-read the RAW hit table and verify that
every edge passing P25 has both endpoints in the same verified fold.

    python src/preprocess/verify_stage2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from preprocess.io_legacy import read_processed  # noqa: E402

RES = REPO / "results"
SPLITS = REPO / "data" / "splits"
PROC = REPO / "data" / "processed"

rows: list[tuple[str, bool, str]] = []


def chk(name: str, ok: bool, detail: str = "") -> None:
    rows.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))


def main() -> int:
    print("=" * 70)
    print("STAGE 2 - verification from disk")
    print("=" * 70)

    vf = pd.read_csv(SPLITS / "verified_folds.tsv", sep="\t", float_precision="round_trip")
    hg = pd.read_csv(SPLITS / "homology_groups.tsv", sep="\t", float_precision="round_trip")
    hits = pd.read_csv(RES / "stage2_homology_hits.tsv", sep="\t", float_precision="round_trip")
    ext = pd.read_csv(SPLITS / "external_eligibility.tsv", sep="\t", float_precision="round_trip")

    train = vf[vf.dataset == "S2450"]
    test = vf[vf.dataset == "S669"]
    # pair_id is not part of the split schema; take it from the verified master
    pm = read_processed(PROC / "s2450_sequence_verified.tsv")[["sample_id", "pair_id"]]
    train = train.merge(pm, on="sample_id", how="left")

    print("\n--- shape / identity ---")
    chk("rows.train_4900", len(train) == 4900, f"{len(train)}")
    chk("rows.test_669", len(test) == 669, f"{len(test)}")
    chk("ids.sample_unique", vf.sample_id.is_unique)
    chk("train.every_record_has_fold", bool(train.verified_fold.notna().all()),
        f"missing={int(train.verified_fold.isna().sum())}")
    chk("test.no_fold_assigned", bool(test.verified_fold.isna().all()))

    print("\n--- group / pair integrity ---")
    g = train.groupby("homology_group_id").verified_fold.nunique()
    chk("train.group_in_one_fold", bool((g == 1).all()),
        f"max_folds_per_group={int(g.max())}")
    p = train.groupby("pair_id").verified_fold.nunique()
    chk("train.pair_never_split", bool((p == 1).all()),
        f"max_folds_per_pair={int(p.max())}")

    # reverse records must follow their forward partner
    fwd = train[train.direction.astype(str).str.lower().str.startswith("for")]
    rev = train[train.direction.astype(str).str.lower().str.startswith("rev")]
    fm = fwd.set_index("pair_id").verified_fold
    rm = rev.set_index("pair_id").verified_fold
    common = fm.index.intersection(rm.index)
    chk("train.forward_reverse_same_fold", bool((fm[common] == rm[common]).all()),
        f"pairs={len(common)}")

    print("\n--- edge-level re-derivation (the real test) ---")
    # rebuild protein -> fold map from the split file, then re-check raw edges
    prot_fold = (train.groupby("reference_sequence_id").verified_fold
                 .agg(lambda s: int(s.iloc[0])).to_dict())
    tr_edges = hits[(hits.kind == "within_S2450") & (hits.pass_p25)]
    bad = []
    for _, r in tr_edges.iterrows():
        a, b = r["query"], r["target"]
        fa, fb = prot_fold.get(a), prot_fold.get(b)
        if fa is None or fb is None or fa != fb:
            bad.append((a, b, fa, fb))
    chk("edges.p25_never_cross_fold_in_new_split", len(bad) == 0,
        f"edges={len(tr_edges)} violations={len(bad)}")
    if bad:
        for b in bad[:5]:
            print(f"    {b}")

    # and the historical split: how many of those edges were cross-fold?
    legacy = (train.groupby("reference_sequence_id").legacy_fold
              .agg(lambda s: int(s.iloc[0])).to_dict())
    cross_legacy = sum(1 for _, r in tr_edges.iterrows()
                       if legacy.get(r["query"]) != legacy.get(r["target"]))
    chk("edges.report_legacy_crossfold", True,
        f"legacy_crossfold_edges={cross_legacy} of {len(tr_edges)}")

    print("\n--- external eligibility ---")
    n_inel = int((~ext.external_eligible.astype(bool)).sum())
    chk("external.eligibility_consistent",
        bool((ext.conflicts_with_test == ~ext.external_eligible).all()),
        f"ineligible_proteins={n_inel}")
    chk("external.reason_populated",
        bool((ext.loc[~ext.external_eligible.astype(bool), "exclusion_reason"] != "").all()))

    print("\n--- fold balance ---")
    sizes = train.verified_fold.value_counts().sort_index()
    chk("folds.five_present", len(sizes) == 5, f"{dict(sizes.astype(int))}")
    chk("folds.no_empty", bool((sizes > 0).all()))
    print(f"     fold sizes (records): {dict(sizes.astype(int))}")

    print("\n--- products exist and are non-trivial ---")
    for p_ in ("homology_groups.tsv", "verified_folds.tsv", "external_eligibility.tsv",
               "fold_summary.tsv", "split_manifest.json"):
        f = SPLITS / p_
        chk(f"products.{p_}", f.exists() and f.stat().st_size > 0,
            f"{f.stat().st_size if f.exists() else 0} B")

    n_fail = sum(1 for _, ok, _ in rows if not ok)
    print("\n" + "=" * 70)
    print(f"{len(rows)} checks, {n_fail} failed")
    print("=" * 70)
    (RES / "stage2_verify.json").write_text(
        json.dumps([{"check": n, "pass": o, "detail": d} for n, o, d in rows], indent=2),
        encoding="utf-8")
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
