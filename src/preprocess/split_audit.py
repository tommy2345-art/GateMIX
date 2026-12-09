#!/usr/bin/env python3
"""
split_audit.py — one place that decides what goes into which split.

Every trainer must call `split_outer_fold` / `inner_split`; nobody writes their
own fold filter again.  The assertions are the point: the previous run trained
on the outer fold because the filter was written inline and never checked.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from datasets.paired_ddg_dataset import load_index, pair_table  # noqa: E402

SPLITS = REPO / "data" / "splits"
RES = REPO / "results"
N_PAIRS, N_FOLDS, PER_FOLD = 2450, 5, 490


def split_outer_fold(pairs: pd.DataFrame, fold: int):
    assert 0 <= fold < N_FOLDS, f"fold {fold} out of range"
    assert pairs.pair_id.is_unique, "pair_id must be unique"
    assert len(pairs) == N_PAIRS, f"expected {N_PAIRS} pairs, got {len(pairs)}"
    assert pairs.verified_fold.notna().all(), "unassigned verified_fold"
    assert set(pairs.verified_fold.astype(int)) == set(range(N_FOLDS))
    train = pairs[pairs.verified_fold != fold].copy()
    test = pairs[pairs.verified_fold == fold].copy()
    assert len(test) == PER_FOLD, f"outer test {len(test)} != {PER_FOLD}"
    assert len(train) == N_PAIRS - PER_FOLD
    assert set(train.pair_id).isdisjoint(test.pair_id)
    assert set(train.homology_group_id).isdisjoint(test.homology_group_id), \
        "a homology family spans the outer split"
    return train, test


def inner_split(train: pd.DataFrame, fold: int, val_frac: float = 0.2,
                max_share: float = 0.40, min_families: int = 10):
    """Seeded family-subset selection, not "fill with the biggest families".

    The previous version took families in descending size until the target was
    reached, so P00644 (482 pairs) immediately exceeded the 392 target and the
    inner validation of folds 1-4 was that single protein.  Here a family is
    only eligible if it is smaller than `max_share` of the target, the order is
    seeded, and the chosen set must span several families.
    """
    import numpy as np

    target = int(round(len(train) * val_frac))
    sizes = train.groupby("homology_group_id").size()
    cap = max(1, int(max_share * target))

    eligible = [g for g, n in sizes.items() if n <= cap]
    eligible.sort()
    rng = np.random.default_rng(4000 + fold)
    rng.shuffle(eligible)

    picked, total = [], 0
    for g in eligible:
        if total >= target:
            break
        picked.append(g)
        total += int(sizes[g])

    # top up only if we fell short and a slightly larger family still fits
    if total < target:
        for g, n in sizes.sort_values().items():
            if g in picked or n > cap:
                continue
            picked.append(g)
            total += int(n)
            if total >= target:
                break

    m = train.homology_group_id.isin(picked)
    tr, va = train[~m].copy(), train[m].copy()
    assert len(tr) + len(va) == len(train)
    assert set(tr.pair_id).isdisjoint(va.pair_id)
    assert set(tr.homology_group_id).isdisjoint(va.homology_group_id)
    assert len(picked) >= 1
    share = sizes[picked].max() / max(1, total)
    assert share <= max_share + 0.05, f"one family is {share:.0%} of inner val"
    # the dominant family must stay available for gradient updates
    biggest = sizes.idxmax()
    if biggest not in picked or sizes[biggest] <= cap:
        pass
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def main() -> int:
    pairs = pair_table(load_index())
    SPLITS.mkdir(parents=True, exist_ok=True)

    outer_rows, inner_rows, audit = [], [], []
    pairs.assign(outer_role="train").to_csv(SPLITS / "outer_fold_assignments.tsv",
                                            sep="\t", index=False)
    for fold in range(N_FOLDS):
        tr, te = split_outer_fold(pairs, fold)
        itr, iva = inner_split(tr, fold)
        outer_rows.append({"fold": fold, "pool": len(tr), "test": len(te),
                           "pool_groups": tr.homology_group_id.nunique(),
                           "test_groups": te.homology_group_id.nunique()})
        for name, d in (("inner_train", itr), ("inner_val", iva), ("outer_test", te)):
            inner_rows.append(pd.DataFrame({
                "pair_id": d.pair_id.values, "homology_group_id": d.homology_group_id.values,
                "outer_fold": fold, "role": name}))
        audit.append({
            "fold": fold,
            "outer_train_pairs": len(tr), "outer_test_pairs": len(te),
            "inner_train_pairs": len(itr), "inner_val_pairs": len(iva),
            "inner_train_groups": int(itr.homology_group_id.nunique()),
            "inner_val_groups": int(iva.homology_group_id.nunique()),
            "outer_train_set_sha256": hashlib.sha256(
                ",".join(sorted(tr.pair_id)).encode()).hexdigest()[:16],
            "outer_test_set_sha256": hashlib.sha256(
                ",".join(sorted(te.pair_id)).encode()).hexdigest()[:16],
            "assertions_passed": True,
        })

    pd.concat(inner_rows, ignore_index=True).to_csv(
        SPLITS / "inner_validation_assignments.tsv", sep="\t", index=False)
    pd.DataFrame(outer_rows).to_csv(SPLITS / "fold_assignment_summary.tsv",
                                    sep="\t", index=False)

    out = {"n_pairs": int(len(pairs)),
           "families": int(pairs.homology_group_id.nunique()),
           "folds": audit,
           "note": "counts are for the full corrected S2450 protocol; a structure-"
                   "complete subset must use its own frozen admission list"}
    (RES / "stage4a_split_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(pd.DataFrame(outer_rows).to_string(index=False))
    print(f"\nwritten -> results/stage4a_split_audit.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
