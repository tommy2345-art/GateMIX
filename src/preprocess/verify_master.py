#!/usr/bin/env python3
"""
verify_master.py — independent re-verification of the files build_master wrote.

Re-reads everything from disk and re-derives every claim from the original
legacy tables.  Shares no in-memory state with the builder.

Float policy (per the stage-1 acceptance review):
  * file integrity      -> sha256, exact
  * identities, labels  -> exact equality
  * derived arithmetic  -> tolerance 1e-12, because a CSV round-trip is allowed
                           to move the last bit but must never flip a sign

    python src/preprocess/verify_master.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from preprocess.aa_constants import delta_hydropathy, delta_volume  # noqa: E402
from preprocess.io_legacy import TABLES, load  # noqa: E402
from preprocess import schema as S  # noqa: E402

PROC = REPO / "data" / "processed"
SPLITS = REPO / "data" / "splits"
RES = REPO / "results"
ATOL = 1e-12

results: dict[str, object] = {}


def chk(name: str, ok: bool, **detail) -> None:
    results[name] = {"pass": bool(ok), **detail}
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" +
          ("".join(f"  {k}={v}" for k, v in detail.items())))


DTYPES = {
    "canonical_protein_id": str,
    "legacy_fold": "Int64", "cvfold": "Int64", "verified_fold": "Int64",
    **{c: "boolean" for c in S.VALIDITY_COLUMNS},
}
HASH_COLS = ["source_hash_legacy", "target_hash_legacy",
             "source_hash_verified", "target_hash_verified"]


def read(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p, sep="\t", float_precision="round_trip", dtype=DTYPES)
    for c in HASH_COLS:
        if c in df.columns:
            df[c] = df[c].fillna("")
    return df


def main() -> int:
    print("=" * 70)
    print("STAGE 1 - verification from disk")
    print("=" * 70)

    m2450 = read(PROC / "s2450_master.tsv")
    m669 = read(PROC / "s669_master.tsv")
    pairs = pd.read_csv(PROC / "s2450_pairs.tsv", sep="\t", float_precision="round_trip")
    splits = pd.read_csv(SPLITS / "legacy_folds.tsv", sep="\t", float_precision="round_trip",
                         dtype={"legacy_fold": "Int64", "cvfold": "Int64"})

    print("\n--- schema ---")
    chk("schema.s2450_columns", list(m2450.columns) == S.MASTER_NAMES, n=len(m2450.columns))
    chk("schema.s669_columns", list(m669.columns) == S.MASTER_NAMES, n=len(m669.columns))
    chk("schema.pair_columns", list(pairs.columns) == S.PAIR_COLUMNS, n=len(pairs.columns))
    chk("schema.split_columns", list(splits.columns) == S.SPLIT_COLUMNS)
    chk("schema.legacy_verified_hashes_separate",
        all(c in m2450.columns for c in HASH_COLS), n=len(HASH_COLS))

    print("\n--- identity ---")
    chk("identity.sample_id_unique_globally",
        pd.concat([m2450.sample_id, m669.sample_id]).is_unique)
    chk("identity.s2450_source_row_unique", m2450.source_row.is_unique)
    chk("identity.s669_source_row_unique", m669.source_row.is_unique)

    print("\n--- S2450 vs source ---")
    strict = load("s2450_strict")
    chk("s2450.row_count_4900", len(m2450) == 4900, rows=len(m2450))
    chk("s2450.every_source_row_present", set(m2450.source_row) == set(range(len(strict))))
    chk("s2450.ddg_equals_source_exact",
        np.array_equal(m2450.sort_values("source_row").ddg.to_numpy(),
                       strict.DDG.to_numpy(float)))
    chk("s2450.direction_equals_source",
        (m2450.sort_values("source_row").direction.to_numpy() ==
         strict.Mutation_Type.to_numpy()).all())
    chk("s2450.fold_equals_source",
        np.array_equal(m2450.sort_values("source_row").legacy_fold.to_numpy(),
                       strict.Strict_Fold.to_numpy(int)))
    chk("s2450.cvfold_equals_source",
        np.array_equal(m2450.sort_values("source_row").cvfold.to_numpy(),
                       strict.CVFOLD.to_numpy(int)))

    print("\n--- S2450 pairing ---")
    chk("s2450.distinct_mutations", m2450.mutation_id.nunique() == 2450,
        n=int(m2450.mutation_id.nunique()))
    size = m2450.groupby("mutation_id").size()
    chk("s2450.two_records_per_mutation", bool((size == 2).all()),
        max=int(size.max()), min=int(size.min()))
    chk("s2450.one_forward_one_reverse", bool((m2450.groupby("mutation_id").direction.nunique() == 2).all()))

    f = m2450[m2450.direction == "Forward"].set_index("mutation_id")
    r = m2450[m2450.direction == "Reverse"].set_index("mutation_id")
    common = f.index.intersection(r.index)
    chk("s2450.pairs_2450", len(common) == 2450, n=len(common))
    chk("s2450.pairs_file_rows", len(pairs) == 2450, rows=len(pairs))

    s = (f.loc[common, "ddg"] + r.loc[common, "ddg"]).to_numpy()
    chk("s2450.ddg_exact_negation", bool((s == 0).all()), max_abs=float(np.abs(s).max()))

    dv = (f.loc[common, "delta_volume"] + r.loc[common, "delta_volume"]).to_numpy()
    dh = (f.loc[common, "delta_hydropathy"] + r.loc[common, "delta_hydropathy"]).to_numpy()
    chk("s2450.delta_volume_antisymmetric", bool(np.allclose(dv, 0.0, rtol=0, atol=ATOL)),
        max_abs=float(np.abs(dv).max()), atol=ATOL)
    chk("s2450.delta_hydropathy_antisymmetric", bool(np.allclose(dh, 0.0, rtol=0, atol=ATOL)),
        max_abs=float(np.abs(dh).max()), atol=ATOL)

    hf = (f.loc[common, "source_hash_legacy"] != "")
    swap = ((f.loc[common][hf].source_hash_legacy.to_numpy() ==
             r.loc[common][hf].target_hash_legacy.to_numpy()).all()
            and (f.loc[common][hf].target_hash_legacy.to_numpy() ==
                 r.loc[common][hf].source_hash_legacy.to_numpy()).all())
    chk("s2450.legacy_hashes_swap_in_pair", bool(swap), pairs_with_hash=int(hf.sum()),
        pairs_without=int((~hf).sum()))
    chk("s2450.verified_hashes_empty_for_now",
        bool((m2450.source_hash_verified == "").all() and (m2450.target_hash_verified == "").all()))

    print("\n--- S669 vs source ---")
    raw = load("s669_raw")
    chk("s669.row_count_669", len(m669) == 669, rows=len(m669))
    chk("s669.every_source_row_present", set(m669.source_row) == set(range(len(raw))))
    chk("s669.ddg_equals_source_exact",
        np.array_equal(m669.sort_values("source_row").ddg.to_numpy(), raw.DDG.to_numpy(float)))
    chk("s669.distinct_mutations_652", m669.mutation_id.nunique() == 652,
        n=int(m669.mutation_id.nunique()))
    kc = m669.mutation_id.value_counts()
    chk("s669.duplicate_keys_17", int((kc > 1).sum()) == 17, n=int((kc > 1).sum()))
    chk("s669.no_expansion", len(m669) == len(raw), master=len(m669), source=len(raw))

    print("\n--- features ---")
    n_hash = int((m2450.source_hash_legacy != "").sum())
    chk("features.s2450_with_legacy_hash", n_hash == 4820, n=n_hash)
    chk("features.s2450_without_legacy_hash_80", (4900 - n_hash) == 80, n=4900 - n_hash)
    chk("features.s669_all_have_legacy_hash", bool((m669.source_hash_legacy != "").all()))

    dv_re = np.array([delta_volume(a, b) for a, b in zip(m2450.wt_aa, m2450.mut_aa)])
    dh_re = np.array([delta_hydropathy(a, b) for a, b in zip(m2450.wt_aa, m2450.mut_aa)])
    dv_st = m2450.delta_volume.to_numpy()
    dh_st = m2450.delta_hydropathy.to_numpy()
    chk("features.s2450_delta_volume_recomputes",
        bool(np.allclose(dv_re, dv_st, rtol=0, atol=ATOL)),
        max_abs_diff=float(np.max(np.abs(dv_re - dv_st))))
    chk("features.s2450_delta_hydropathy_recomputes",
        bool(np.allclose(dh_re, dh_st, rtol=0, atol=ATOL)),
        max_abs_diff=float(np.max(np.abs(dh_re - dh_st))))
    dv669 = np.array([delta_volume(a, b) for a, b in zip(m669.wt_aa, m669.mut_aa)])
    chk("features.s669_delta_volume_recomputes",
        bool(np.allclose(dv669, m669.delta_volume.to_numpy(), rtol=0, atol=ATOL)),
        max_abs_diff=float(np.max(np.abs(dv669 - m669.delta_volume.to_numpy()))))

    print("\n--- validity fields ---")
    chk("validity.columns_present", all(c in m2450.columns for c in S.VALIDITY_COLUMNS),
        n=len(S.VALIDITY_COLUMNS))
    chk("validity.label_all_true",
        bool(m2450.label_valid.fillna(False).all() and m669.label_valid.fillna(False).all()))
    chk("validity.sequence_pending_stage2",
        bool(m2450.sequence_valid.isna().all() and m669.sequence_valid.isna().all()))
    chk("validity.structure_pending_stage3",
        bool(m2450.structure_valid.isna().all() and m669.structure_valid.isna().all()))
    chk("validity.llr_true_count_s2450", int(m2450.llr_valid.fillna(False).sum()) == 4562,
        n=int(m2450.llr_valid.fillna(False).sum()))
    chk("validity.rsa_filled_marked_false", int((~m2450.rsa_valid.fillna(True)).sum()) == 522,
        n=int((~m2450.rsa_valid.fillna(True)).sum()))

    adm = {fam: int(S.admissible(m2450, fam).sum()) for fam in S.ADMISSION}
    chk("validity.admission_counts_reported", True, **adm)

    print("\n--- splits ---")
    chk("splits.covers_every_record", len(splits) == len(m2450) + len(m669), rows=len(splits))
    chk("splits.sample_id_unique", splits.sample_id.is_unique)
    chk("splits.folds_unchanged_s2450",
        np.array_equal(
            splits[splits.dataset == "S2450"].sort_values("sample_id").legacy_fold.to_numpy(),
            m2450.sort_values("sample_id").legacy_fold.to_numpy()))
    print("     fold sizes (S2450):",
          splits[splits.dataset == "S2450"].legacy_fold.value_counts().sort_index().to_dict())

    n_fail = sum(1 for v in results.values() if isinstance(v, dict) and v.get("pass") is False)
    results["_meta"] = {
        "n_checks": sum(1 for v in results.values() if isinstance(v, dict) and "pass" in v),
        "n_failed": n_fail,
        "float_atol": ATOL,
    }
    (RES / "stage1_verify.json").write_text(json.dumps(results, indent=2, default=str),
                                            encoding="utf-8")
    print("\n" + "=" * 70)
    print(f"verification checks failed: {n_fail}")
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
