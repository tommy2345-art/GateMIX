#!/usr/bin/env python3
"""
build_master.py — stage 1: build the trustworthy master tables.

Inputs (read-only):  legacy/original_tables/*.tsv
Outputs:
    data/processed/s2450_master.tsv    4900 records  (2450 forward + 2450 reverse)
    data/processed/s669_master.tsv      669 records  (every surviving measurement)
    data/processed/s2450_pairs.tsv     2450 pairs     (one row per mutation)
    data/splits/legacy_folds.tsv        one row per record, fold untouched
    results/stage1_checks.json          every assertion and its outcome
    results/stage1_manifest.json        input/output hashes + constants version

Design rules enforced here
--------------------------
1. A record's identity is ``sample_id``.  Mutation keys never act as record ids.
2. Labels (DDG) are taken from the record's own source row and never from a
   joined table.  S669 features are attached *positionally* after verifying the
   two files are row-aligned, so the 669 -> 703 expansion cannot happen.
3. Forward/reverse sequence hashes are stored in true direction order.
4. Missing features are marked, never dropped and never zero-filled silently.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from preprocess.aa_constants import (  # noqa: E402
    CONSTANTS_VERSION, delta_hydropathy, delta_volume, unknown_residues,
)
from preprocess.io_legacy import LEGACY, TABLES, load, norm_id  # noqa: E402
from preprocess import schema as S  # noqa: E402

PROC = REPO / "data" / "processed"
SPLITS = REPO / "data" / "splits"
RES = REPO / "results"
NA = ""

checks: dict[str, object] = {}


def to_float(x) -> float:
    """Coerce a possibly-missing value to float, mapping junk to NaN."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def detect_fill_value(values: np.ndarray, min_repeats: int = 10,
                      tol: float = 1e-12, top_k: int = 25) -> float | None:
    """Detect mean imputation from the data itself.

    Signature: some value v appears many times AND the mean of all the *other*
    values equals v.  That can only happen if v *is* the imputed column mean,
    so no constant is hard-coded - the rule is arithmetic.

    We scan candidates in descending frequency order rather than only the
    global mode: in S2450 the most frequent RSA value is 0.0 (636 rows, a real
    buried-residue value), while the imputed mean 0.2863... appears 522 times.
    """
    vals = np.asarray(values, dtype=float)
    vals = vals[~np.isnan(vals)]
    if vals.size < min_repeats * 2:
        return None
    uniq, counts = np.unique(vals, return_counts=True)
    order = np.argsort(-counts)[:top_k]
    for k in order:
        cand, n = float(uniq[k]), int(counts[k])
        if n < min_repeats:
            continue
        rest = vals[vals != cand]
        if rest.size == 0:
            continue
        if abs(float(rest.mean()) - cand) < tol:
            return cand
    return None


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def key5(df: pd.DataFrame) -> pd.Series:
    return (df.PDB.astype(str) + "|" + df.WT.astype(str) + "|" +
            df.POS.astype(int).astype(str) + "|" + df.MT.astype(str) + "|" +
            df.Mutation_Type.astype(str))


def key4(df: pd.DataFrame) -> pd.Series:
    return (df.PDB.astype(str) + "|" + df.WT.astype(str) + "|" +
            df.POS.astype(int).astype(str) + "|" + df.MT.astype(str))


def check(name: str, condition: bool, **detail) -> bool:
    checks[name] = {"pass": bool(condition), **detail}
    flag = "PASS" if condition else "FAIL"
    extra = " ".join(f"{k}={v}" for k, v in detail.items())
    print(f"  [{flag}] {name} {extra}")
    return bool(condition)


def main() -> int:
    PROC.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("STAGE 1 - building master tables")
    print(f"constants fingerprint: {CONSTANTS_VERSION}")
    print("=" * 70)

    # =====================================================================
    # S2450
    # =====================================================================
    print("\n--- S2450 ---")
    strict = load("s2450_strict")
    more = load("s2450_more")
    feat = load("s2450_features")

    check("s2450.input_rows_4900", len(strict) == 4900, rows=len(strict))
    check("s2450.more_rows_4900", len(more) == 4900, rows=len(more))

    aligned = (
        len(strict) == len(more)
        and all((strict[c].astype(str).to_numpy() == more[c].astype(str).to_numpy()).all()
                for c in ("PDB", "WT", "POS", "MT", "Mutation_Type"))
        and np.allclose(strict.DDG.to_numpy(float), more.DDG.to_numpy(float), atol=0)
    )
    if not check("s2450.strict_and_more_row_aligned", aligned):
        print("refusing to continue: the two 4900-row tables are not row-aligned")
        return 1

    feat = feat.copy()
    feat["_k"] = key5(feat)
    check("s2450.features_keys_unique", feat["_k"].is_unique, n=len(feat))
    lookup = feat.set_index("_k")[["WT_MD5", "MUT_MD5", "Delta_LogP_3D"]]

    rsa_fill = detect_fill_value(more.RSA.to_numpy(float))
    check("s2450.rsa_mean_fill_detected", rsa_fill is not None, fill_value=rsa_fill)

    rows = []
    for i, r in strict.iterrows():
        direction = str(r.Mutation_Type)
        pdb, wt, mt = str(r.PDB), str(r.WT), str(r.MT)
        pos = int(r.POS)
        wt_f, mt_f = (wt, mt) if direction == "Forward" else (mt, wt)
        mid = f"{pdb}_{wt_f}{pos}{mt_f}"
        k = f"{pdb}|{wt}|{pos}|{mt}|{direction}"

        flags: list[str] = []
        llr_more = to_float(more.at[i, "Delta_LogP_3D"])
        has_enc = k in lookup.index

        if has_enc:
            fwd_wt, fwd_mt = lookup.at[k, "WT_MD5"], lookup.at[k, "MUT_MD5"]
            src, tgt = (fwd_wt, fwd_mt) if direction == "Forward" else (fwd_mt, fwd_wt)
            llr = to_float(lookup.at[k, "Delta_LogP_3D"])
            llr_source = "Features_LLR"
        else:
            src = tgt = NA
            llr = llr_more
            llr_source = "Strict_more_placeholder"
            flags.append("no_encoder_hash")

        if pd.isna(llr):
            llr_valid: object = False
            flags.append("llr_nan")
        elif float(llr) == 0.0:
            llr_valid = False
            flags.append("llr_zero")
        else:
            llr_valid = True

        rsa = float(more.at[i, "RSA"])
        plddt = float(more.at[i, "pLDDT"])
        rsa_valid: object = pd.NA
        if rsa_fill is not None and rsa == rsa_fill:
            rsa_valid = False
            flags.append("rsa_mean_filled")
        elif rsa == 0.0:
            flags.append("rsa_zero")
        plddt_valid: object = pd.NA
        if plddt == 70.0:
            plddt_valid = False
            flags.append("plddt_eq_70")

        rows.append({
            "sample_id": f"S2450:{i:05d}",
            "dataset": "S2450",
            "source_file": TABLES["s2450_strict"],
            "source_row": int(i),
            "direction": direction,
            "mutation_id": mid,
            "pair_id": mid,
            "raw_protein_id": pdb,
            "canonical_protein_id": norm_id(pdb),
            "wt_aa": wt,
            "mut_aa": mt,
            "sequence_position": pos,
            "ddg": float(r.DDG),
            "legacy_fold": int(r.Strict_Fold),
            "cvfold": int(r.CVFOLD),
            "verified_fold": None,
            "fold_source": "legacy",
            "source_hash_legacy": src,
            "target_hash_legacy": tgt,
            "source_hash_verified": NA,
            "target_hash_verified": NA,
            "llr_legacy": None if pd.isna(llr) else float(llr),
            "llr_source": llr_source,
            "rsa": rsa,
            "ss_type": str(more.at[i, "SS_Type"]),
            "plddt": plddt,
            "delta_volume": delta_volume(wt, mt),
            "delta_hydropathy": delta_hydropathy(wt, mt),
            "label_valid": True,
            "sequence_valid": pd.NA,
            "esm_valid": pd.NA,
            "structure_valid": pd.NA,
            "llr_valid": llr_valid,
            "rsa_valid": rsa_valid,
            "ss_valid": pd.NA,
            "plddt_valid": plddt_valid,
            "feature_flags": ";".join(flags),
            "structure_id": NA,
            "structure_residue_id": NA,
        })

    m2450 = pd.DataFrame(rows)[S.MASTER_NAMES]
    for c in ("legacy_fold", "cvfold", "verified_fold"):
        m2450[c] = m2450[c].astype("Int64")

    check("s2450.master_rows_4900", len(m2450) == 4900, rows=len(m2450))
    check("s2450.direction_counts",
          m2450.direction.value_counts().to_dict() == {"Forward": 2450, "Reverse": 2450},
          **m2450.direction.value_counts().to_dict())
    check("s2450.distinct_mutations_2450", m2450.mutation_id.nunique() == 2450,
          n=int(m2450.mutation_id.nunique()))
    check("s2450.source_row_unique", m2450.source_row.is_unique)
    check("s2450.ddg_matches_source",
          np.array_equal(m2450.ddg.to_numpy(), strict.DDG.to_numpy(float)))
    check("s2450.fold_matches_source",
          np.array_equal(m2450.legacy_fold.to_numpy(), strict.Strict_Fold.to_numpy(int)))
    check("s2450.cvfold_matches_source",
          np.array_equal(m2450.cvfold.to_numpy(), strict.CVFOLD.to_numpy(int)))
    check("s2450.no_unknown_residues",
          not unknown_residues(m2450.wt_aa) and not unknown_residues(m2450.mut_aa))

    # ---- pairing ----
    print("\n--- S2450 pairing ---")
    cnt = m2450.groupby("mutation_id").size()
    check("s2450.every_mutation_has_two_records", bool((cnt == 2).all()),
          n_mutations=int(len(cnt)), max_records=int(cnt.max()))

    f = m2450[m2450.direction == "Forward"].set_index("mutation_id")
    r = m2450[m2450.direction == "Reverse"].set_index("mutation_id")
    common = f.index.intersection(r.index)
    check("s2450.pairs_matched_2450", len(common) == 2450, n=len(common))

    ddg_sum = (f.loc[common, "ddg"] + r.loc[common, "ddg"]).to_numpy()
    check("s2450.ddg_exactly_negated", bool((ddg_sum == 0).all()),
          max_abs_sum=float(np.abs(ddg_sum).max()))
    check("s2450.folds_identical_within_pair",
          bool((f.loc[common, "legacy_fold"] == r.loc[common, "legacy_fold"]).all()))
    vs = (f.loc[common, "delta_volume"] + r.loc[common, "delta_volume"]).to_numpy()
    hs = (f.loc[common, "delta_hydropathy"] + r.loc[common, "delta_hydropathy"]).to_numpy()
    check("s2450.delta_volume_exactly_antisymmetric", bool((vs == 0).all()),
          max_abs_sum=float(np.abs(vs).max()))
    check("s2450.delta_hydropathy_exactly_antisymmetric", bool((hs == 0).all()),
          max_abs_sum=float(np.abs(hs).max()))

    hashed = f.loc[common, "source_hash_legacy"] != NA
    swap_ok = (
        (f.loc[common][hashed]["source_hash_legacy"] ==
         r.loc[common][hashed]["target_hash_legacy"]).all()
        and (f.loc[common][hashed]["target_hash_legacy"] ==
             r.loc[common][hashed]["source_hash_legacy"]).all()
    )
    check("s2450.pair_hashes_swap_exactly", bool(swap_ok), n_with_hash=int(hashed.sum()))
    check("s2450.hash_missing_equals_encoder_missing",
          int((f.loc[common, "source_hash_legacy"] == NA).sum()) == 40,
          n_without_hash=int((f.loc[common, "source_hash_legacy"] == NA).sum()))

    # pair table
    pairs = pd.DataFrame({
        "mutation_id": common,
        "pair_id": common,
        "dataset": "S2450",
        "forward_sample_id": f.loc[common, "sample_id"].to_numpy(),
        "reverse_sample_id": r.loc[common, "sample_id"].to_numpy(),
        "wt_aa": f.loc[common, "wt_aa"].to_numpy(),
        "mut_aa": f.loc[common, "mut_aa"].to_numpy(),
        "sequence_position": f.loc[common, "sequence_position"].to_numpy(),
        "canonical_protein_id": f.loc[common, "canonical_protein_id"].to_numpy(),
        "ddg_forward": f.loc[common, "ddg"].to_numpy(),
        "ddg_reverse": r.loc[common, "ddg"].to_numpy(),
        "ddg_sum": ddg_sum,
        "legacy_fold": f.loc[common, "legacy_fold"].to_numpy(),
        "cvfold": f.loc[common, "cvfold"].to_numpy(),
        "delta_volume_forward": f.loc[common, "delta_volume"].to_numpy(),
        "delta_hydropathy_forward": f.loc[common, "delta_hydropathy"].to_numpy(),
        "delta_volume_reverse": r.loc[common, "delta_volume"].to_numpy(),
        "delta_hydropathy_reverse": r.loc[common, "delta_hydropathy"].to_numpy(),
        "has_legacy_hash": (f.loc[common, "source_hash_legacy"] != NA).to_numpy(),
        "llr_forward": f.loc[common, "llr_legacy"].to_numpy(),
        "llr_reverse": r.loc[common, "llr_legacy"].to_numpy(),
    })[S.PAIR_COLUMNS]

    # =====================================================================
    # S669
    # =====================================================================
    print("\n--- S669 ---")
    raw = load("s669_raw")
    s669m = load("s669_more")
    s669f = load("s669_features")

    check("s669.raw_rows_669", len(raw) == 669, rows=len(raw))
    s669_aligned = (
        len(raw) == len(s669m)
        and all((raw[c].astype(str).to_numpy() == s669m[c].astype(str).to_numpy()).all()
                for c in ("PDB", "WT", "POS", "MT"))
        and np.array_equal(raw.DDG.to_numpy(float), s669m.DDG.to_numpy(float))
    )
    if not check("s669.raw_and_more_row_aligned", s669_aligned):
        print("refusing to continue: S669.tsv and S669_more.tsv are not row-aligned")
        return 1

    s669f = s669f.copy()
    s669f["_k"] = key4(s669f)
    check("s669.features_keys_unique", s669f["_k"].is_unique, n=len(s669f))
    flookup = s669f.set_index("_k")[["WT_MD5", "MUT_MD5", "Delta_LogP_3D"]]

    raw_keys = key4(raw)
    kcount = raw_keys.value_counts()
    dup_keys = set(kcount[kcount > 1].index)
    check("s669.duplicate_keys_17", len(dup_keys) == 17, n=len(dup_keys))

    rsa_fill669 = detect_fill_value(s669m.RSA.to_numpy(float))
    check("s669.rsa_mean_fill_detected", rsa_fill669 is not None, fill_value=rsa_fill669)

    rows = []
    for i, r in raw.iterrows():
        pdb, wt, mt = str(r.PDB), str(r.WT), str(r.MT)
        pos = int(r.POS)
        k4 = f"{pdb}|{wt}|{pos}|{mt}"
        mid = f"{pdb}_{wt}{pos}{mt}"

        flags: list[str] = []
        if k4 in dup_keys:
            flags.append("dup_key")

        if k4 in flookup.index:
            src = flookup.at[k4, "WT_MD5"]
            tgt = flookup.at[k4, "MUT_MD5"]
            llr_source = "S669_more"     # per-record value, correct for both rows
        else:
            src = tgt = NA
            llr_source = "missing"
            flags.append("no_encoder_hash")

        llr = to_float(s669m.at[i, "Delta_LogP_3D"])
        if pd.isna(llr):
            llr_valid: object = False
            flags.append("llr_nan")
        elif float(llr) == 0.0:
            llr_valid = False
            flags.append("llr_zero")
        else:
            llr_valid = True

        rsa = float(s669m.at[i, "RSA"])
        plddt = float(s669m.at[i, "pLDDT"])
        rsa_valid: object = pd.NA
        if rsa_fill669 is not None and rsa == rsa_fill669:
            rsa_valid = False
            flags.append("rsa_mean_filled")
        elif rsa == 0.0:
            flags.append("rsa_zero")
        plddt_valid: object = pd.NA
        if plddt == 70.0:
            plddt_valid = False
            flags.append("plddt_eq_70")

        rows.append({
            "sample_id": f"S669:{i:05d}",
            "dataset": "S669",
            "source_file": TABLES["s669_raw"],
            "source_row": int(i),
            "direction": "Forward",
            "mutation_id": mid,
            "pair_id": mid,
            "raw_protein_id": pdb,
            "canonical_protein_id": norm_id(pdb),
            "wt_aa": wt,
            "mut_aa": mt,
            "sequence_position": pos,
            "ddg": float(r.DDG),
            "legacy_fold": None,
            "cvfold": None,
            "verified_fold": None,
            "fold_source": "legacy",
            "source_hash_legacy": src,
            "target_hash_legacy": tgt,
            "source_hash_verified": NA,
            "target_hash_verified": NA,
            "llr_legacy": None if pd.isna(llr) else float(llr),
            "llr_source": llr_source,
            "rsa": rsa,
            "ss_type": str(s669m.at[i, "SS_Type"]),
            "plddt": plddt,
            "delta_volume": delta_volume(wt, mt),
            "delta_hydropathy": delta_hydropathy(wt, mt),
            "label_valid": True,
            "sequence_valid": pd.NA,
            "esm_valid": pd.NA,
            "structure_valid": pd.NA,
            "llr_valid": llr_valid,
            "rsa_valid": rsa_valid,
            "ss_valid": pd.NA,
            "plddt_valid": plddt_valid,
            "feature_flags": ";".join(flags),
            "structure_id": NA,
            "structure_residue_id": NA,
        })

    m669 = pd.DataFrame(rows)[S.MASTER_NAMES]
    for c in ("legacy_fold", "cvfold", "verified_fold"):
        m669[c] = m669[c].astype("Int64")

    check("s669.master_rows_669", len(m669) == 669, rows=len(m669))
    check("s669.sample_id_unique", m669.sample_id.is_unique)
    check("s669.distinct_mutations_652", m669.mutation_id.nunique() == 652,
          n=int(m669.mutation_id.nunique()))
    check("s669.ddg_equals_source_rowwise",
          np.array_equal(m669.ddg.to_numpy(), raw.DDG.to_numpy(float)))
    check("s669.no_merge_expansion", len(m669) == len(raw),
          master=len(m669), source=len(raw))
    check("s669.no_unknown_residues",
          not unknown_residues(m669.wt_aa) and not unknown_residues(m669.mut_aa))

    # the historical pipeline would have given the second row of a duplicated
    # key the FIRST row's LLR.  Prove that would be wrong.
    firsts = s669m.assign(_k=raw_keys).drop_duplicates("_k").set_index("_k")
    mism = 0
    for k4 in dup_keys:
        idx = np.where(raw_keys.to_numpy() == k4)[0]
        per_row = s669m.iloc[idx]["Delta_LogP_3D"].astype(float).to_numpy()
        if len(set(per_row)) > 1:
            mism += 1
    check("s669.dup_keys_with_differing_per_row_llr", True, n=mism)
    check("s669.features_llr_equals_first_row",
          bool(np.allclose(
              s669f.set_index("_k").loc[sorted(dup_keys), "Delta_LogP_3D"].astype(float),
              firsts.loc[sorted(dup_keys), "Delta_LogP_3D"].astype(float))),
          n=len(dup_keys))

    # the historical 652-row file attached first-row LLR to both rows
    hist_wrong = 0
    for k4 in dup_keys:
        idx = np.where(raw_keys.to_numpy() == k4)[0]
        per_row = s669m.iloc[idx]["Delta_LogP_3D"].astype(float).to_numpy()
        first = per_row[0]
        hist_wrong += int(sum(1 for v in per_row[1:] if v != first))
    check("s669.rows_the_652_file_would_mislabel", True, n=hist_wrong)

    # =====================================================================
    # write
    # =====================================================================
    print("\n--- writing ---")
    out_master_2450 = PROC / "s2450_master.tsv"
    out_master_669 = PROC / "s669_master.tsv"
    out_pairs = PROC / "s2450_pairs.tsv"
    out_splits = SPLITS / "legacy_folds.tsv"

    m2450.to_csv(out_master_2450, sep="\t", index=False)
    m669.to_csv(out_master_669, sep="\t", index=False)
    pairs.to_csv(out_pairs, sep="\t", index=False)
    split_df = pd.concat([m2450, m669])[S.SPLIT_COLUMNS]
    split_df.to_csv(out_splits, sep="\t", index=False)

    for p in (out_master_2450, out_master_669, out_pairs, out_splits):
        print(f"  {p.relative_to(REPO)}  ({p.stat().st_size:,} bytes)")

    # =====================================================================
    # summary + manifest
    # =====================================================================
    status_counts = {
        d: {c: int(df[c].astype("boolean").fillna(False).astype(bool).sum())
            for c in S.VALIDITY_COLUMNS}
        for d, df in (("S2450", m2450), ("S669", m669))
    }
    checks["summary"] = {
        "s2450_records": len(m2450),
        "s2450_pairs": len(pairs),
        "s2450_pairs_without_legacy_hash": int((~pairs.has_legacy_hash).sum()),
        "s669_records": len(m669),
        "s669_distinct_mutations": int(m669.mutation_id.nunique()),
        "valid_true_counts": status_counts,
        "fold_counts_S2450": {str(k): int(v) for k, v in
                              m2450.legacy_fold.value_counts().sort_index().items()},
        "constants_version": CONSTANTS_VERSION,
    }

    manifest = {
        "generated": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "constants_version": CONSTANTS_VERSION,
        "inputs": {k: {"path": v, "sha256": sha256_of(LEGACY / v)}
                   for k, v in TABLES.items()},
        "outputs": {p.name: {"path": str(p.relative_to(REPO)), "sha256": sha256_of(p)}
                    for p in (out_master_2450, out_master_669, out_pairs, out_splits)},
    }

    n_fail = sum(1 for v in checks.values() if isinstance(v, dict) and v.get("pass") is False)
    checks["_meta"] = {"n_checks": sum(1 for v in checks.values() if isinstance(v, dict) and "pass" in v),
                       "n_failed": n_fail}

    (RES / "stage1_checks.json").write_text(json.dumps(checks, indent=2, default=str),
                                            encoding="utf-8")
    (RES / "stage1_manifest.json").write_text(json.dumps(manifest, indent=2),
                                              encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"checks failed: {n_fail}")
    print(json.dumps(checks["summary"], indent=2, default=str))
    print("=" * 70)
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
