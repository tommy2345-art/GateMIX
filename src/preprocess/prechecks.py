#!/usr/bin/env python3
"""
prechecks.py — stage 2 pre-flight checks (items 02-04, 05-07 of the review).

1. did the norm_id() fix propagate into every derived field?
2. four-way SHA256 intersection between train and test sequences
3. non-standard amino-acid audit (ESM-2 / ProteinMPNN alphabet safety)
4. true uniqueness of the 202 reference + 3102 mutant sequences
5. the 2 legacy-hash mismatches, in their own file
6. sequence length distribution + ESM-2 cache estimate

    python src/preprocess/prechecks.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from preprocess.io_legacy import norm_id, read_processed  # noqa: E402

SEQ = REPO / "data" / "sequences"
PROC = REPO / "data" / "processed"
RES = REPO / "results"
STD_AA = set("ACDEFGHIKLMNPQRSTVWY")
STRICT_SUFFIX = re.compile(r"^(.+)WT([A-Z])([1-9]\d*)([A-Z])$")

out: dict[str, object] = {}


def chk(name: str, ok: bool, **d) -> None:
    out[name] = {"pass": bool(ok), **d}
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" +
          ("".join(f"  {k}={v}" for k, v in d.items())))


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def read_fasta(p: Path) -> list[tuple[str, str]]:
    recs, name, chunks = [], None, []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if line.startswith(">"):
            if name is not None:
                recs.append((name, "".join(chunks)))
            name, chunks = line[1:].strip(), []
        else:
            chunks.append(line.strip())
    if name is not None:
        recs.append((name, "".join(chunks)))
    return recs


def main() -> int:
    print("=" * 70)
    print("STAGE 2 PRE-FLIGHT CHECKS")
    print("=" * 70)

    masters = {"S2450": read_processed(PROC / "s2450_sequence_verified.tsv"),
               "S669": read_processed(PROC / "s669_sequence_verified.tsv")}

    # ---------------- 1. ID derived-field sync ----------------
    print("\n--- 1. identifier sync after the norm_id fix ---")
    for tag, df in masters.items():
        bad_canon = bad_mut = bad_pair = 0
        suffix_bad = []
        for _, r in df.iterrows():
            raw = str(r.raw_protein_id)
            if norm_id(raw) != str(r.canonical_protein_id):
                bad_canon += 1
            if str(r.mutation_id) != str(r.pair_id):
                bad_pair += 1
            # mutation_id must carry the corrected base id, not the suffixed one
            if str(r.mutation_id).startswith(str(r.canonical_protein_id) + "_") is False:
                bad_mut += 1
            m = STRICT_SUFFIX.match(raw)
            if m:
                base, swt, spos, smt = m.groups()
                if (swt, int(spos), smt) != (str(r.wt_aa), int(r.sequence_position), str(r.mut_aa)) \
                        and not str(r.direction).lower().startswith("rev"):
                    suffix_bad.append(f"{r.sample_id}:{raw} vs {r.wt_aa}{r.sequence_position}{r.mut_aa}")
        chk(f"{tag}.canonical_id_matches_norm_id", bad_canon == 0, bad=bad_canon)
        chk(f"{tag}.mutation_id_uses_canonical_base", bad_mut == 0, bad=bad_mut)
        chk(f"{tag}.pair_id_equals_mutation_id", bad_pair == 0, bad=bad_pair)
        chk(f"{tag}.suffix_matches_mutation", len(suffix_bad) == 0, bad=len(suffix_bad),
            example=suffix_bad[:2])

    # ---------------- 2. four-way SHA256 intersection ----------------
    print("\n--- 2. train/test sequence overlap (SHA256) ---")
    sets: dict[str, dict[str, set]] = {}
    for tag, df in masters.items():
        fwd = df[df.direction.astype(str).str.lower().str.startswith("for")]
        sets[tag] = {
            "WT": set(df.reference_sequence_sha256.dropna().astype(str)) - {""},
            "MUT": set(fwd.target_hash_verified.dropna().astype(str)) - {""},
        }
    combos = [("Train WT", "S2450", "WT", "Test WT", "S669", "WT"),
              ("Train WT", "S2450", "WT", "Test MUT", "S669", "MUT"),
              ("Train MUT", "S2450", "MUT", "Test WT", "S669", "WT"),
              ("Train MUT", "S2450", "MUT", "Test MUT", "S669", "MUT")]
    overlap_rows = []
    for na, da, ka, nb, db, kb in combos:
        inter = sets[da][ka] & sets[db][kb]
        overlap_rows.append({"set_a": na, "set_b": nb, "n_a": len(sets[da][ka]),
                             "n_b": len(sets[db][kb]), "intersection": len(inter),
                             "examples": ";".join(sorted(inter)[:3])})
    ov = pd.DataFrame(overlap_rows)
    ov.to_csv(RES / "stage2_sequence_overlap.tsv", sep="\t", index=False)
    chk("overlap.all_four_zero", bool((ov.intersection == 0).all()),
        **{r.set_a + "∩" + r.set_b: int(r.intersection) for _, r in ov.iterrows()})

    # identical sequences behind different protein ids within train
    refs = read_fasta(SEQ / "reference_sequences.fasta")
    by_hash: dict[str, list[str]] = {}
    for name, s in refs:
        by_hash.setdefault(sha(s), []).append(name)
    dup_groups = {h: v for h, v in by_hash.items() if len(v) > 1}
    chk("overlap.no_duplicate_reference_sequences", len(dup_groups) == 0,
        groups=len(dup_groups), example=list(dup_groups.values())[:1])

    # ---------------- 3. non-standard amino acids ----------------
    print("\n--- 3. non-standard residues ---")
    report = []
    for fname in ("reference_sequences.fasta", "mutant_sequences.fasta"):
        for name, s in read_fasta(SEQ / fname):
            odd = Counter(c for c in s if c not in STD_AA)
            if odd:
                report.append({"file": fname, "id": name, "length": len(s),
                               "chars": ";".join(f"{c}x{n}" for c, n in odd.items()),
                               "positions": ";".join(
                                   str(i + 1) for i, c in enumerate(s) if c not in STD_AA)[:200]})
    pd.DataFrame(report).to_csv(RES / "stage2_nonstandard_residues.tsv", sep="\t", index=False)
    chk("residues.all_standard", len(report) == 0, n_seq_with_odd=len(report))

    # ---------------- 4. true uniqueness ----------------
    print("\n--- 4. sequence uniqueness ---")
    muts = read_fasta(SEQ / "mutant_sequences.fasta")
    all_recs = [(f"ref:{n}", s, "reference") for n, s in refs] + \
               [(f"mut:{n}", s, "mutant") for n, s in muts]
    uniq: dict[str, str] = {}
    aliases = []
    for lid, s, kind in all_recs:
        h = sha(s)
        aliases.append({"logical_id": lid, "kind": kind, "sha256": h, "length": len(s)})
        uniq.setdefault(h, s)
    pd.DataFrame(aliases).to_csv(SEQ / "sequence_aliases.tsv", sep="\t", index=False)
    with open(SEQ / "unique_sequences.fasta", "w", encoding="utf-8", newline="\n") as f:
        for h, s in uniq.items():
            f.write(f">{h}\n")
            for i in range(0, len(s), 60):
                f.write(s[i:i + 60] + "\n")
    chk("unique.counts", True, logical=len(all_recs), unique=len(uniq),
        refs=len(refs), mutants=len(muts))
    chk("unique.mutant_names_unique", len({n for n, _ in muts}) == len(muts),
        n=len(muts), uniq_names=len({n for n, _ in muts}))

    # ---------------- 5. legacy hash mismatch ----------------
    print("\n--- 5. legacy hash mismatches ---")
    mm = []
    for tag, df in masters.items():
        sub = df[df.sequence_resolution_status == "verified_legacy_mismatch"]
        for _, r in sub.iterrows():
            mm.append({"sample_id": r.sample_id, "dataset": tag,
                       "raw_protein_id": r.raw_protein_id,
                       "mutation": f"{r.wt_aa}{r.sequence_position}{r.mut_aa}",
                       "legacy_source_md5": r.source_hash_legacy,
                       "legacy_target_md5": r.target_hash_legacy,
                       "verified_source_sha256": r.source_hash_verified,
                       "verified_target_sha256": r.target_hash_verified,
                       "sequence_valid": r.sequence_valid,
                       "note": "official reference is valid; historical construct differs"})
    pd.DataFrame(mm).to_csv(RES / "stage2_legacy_hash_mismatch.tsv", sep="\t", index=False)
    chk("legacy_mismatch.rows_2", len(mm) == 2, n=len(mm))
    chk("legacy_mismatch.sequence_valid_kept",
        bool(all(str(x["sequence_valid"]).lower() in ("true", "1") for x in mm)))

    # ---------------- 6. length distribution + cache estimate ----------------
    print("\n--- 6. length distribution / cache estimate ---")
    lens = np.array([len(s) for _, s in refs])
    q = {f"p{p}": int(np.percentile(lens, p)) for p in (50, 90, 95, 99)}
    over1022 = [(n, len(s)) for n, s in refs if len(s) > 1022]
    # mutations whose position falls beyond 1022
    muts_beyond = 0
    for tag, df in masters.items():
        muts_beyond += int((df.sequence_position > 1022).sum())
    uniq_len = sum(len(s) for s in uniq.values())
    uniq_lens = np.array([len(s) for s in uniq.values()])
    # three distinct length notions, never to be mixed again
    long_seq_records = 0
    for tag, df in masters.items():
        seq_len = dict(zip(df.reference_sequence_id, df.reference_sequence_length))
        long_seq_records += int(sum(1 for v in df.reference_sequence_id.map(seq_len)
                                    if pd.notna(v) and float(v) > 1022))
    est = {
        "reference_records": len(refs),
        "mutant_records": len(muts),
        "unique_sequences": len(uniq),
        # length stats are reported for BOTH populations on purpose
        "ref_len_min": int(lens.min()), "ref_len_max": int(lens.max()),
        "ref_len_mean": round(float(lens.mean()), 2),
        "uniq_len_mean": round(float(uniq_lens.mean()), 2),
        "ref_len_percentiles": q,
        # the three categories the review asked for
        "long_sequence_records": long_seq_records,
        "mutation_outside_prefix": muts_beyond,
        "window_required": long_seq_records,
        "refs_over_1022": len(over1022),
        "unique_total_residues": uniq_len,
        "fp16_gib": round(uniq_len * 1280 * 2 / 2**30, 2),
        "fp32_gib": round(uniq_len * 1280 * 4 / 2**30, 2),
        "fp16_bytes": uniq_len * 1280 * 2,
        "fp32_bytes": uniq_len * 1280 * 4,
        "unit_note": "input_sequence_length counts the FULL sequence; a windowed "
                     "extraction would store fewer residues per record",
    }
    pd.DataFrame([{"protein_id": n, "length": l} for n, l in
                  sorted(((n, len(s)) for n, s in refs), key=lambda x: -x[1])
                  ]).to_csv(RES / "stage2_sequence_lengths.tsv", sep="\t", index=False)
    (RES / "stage3a_cache_estimate.json").write_text(json.dumps(est, indent=2), encoding="utf-8")
    chk("length.distribution_written", True,
        **{k: est[k] for k in ("ref_len_min", "ref_len_max", "ref_len_mean",
                               "uniq_len_mean", "long_sequence_records",
                               "mutation_outside_prefix")})
    chk("length.unique_residues", True, residues=uniq_len,
        fp16_gib=est["fp16_gib"], fp32_gib=est["fp32_gib"])

    n_fail = sum(1 for v in out.values() if isinstance(v, dict) and v.get("pass") is False)
    out["_meta"] = {"n_checks": sum(1 for v in out.values()
                                    if isinstance(v, dict) and "pass" in v),
                    "n_failed": n_fail,
                    "generated": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")}
    (RES / "stage2_prechecks.json").write_text(json.dumps(out, indent=2, default=str),
                                               encoding="utf-8")
    print("\n" + "=" * 70)
    print(f"prechecks failed: {n_fail}")
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
