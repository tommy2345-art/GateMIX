#!/usr/bin/env python3
"""
build_sequences.py — stage 2, steps 2.2-2.4.

For every record in the frozen stage-1 master:
  * resolve the reference sequence from the DDGemb FASTA
  * check the mutation site (range, WT residue)
  * build the mutant sequence and prove it differs at exactly one position
  * compute new SHA256 identities (MD5 is kept only for historical comparison)

Outputs (never overwrites the stage-1 master):
    data/sequences/reference_sequences.fasta
    data/sequences/mutant_sequences.fasta
    data/sequences/sequence_manifest.tsv
    data/processed/s2450_sequence_verified.tsv
    data/processed/s669_sequence_verified.tsv
    results/stage2_sequence_checks.json
    results/stage2_hash_comparison.tsv
    results/stage2_unresolved.tsv
    results/stage2_manifest.json
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from preprocess.io_legacy import norm_id, read_processed  # noqa: E402

RAW = REPO / "data" / "raw" / "ddgemb"
SEQ = REPO / "data" / "sequences"
PROC = REPO / "data" / "processed"
RES = REPO / "results"

# sequence_resolution_status vocabulary
ST_VERIFIED = "verified"                      # site ok, mutant ok, legacy md5 matches
ST_RECOVERED = "recovered_no_legacy"          # valid, but no legacy hash ever existed
ST_MISMATCH = "verified_legacy_mismatch"      # valid sequence, historical hash differs
ST_NO_SEQ = "unresolved_no_reference"
ST_BAD_SITE = "residue_mismatch"
ST_BAD_POS = "position_invalid"
ST_NOT_SINGLE = "not_single_point"

checks: dict[str, object] = {}


def chk(name: str, ok: bool, **detail) -> bool:
    checks[name] = {"pass": bool(ok), **detail}
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" +
          ("".join(f"  {k}={v}" for k, v in detail.items())))
    return bool(ok)


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def md5(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def clean(x) -> str:
    """NaN-safe string for an optional column read back from CSV."""
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except (TypeError, ValueError):
        pass
    s = str(x)
    return "" if s in ("nan", "None", "<NA>") else s


def read_fasta(path: Path) -> dict[str, str]:
    """Multi-line aware FASTA reader (never assume two lines per record)."""
    seqs, name, chunks = {}, None, []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        if line.startswith(">"):
            if name is not None:
                seqs[name] = "".join(chunks)
            name, chunks = line[1:].strip(), []
        else:
            chunks.append(line.strip())
    if name is not None:
        seqs[name] = "".join(chunks)
    return seqs


def write_fasta(path: Path, items: list[tuple[str, str]], width: int = 60) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for name, seq in items:
            f.write(f">{name}\n")
            for i in range(0, len(seq), width):
                f.write(seq[i:i + width] + "\n")


def id_fields(raw: str) -> tuple[str, str, str]:
    """(lookup_id, suffix, id_type) — string parsing only, not identity proof."""
    if "WT" in raw:
        head, tail = raw.split("WT", 1)
        if re.fullmatch(r"[A-Z]\d+[A-Z]", tail):
            return head, "WT" + tail, "uniprot_with_suffix"
    m = re.fullmatch(r"(.+?)([A-Z])(\d+)([A-Z])", raw)
    if m:
        return m.group(1), raw[len(m.group(1)):], "uniprot_with_suffix"
    if re.fullmatch(r"[0-9][A-Za-z0-9]{3}[A-Za-z]", raw):
        return raw, "", "pdb_chain"
    return raw, "", "uniprot"


def main() -> int:
    SEQ.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("STAGE 2 - reference sequences, mutation validation, verified hashes")
    print("=" * 70)

    ref_records: list[tuple[str, str]] = []
    mut_records: list[tuple[str, str]] = []
    manifest_rows: list[dict] = []
    unresolved_rows: list[dict] = []
    hash_rows: list[dict] = []
    verified_frames: dict[str, pd.DataFrame] = {}

    for tag, master_name, out_name in (
        ("S2450", "s2450_master.tsv", "s2450_sequence_verified.tsv"),
        ("S669", "s669_master.tsv", "s669_sequence_verified.tsv"),
    ):
        print(f"\n--- {tag} ---")
        fa = read_fasta(RAW / f"{tag}.fasta")
        m = read_processed(PROC / master_name)
        chk(f"{tag}.master_rows", len(m) > 0, rows=len(m))

        ref_ids = set()
        # one mutant sequence per mutation (both directions share it)
        mutation_done: dict[str, dict] = {}

        seq_len: dict[str, int] = {}
        out_rows = []
        counters = {k: 0 for k in (ST_VERIFIED, ST_RECOVERED, ST_MISMATCH,
                                   ST_NO_SEQ, ST_BAD_SITE, ST_BAD_POS, ST_NOT_SINGLE)}

        for _, r in m.iterrows():
            raw_id = str(r.raw_protein_id)
            lookup, suffix, id_type = id_fields(raw_id)
            canon = norm_id(raw_id)
            seq = fa.get(canon)
            pos = int(r.sequence_position)
            wt, mt = str(r.wt_aa), str(r.mut_aa)

            row = {
                "sample_id": r.sample_id,
                "dataset": tag,
                "raw_protein_id": raw_id,
                "reference_lookup_id": lookup,
                "id_suffix": suffix,
                "id_type": id_type,
                "reference_sequence_id": f"{tag}:{canon}" if seq else "",
                "sequence_position": pos,
                "wt_aa": wt,
                "mut_aa": mt,
                "direction": r.direction,
            }

            status = ST_NO_SEQ
            lmatch = "not_evaluated"
            ref_aa = ""
            if seq is not None:
                seq_len[canon] = len(seq)
                if f"{tag}:{canon}" not in ref_ids:
                    ref_ids.add(f"{tag}:{canon}")
                    ref_records.append((f"{tag}:{canon}", seq))

                if not (1 <= pos <= len(seq)):
                    status = ST_BAD_POS
                else:
                    ref_aa = seq[pos - 1]
                    # reference residue is wt_aa forward, mut_aa for a reverse record
                    if wt == ref_aa:
                        forward, other = True, mt
                    elif mt == ref_aa:
                        forward, other = False, wt
                    else:
                        status = ST_BAD_SITE
                        forward, other = True, mt

                    if status not in (ST_BAD_POS, ST_BAD_SITE):
                        mut_seq = seq[: pos - 1] + other + seq[pos:]
                        diffs = [i for i, (a, b) in enumerate(zip(seq, mut_seq)) if a != b]
                        if not (len(seq) == len(mut_seq) and diffs == [pos - 1]
                                and mut_seq[pos - 1] == other):
                            status = ST_NOT_SINGLE
                        else:
                            # the corrected mutation identity uses the canonical
                            # base id (stage-1 master still carries the suffixed
                            # form for the 19 WT-suffixed S669 proteins)
                            wt_f, mt_f = (wt, mt) if forward else (mt, wt)
                            mid = f"{canon}_{wt_f}{pos}{mt_f}"
                            row["mutation_id_verified"] = mid
                            if mid not in mutation_done:
                                mutation_done[mid] = {
                                    "wt_seq": seq, "mut_seq": mut_seq,
                                    "pos": pos, "wt": wt if forward else other,
                                }
                                mut_records.append((mid, mut_seq))

                            # direction-aware verified hashes
                            if str(r.direction).lower().startswith("rev"):
                                src_seq, tgt_seq = mut_seq, seq
                            else:
                                src_seq, tgt_seq = seq, mut_seq
                            row["source_hash_verified"] = sha256(src_seq)
                            row["target_hash_verified"] = sha256(tgt_seq)

                            legacy_src = clean(r.source_hash_legacy)
                            legacy_tgt = clean(r.target_hash_legacy)
                            if not legacy_src and not legacy_tgt:
                                status = ST_RECOVERED
                                lmatch = "no_legacy_hash"
                            else:
                                ok_src = legacy_src == md5(src_seq)
                                ok_tgt = legacy_tgt == md5(tgt_seq)
                                lmatch = "both_match" if (ok_src and ok_tgt) else \
                                         ("source_match" if ok_src else
                                          ("target_match" if ok_tgt else "neither"))
                                status = ST_VERIFIED if (ok_src and ok_tgt) else ST_MISMATCH

            row["reference_sequence_length"] = seq_len.get(canon, "")
            row["reference_sequence_sha256"] = sha256(seq) if seq else ""
            row["mutant_sequence_sha256"] = row.get("target_hash_verified", "")
            row["legacy_md5_status"] = lmatch
            row["sequence_resolution_status"] = status
            row["sequence_valid"] = status in (ST_VERIFIED, ST_RECOVERED, ST_MISMATCH)
            counters[status] += 1
            out_rows.append(row)

            if not row["sequence_valid"]:
                unresolved_rows.append(row)

            if seq is not None and status not in (ST_BAD_POS, ST_BAD_SITE, ST_NOT_SINGLE):
                hash_rows.append({
                    "sample_id": r.sample_id,
                    "dataset": tag,
                    "raw_protein_id": raw_id,
                    "mutation": f"{wt}{pos}{mt}",
                    "direction": r.direction,
                    "legacy_source_md5": clean(r.source_hash_legacy),
                    "legacy_target_md5": clean(r.target_hash_legacy),
                    "recomputed_source_md5": md5(src_seq),
                    "recomputed_target_md5": md5(tgt_seq),
                    "source_match": clean(r.source_hash_legacy) == md5(src_seq),
                    "target_match": clean(r.target_hash_legacy) == md5(tgt_seq),
                    "status": row["legacy_md5_status"],
                })

        seqdf = pd.DataFrame(out_rows)
        manifest_rows.extend(out_rows)

        # merge the *new* columns onto a copy of the frozen master.
        # source_hash_verified / target_hash_verified / sequence_valid already
        # exist there (empty / NA), so they are mapped in rather than merged,
        # otherwise pandas would suffix them into _x / _y.
        right = seqdf.set_index("sample_id")
        extra = [c for c in seqdf.columns if c not in m.columns and c != "sample_id"]
        merged = m.merge(seqdf[["sample_id"] + extra], on="sample_id", how="left")
        for c in ("source_hash_verified", "target_hash_verified"):
            merged[c] = merged["sample_id"].map(right[c]).fillna("")
        merged["sequence_valid"] = merged["sample_id"].map(
            right["sequence_valid"]).astype("boolean")
        # adopt the corrected mutation identity (canonical base id)
        if "mutation_id_verified" in merged.columns:
            merged["mutation_id"] = merged["mutation_id_verified"].fillna(merged["mutation_id"])
            merged = merged.drop(columns=["mutation_id_verified"])
        merged["pair_id"] = merged["mutation_id"]
        verified_frames[tag] = merged
        merged.to_csv(PROC / out_name, sep="\t", index=False)

        n_valid = int(seqdf.sequence_valid.sum())
        chk(f"{tag}.sequence_valid_rate", n_valid > 0,
            valid=n_valid, total=len(seqdf), pct=f"{n_valid/len(seqdf)*100:.2f}%")
        chk(f"{tag}.status_breakdown", True, **counters)
        chk(f"{tag}.no_unexpected_unresolved",
            counters[ST_BAD_POS] + counters[ST_BAD_SITE] + counters[ST_NOT_SINGLE] == 0,
            bad=counters[ST_BAD_POS] + counters[ST_BAD_SITE] + counters[ST_NOT_SINGLE])

        # 80-record recovery, reported explicitly
        if tag == "S2450":
            rec = int((seqdf.sequence_resolution_status == ST_RECOVERED).sum())
            chk("s2450.recovered_records_80", rec == 80, n=rec)

    # ---------- write outputs ----------
    write_fasta(SEQ / "reference_sequences.fasta", ref_records)
    write_fasta(SEQ / "mutant_sequences.fasta", mut_records)

    man = pd.DataFrame(manifest_rows)
    man.to_csv(SEQ / "sequence_manifest.tsv", sep="\t", index=False)
    pd.DataFrame(hash_rows).to_csv(RES / "stage2_hash_comparison.tsv", sep="\t", index=False)
    pd.DataFrame(unresolved_rows).to_csv(RES / "stage2_unresolved.tsv", sep="\t", index=False)

    chk("outputs.reference_fasta_records", len(ref_records) > 0, n=len(ref_records))
    chk("outputs.mutant_fasta_records", len(mut_records) > 0, n=len(mut_records))

    # ---------- summary ----------
    summary = {}
    for tag, df in (("S2450", verified_frames["S2450"]), ("S669", verified_frames["S669"])):
        summary[tag] = {
            "records": int(len(df)),
            "sequence_valid_true": int(df.sequence_valid.fillna(False).sum()),
            "status": {str(k): int(v) for k, v in
                       df.sequence_resolution_status.value_counts().items()},
        }

    checks["summary"] = summary
    n_fail = sum(1 for v in checks.values() if isinstance(v, dict) and v.get("pass") is False)
    checks["_meta"] = {"n_checks": sum(1 for v in checks.values()
                                       if isinstance(v, dict) and "pass" in v),
                       "n_failed": n_fail}

    (RES / "stage2_sequence_checks.json").write_text(
        json.dumps(checks, indent=2, default=str), encoding="utf-8")

    manifest = {
        "generated": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "inputs": {"S2450.fasta": sha256((RAW / "S2450.fasta").read_text(encoding="utf-8")),
                   "S669.fasta": sha256((RAW / "S669.fasta").read_text(encoding="utf-8"))},
        "outputs": {p.name: sha256(p.read_text(encoding="utf-8"))
                    for p in (SEQ / "reference_sequences.fasta",
                              SEQ / "mutant_sequences.fasta",
                              SEQ / "sequence_manifest.tsv",
                              PROC / "s2450_sequence_verified.tsv",
                              PROC / "s669_sequence_verified.tsv")},
        "hash_convention": "new identities use SHA256; MD5 is kept only to compare "
                           "with the historical feature tables",
    }
    (RES / "stage2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"checks failed: {n_fail}")
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
