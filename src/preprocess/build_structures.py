#!/usr/bin/env python3
"""
build_structures.py — stage 3B (revised mapper).

Fixes applied after source review:
  * no truncation of target positions; a long table is emitted instead
  * real global alignment (PairwiseAligner) between reference and polymer
    sequence - no prefix-similarity shortcut, no enumerate-as-mapping
  * stage-2 `reference_sequence_id` is never rewritten; structure identity lives
    in separate columns
  * `mpnn_tensor_index0` is NA until ProteinMPNN's own parser confirms it
  * downloads are atomic and validated against a recorded sha256
  * per-protein artefacts, then a rescan builds the summary, so a second batch
    cannot silently drop the first
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SEQ = REPO / "data" / "sequences"
ST = REPO / "data" / "structures"
RAW = ST / "raw"
MAP = ST / "residue_mappings"
META = ST / "meta"
RES = REPO / "results"
AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V"}
STATUSES = ["mapped_exact", "outside_fragment", "missing_coordinates",
            "residue_mismatch", "ambiguous_alignment", "incomplete_backbone",
            "unresolved_structure"]


def read_fasta(p):
    out, name, chunks = {}, None, []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if line.startswith(">"):
            if name is not None:
                out[name] = "".join(chunks)
            name, chunks = line[1:].strip(), []
        else:
            chunks.append(line.strip())
    if name is not None:
        out[name] = "".join(chunks)
    return out


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def build_requests() -> pd.DataFrame:
    ref = read_fasta(SEQ / "reference_sequences.fasta")
    m = pd.concat([pd.read_csv(REPO / "data/processed/s2450_sequence_verified.tsv", sep="\t"),
                   pd.read_csv(REPO / "data/processed/s669_sequence_verified.tsv", sep="\t")])
    m = m[~m.direction.astype(str).str.lower().str.startswith("rev")]
    rows = []
    for rid, seq in ref.items():
        ds, acc = rid.split(":", 1)
        sub = m[(m.dataset == ds) & (m.canonical_protein_id.astype(str) == acc)]
        is_pdb = acc[:1].isdigit() and len(acc) <= 6
        rows.append({
            "reference_sequence_id": rid,
            "reference_sequence_sha256": hashlib.sha256(seq.encode()).hexdigest(),
            "dataset": ds, "canonical_protein_id": acc,
            "raw_protein_id": sub.raw_protein_id.iloc[0] if len(sub) else "",
            "reference_length": len(seq),
            "n_forward_mutations": int(sub.mutation_id.nunique()),
            "n_target_positions": int(sub.sequence_position.nunique()),
            "requested_source": "RCSB" if is_pdb else "AFDB",
            "structure_status": "pending",
        })
    df = pd.DataFrame(rows).sort_values("reference_sequence_id")
    ST.mkdir(parents=True, exist_ok=True)
    df.to_csv(ST / "structure_requests.tsv", sep="\t", index=False)

    sites = []
    for rid, sub in m.groupby(m.dataset + ":" + m.canonical_protein_id):
        for pos in sorted(sub.sequence_position.unique()):
            aas = sub[sub.sequence_position == pos]
            sites.append({"reference_sequence_id": rid,
                          "reference_position1": int(pos),
                          "wt_aa": str(aas.wt_aa.iloc[0]),
                          "n_records": int(len(aas)),
                          "mut_aa_list": ";".join(sorted(aas.mut_aa.astype(str).unique()))})
    pd.DataFrame(sites).to_csv(ST / "structure_target_sites.tsv", sep="\t", index=False)
    return df


def fetch_afdb(acc: str) -> tuple[Path | None, dict]:
    key = f"AFDB_{acc}"
    dest = RAW / "alphafold" / f"{acc}.cif"
    meta_path = META / f"{key}.json"
    meta = {"structure_key": key, "structure_source": "AFDB",
            "structure_accession": acc}
    if dest.exists() and meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old.get("sha256") == sha(dest):
            return dest, {**old, "status": "cached"}
    try:
        api = f"https://alphafold.ebi.ac.uk/api/prediction/{acc}"
        req = urllib.request.Request(api, headers={"User-Agent": "gatemix/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            info = json.loads(r.read().decode())
        entries = info if isinstance(info, list) else [info]
        entry = next((e for e in entries if e.get("cifUrl")), None)
        if entry is None:
            raise RuntimeError("no cifUrl in AFDB response")
        meta.update(url=entry["cifUrl"], model_version=entry.get("latestVersion"),
                    entry_id=entry.get("entryId"))
        req = urllib.request.Request(entry["cifUrl"],
                                     headers={"User-Agent": "gatemix/1.0"})
        with urllib.request.urlopen(req, timeout=180) as r:
            data = r.read()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".cif.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
        meta.update(status="ok", bytes=len(data), sha256=sha(dest))
    except Exception as e:                       # noqa: BLE001
        meta.update(status="afdb_fetch_failed", error=f"{type(e).__name__}: {e}"[:200])
        return None, meta
    META.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dest, meta


def fetch_rcsb(pdb_id: str) -> tuple[Path | None, dict]:
    key = f"RCSB_{pdb_id}"
    dest = RAW / "pdb" / f"{pdb_id}.cif"
    meta_path = META / f"{key}.json"
    meta = {"structure_key": key, "structure_source": "RCSB",
            "structure_accession": pdb_id}
    if dest.exists() and meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old.get("sha256") == sha(dest):
            return dest, {**old, "status": "cached"}
    url = f"https://files.rcsb.org/download/{pdb_id}.cif"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "gatemix/1.0"})
        with urllib.request.urlopen(req, timeout=180) as r:
            data = r.read()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".cif.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
        meta.update(status="ok", url=url, bytes=len(data), sha256=sha(dest))
    except Exception as e:                       # noqa: BLE001
        meta.update(status="rcsb_fetch_failed", error=f"{type(e).__name__}: {e}"[:200])
        return None, meta
    META.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dest, meta


def map_reference(cif: Path, ref_seq: str, chain_id: str | None = None) -> tuple[pd.DataFrame, dict]:
    """reference position -> polymer position -> modelled residue."""
    from Bio.Align import PairwiseAligner
    from Bio.PDB import MMCIFParser

    structure = MMCIFParser(QUIET=True).get_structure(cif.stem, str(cif))
    model = next(iter(structure))
    info: dict = {"chains_tried": [], "model_id": model.id}

    best = None
    for chain in model:
        if chain_id is not None and chain.id != chain_id:
            continue
        residues = [r for r in chain if r.id[0] == " "]
        if not residues:
            continue
        poly = "".join(AA3.get(r.get_resname(), "X") for r in residues)
        aligner = PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score, aligner.mismatch_score = 2, -2
        aligner.open_gap_score, aligner.extend_gap_score = -10, -0.5
        alignments = aligner.align(ref_seq, poly)
        if len(alignments) == 0:
            continue
        top = alignments[0]
        # ambiguity: a second alignment that maps a target differently is a risk
        ambiguous = False
        if len(alignments) > 1:
            second = alignments[1]
            ambiguous = (top.aligned[0].tolist()[:20] != second.aligned[0].tolist()[:20])
        ref2poly: dict[int, int] = {}
        for rblk, pblk in zip(top.aligned[0], top.aligned[1]):
            for r, p in zip(range(rblk[0], rblk[1]), range(pblk[0], pblk[1])):
                ref2poly[r + 1] = p + 1
        score = (len(ref2poly), top.score, chain.id)
        if best is None or score > best[0]:
            best = (score, chain.id, residues, poly, ref2poly, ambiguous)
        info["chains_tried"].append({"chain": chain.id, "len": len(residues),
                                     "mapped": len(ref2poly), "score": float(top.score)})

    if best is None:
        return pd.DataFrame(), {**info, "mapping_status": "no_chain_aligned"}

    _, cid, residues, poly, ref2poly, ambiguous = best
    if chain_id and chain_id != cid:
        info["requested_chain_not_best"] = chain_id

    rows = []
    for pos in range(1, len(ref_seq) + 1):
        if pos not in ref2poly:
            rows.append({"reference_position1": pos, "reference_aa": ref_seq[pos - 1],
                         "chain_id": cid, "polymer_position1": "",
                         "auth_residue_number": "", "insertion_code": "",
                         "structure_aa": "", "structure_residue_ordinal0": "",
                         "backbone_complete": "", "mpnn_tensor_index0": "",
                         "mapping_status": "outside_fragment" if pos > len(poly)
                         else "missing_coordinates"})
            continue
        p = ref2poly[pos]
        res = residues[p - 1]
        aa = AA3.get(res.get_resname(), "X")
        bb = all(a in res and all(abs(v) < 1e6 for v in res[a].coord) for a in ("N", "CA", "C", "O"))
        st = "ambiguous_alignment" if ambiguous else (
            "mapped_exact" if aa == ref_seq[pos - 1] else "residue_mismatch")
        if st == "mapped_exact" and not bb:
            st = "incomplete_backbone"
        rows.append({"reference_position1": pos, "reference_aa": ref_seq[pos - 1],
                     "chain_id": cid, "polymer_position1": p,
                     "auth_residue_number": int(res.id[1]),
                     "insertion_code": res.id[2].strip(),
                     "structure_aa": aa, "structure_residue_ordinal0": p - 1,
                     "bfactor": float(res["CA"].get_bfactor()) if "CA" in res else None,
                     "backbone_complete": bool(bb), "mpnn_tensor_index0": "",
                     "mapping_status": st})
    return pd.DataFrame(rows), {**info, "chain_id": cid, "mapping_status": "ok",
                                "ambiguous": ambiguous}


def rescan() -> pd.DataFrame:
    rows = []
    for p in sorted(META.glob("*.json")):
        m = json.loads(p.read_text())
        mapf = MAP / f"{m['structure_key']}.tsv"
        if mapf.exists():
            t = pd.read_csv(mapf, sep="\t")
            m["mapped_positions"] = int((t.mapping_status == "mapped_exact").sum())
            m["positions_total"] = int(len(t))
        rows.append(m)
    df = pd.DataFrame(rows)
    df.to_csv(ST / "structure_manifest.tsv", sep="\t", index=False)
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", action="store_true")
    ap.add_argument("--afdb", nargs="*", default=[])
    ap.add_argument("--rcsb", nargs="*", default=[])
    ap.add_argument("--chain", nargs="*", default=[],
                    help="accession=chain, e.g. 1ARR=A")
    ap.add_argument("--ref-for", nargs="*", default=[],
                    help="accession=reference_sequence_id pairs, e.g. 1ARR=P03050")
    args = ap.parse_args()

    if args.requests:
        df = build_requests()
        print(f"structure_requests.tsv: {len(df)} rows")
        sites = pd.read_csv(ST / "structure_target_sites.tsv", sep="\t")
        print(f"structure_target_sites.tsv: {len(sites)} positions, no truncation")

    MAP.mkdir(parents=True, exist_ok=True)
    ref = read_fasta(SEQ / "reference_sequences.fasta")
    by_acc = {}
    for rid in ref:
        by_acc.setdefault(rid.split(":")[1], rid)

    chain_for = {}
    for spec in args.chain:
        if "=" in spec:
            k, v = spec.split("=", 1)
            chain_for[k] = v
    ref_for = {}
    for spec in args.ref_for:
        if "=" in spec:
            k, v = spec.split("=", 1)
            ref_for[k] = v
    jobs = [(a, "afdb") for a in args.afdb] + [(a, "rcsb") for a in args.rcsb]
    for acc, kind in jobs:
        path, meta = fetch_afdb(acc) if kind == "afdb" else fetch_rcsb(acc)
        print(f"  {acc}: {meta['status']}")
        if path is None:
            continue
        rid = ref_for.get(acc) or meta.get("reference_sequence_id") or by_acc.get(acc)
        if rid is not None and rid not in ref and rid in by_acc:
            rid = by_acc[rid]
        if rid is None or rid not in ref:
            print(f"    no stage-2 reference for {acc}; mapping skipped")
            continue
        import structure_mapping as sm
        tgt = set(pd.read_csv(ST / "structure_target_sites.tsv", sep="\t")
                  .query("reference_sequence_id == @rid").reference_position1.astype(int))
        tbl, info = sm.map_reference(path, ref[rid], chain_for.get(acc), tgt)
        meta.update(info)
        meta["reference_sequence_id"] = rid
        tbl.insert(0, "reference_sequence_id", rid)
        (MAP / f"{meta['structure_key']}.tsv").write_text(
            tbl.to_csv(sep="\t", index=False), encoding="utf-8")
        (META / f"{meta['structure_key']}.json").write_text(json.dumps(meta, indent=2),
                                                           encoding="utf-8")
        if len(tbl):
            print(f"    chain {info.get('chain_id')}: "
                  f"{(tbl.mapping_status == 'mapped_exact').sum()}/{len(tbl)} exact")

    df = rescan()
    if len(df):
        cols = [c for c in ("structure_key", "status", "mapped_positions",
                             "positions_total", "chain_id") if c in df.columns]
        print(df[cols].to_string(index=False))
        df.to_csv(RES / "stage3b_pilot_coverage.tsv", sep="\t", index=False)
        for f in MAP.glob("*.tsv"):
            pass
        frames = [pd.read_csv(f, sep="\t") for f in sorted(MAP.glob("*.tsv"))]
        if frames:
            pd.concat(frames).to_csv(RES / "stage3b_pilot_mapping.tsv", sep="\t", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
