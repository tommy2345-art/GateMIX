#!/usr/bin/env python3
"""
extract_dssp.py — stage 3B.3 (rev 2).

Fixes from external review:
  * DSSP now runs on an explicitly prepared structure, so "target chain A" really
    means monomer context.  Running DSSP on the full dimer and then filtering the
    output is NOT a monomer context.
  * DSSP keys include the insertion code (10, 10A, 10B used to collide)
  * Sander max-ASA is read from Biopython, not hand-typed (Glu is 194, not 189)
  * unknown secondary-structure codes raise instead of silently becoming coil
    (and `"" in "HGI"` is True in Python, so empty labels were classified H)
  * pLDDT must be finite and in 0..100 before it counts as valid
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
ST = REPO / "data" / "structures"
PREP = ST / "prepared"
RES = REPO / "results"

from Bio.Data.PDBData import residue_sasa_scales  # noqa: E402

from Bio.SeqUtils import seq1

MAX_ASA = {seq1(k): float(v) for k, v in residue_sasa_scales["Sander"].items()}
assert len(MAX_ASA) == 20 and MAX_ASA["E"] == 194.0 and MAX_ASA["A"] == 106.0
COIL_CODES = {"T", "S", " ", "", "P", "-"}


def ss3(ss: str) -> str:
    if ss in {"H", "G", "I"}:
        return "H"
    if ss in {"E", "B"}:
        return "E"
    if ss in COIL_CODES:
        return "C"
    raise ValueError(f"unknown DSSP code: {ss!r}")


def prepare_monomer(cif: Path, chain_id: str, model_num: str, out: Path) -> Path:
    from Bio.PDB import MMCIFParser, PDBIO, Select

    class OneChain(Select):
        def accept_chain(self, chain):
            return chain.id == chain_id

        def accept_model(self, model):
            return str(model.serial_num) == str(model_num)

    s = MMCIFParser(QUIET=True).get_structure(cif.stem, str(cif))
    out.parent.mkdir(parents=True, exist_ok=True)
    # A PDB written by PDBIO has no CRYST1 record and mkdssp 4 rejects it; an
    # MMCIFIO round-trip loses the entity/poly_seq categories and mkdssp then
    # reports 0 residues.  Writing the ATOM records plus a minimal CRYST1 header
    # satisfies the PDB parser without altering any coordinate.
    from Bio.PDB import PDBIO
    io = PDBIO()
    io.set_structure(s)
    io.save(str(out), OneChain())
    body = out.read_text()
    out.write_text("CRYST1    1.000    1.000    1.000  90.00  90.00  90.00 P 1           1\n"
                   + body)
    return out


def run_dssp(path: Path, out: Path) -> bool:
    try:
        subprocess.run(["mkdssp", "--output-format", "dssp", "-i", str(path),
                        "-o", str(out)], check=True, capture_output=True, timeout=300)
        return True
    except Exception:                       # noqa: BLE001
        return False


def parse_dssp(p: Path) -> dict[tuple[str, int, str], dict]:
    rows, started = {}, False
    for line in p.read_text(errors="replace").splitlines():
        if line.startswith("  #  RESIDUE"):
            started = True
            continue
        if not started or len(line) < 38:
            continue
        try:
            resnum = int(line[5:10])
        except ValueError:
            continue
        chain, ins, aa, ss = line[11], line[10].strip(), line[13], line[16]
        acc = int(line[34:38]) if line[34:38].strip() else 0
        rows[(chain, resnum, ins)] = {
            "aa": aa, "ss_raw": ss, "asa": acc, "ss3": ss3(ss),
            "rsa": round(min(1.0, acc / MAX_ASA[aa.upper()]), 4)}
    return rows


def main() -> int:
    targets = pd.read_csv(ST / "structure_target_sites.tsv", sep="\t")
    out_rows, summary = [], []

    for mf in sorted((ST / "residue_mappings").glob("*.tsv")):
        m = pd.read_csv(mf, sep="\t")
        key = mf.stem
        acc = key.split("_", 1)[1]
        cif = next((p for p in ST.rglob(f"{acc}.cif")), None)
        if cif is None:
            summary.append({"structure_key": key, "dssp": "no_cif"})
            continue
        chain_id = str(m.label_asym_id.iloc[0])
        model_num = "1"
        meta_f = ST / "meta" / f"{key}.json"
        if meta_f.exists():
            model_num = str(json.loads(meta_f.read_text()).get("model_num", "1"))

        prepared = PREP / f"{key}_model{model_num}_monomer_{chain_id}.pdb"
        prepare_monomer(cif, chain_id, model_num, prepared)

        # the join key is taken from the prepared file itself, so no numbering
        # assumption survives from the original mmCIF
        from Bio.PDB import PDBParser as _PP
        _s = _PP(QUIET=True).get_structure("prep", str(prepared))
        _m = next(iter(_s))
        prep_chain = next(iter(_m)).id if len(list(_m)) else chain_id
        prep_keys = {}
        for i, res in enumerate(_m[prep_chain]):
            prep_keys[i + 1] = (prep_chain, int(res.id[1]), str(res.id[2]).strip())

        DBG = RES / "stage3b_debug"
        DBG.mkdir(parents=True, exist_ok=True)
        dssp_out = DBG / f"{key}_raw.dssp"
        ok = run_dssp(prepared, dssp_out)
        parsed = parse_dssp(dssp_out) if ok else {}
        if not ok or not parsed:
            print(f"  [{key}] dssp_ok={ok} parsed={len(parsed)} file={dssp_out}")

        rid = m.reference_sequence_id.iloc[0]
        site = targets[targets.reference_sequence_id == rid]
        hits = 0
        for _, s in site.iterrows():
            mm = m[m.reference_position1 == int(s.reference_position1)]
            if not len(mm):
                continue
            r = mm.iloc[0]
            if r.mapping_status != "mapped_exact" or pd.isna(r.auth_residue_number):
                continue
            try:
                k = prep_keys.get(int(r.polymer_position1))
            except (TypeError, ValueError):
                k = None
            if k is None:
                continue
            d = parsed.get(k)
            if d is None:
                continue
            if d["aa"].upper() != str(r.structure_aa).upper():
                continue
            hits += 1
            b = r.bfactor
            plddt_ok = bool(key.startswith("AFDB") and pd.notna(b) and 0 <= float(b) <= 100)
            out_rows.append({
                "reference_sequence_id": rid,
                "reference_position1": int(s.reference_position1),
                "wt_aa": s.wt_aa, "structure_key": key,
                "structure_context": f"monomer_{chain_id}",
                "prepared_file": prepared.name,
                "label_asym_id": chain_id,
                "auth_residue_number": k[1],
                "insertion_code": k[2],
                "ss3": d["ss3"], "ss_raw": d["ss_raw"], "asa": d["asa"], "rsa": d["rsa"],
                "plddt": round(float(b) / 100.0, 4) if plddt_ok else None,
                "plddt_valid": plddt_ok,
                "plddt_source": "afdb_bfactor" if plddt_ok else
                                ("not_available_experimental_structure"
                                 if key.startswith("RCSB") else "invalid_bfactor"),
            })
        summary.append({"structure_key": key, "dssp": "ok" if ok else "failed",
                        "context": f"monomer_{chain_id}", "model": model_num,
                        "target_sites": int(len(site)), "sites_with_dssp": hits})

    df = pd.DataFrame(out_rows)
    df.to_csv(RES / "stage3b_dssp_pilot.tsv", sep="\t", index=False)
    (RES / "stage3b_dssp_coverage.json").write_text(json.dumps(summary, indent=2),
                                                    encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False))
    if len(df):
        print(f"\nrows {len(df)}  ss3={df.ss3.value_counts().to_dict()}  "
              f"plddt_valid={int(df.plddt_valid.sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
