#!/usr/bin/env python3
"""
structure_mapping.py — reference -> structure mapper (rev 3).

Fix log (each found by external execution of rev 2):
  * ambiguity keeps the unmapped case: a position mapped by one optimal
    alignment and absent from another is ambiguous, not exact
  * if the number of optimal alignments exceeds the cap we say so and return
    `unresolved`; we never claim "checked" after looking at the first N
  * candidate chain is scored by real residue identity, not alignment length
  * label_asym_id and auth_asym_id are both stored and never conflated
  * exactly one NMR model is used, and it is recorded
  * two reference positions may not claim the same structure residue
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V"}
MAX_ALIGNMENTS = 64
BACKBONE = {"N", "CA", "C", "O"}


def _first(d, key):
    v = d.get(key, [])
    return v if isinstance(v, list) else [v]


def load_polymer(cif: Path, model_num: str | None = None):
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    d = MMCIF2Dict(str(cif))
    asym = _first(d, "_pdbx_poly_seq_scheme.asym_id")
    if not asym:
        return {}, {}, "metadata_incomplete"

    seq_ids = _first(d, "_pdbx_poly_seq_scheme.seq_id")
    mons = _first(d, "_pdbx_poly_seq_scheme.mon_id")
    pdb_nums = _first(d, "_pdbx_poly_seq_scheme.pdb_seq_num")
    ins = _first(d, "_pdbx_poly_seq_scheme.pdb_ins_code")

    la = _first(d, "_atom_site.label_asym_id")
    ac = _first(d, "_atom_site.auth_asym_id")
    ls = _first(d, "_atom_site.label_seq_id")
    atom = _first(d, "_atom_site.label_atom_id")
    auth_seq = _first(d, "_atom_site.auth_seq_id")
    ins_atom = _first(d, "_atom_site.pdbx_PDB_ins_code")
    model = _first(d, "_atom_site.pdbx_PDB_model_num")
    bfac = _first(d, "_atom_site.B_iso_or_equiv")

    models = sorted({str(m) for m in model}) if model else ["1"]
    use_model = str(model_num) if model_num else models[0]

    present: dict[tuple[str, int], set] = defaultdict(set)
    bf: dict[tuple[str, int], float] = {}
    auth_of: dict[tuple[str, int], tuple] = {}
    for a, s, at, mdl, b, asq, ic, achain in zip(la, ls, atom, model, bfac,
                                                   auth_seq, ins_atom, ac):
        if str(mdl) != use_model or not str(s).isdigit():
            continue
        k = (a, int(s))
        present[k].add(at)
        if at == "CA":
            try:
                bf[k] = float(b)
            except (TypeError, ValueError):
                pass
        auth_of[k] = (achain, asq, "" if ic in ("?", ".") else ic)

    chains: dict[str, dict] = defaultdict(lambda: {"rows": []})
    for a, sid, mon, num, code in zip(asym, seq_ids, mons, pdb_nums, ins):
        chains[a]["rows"].append({"seq_id": int(sid), "mon": mon, "pdb_seq_num": num,
                                  "scheme_ins": "" if code in ("?", ".") else code})
    for a, c in chains.items():
        c["rows"].sort(key=lambda r: r["seq_id"])
        c["poly"] = "".join(AA3.get(r["mon"], "X") for r in c["rows"])
        c["present"] = {r["seq_id"]: present.get((a, r["seq_id"]), set())
                        for r in c["rows"]}
        c["bf"] = {s: v for (aa, s), v in bf.items() if aa == a}
        c["auth"] = {s: v for (aa, s), v in auth_of.items() if aa == a}
    return dict(chains), {"model_num": use_model, "models": models}, "ok"


def _all_maps(ref: str, poly: str):
    from Bio.Align import PairwiseAligner

    al = PairwiseAligner()
    al.mode = "global"
    al.match_score, al.mismatch_score = 2, -2
    al.open_gap_score, al.extend_gap_score = -10, -0.5
    alignments = al.align(ref, poly)
    try:
        total = len(alignments)
    except OverflowError:
        total = 10 ** 9
    maps, idents = [], []
    for k in range(min(total, MAX_ALIGNMENTS)):
        a = alignments[k]
        m, ident = {}, 0
        for rblk, pblk in zip(a.aligned[0], a.aligned[1]):
            for r, p in zip(range(rblk[0], rblk[1]), range(pblk[0], pblk[1])):
                m[r + 1] = p + 1
                ident += ref[r] == poly[p]
        maps.append(m)
        idents.append(ident)
    return maps, idents, total


def map_reference(cif: Path, ref_seq: str, chain_id: str | None,
                  target_positions: set[int] | None = None,
                  model_num: str | None = None):
    chains, meta, status = load_polymer(cif, model_num)
    if status != "ok":
        return pd.DataFrame(), {"top_status": "unresolved", "reason": status}

    if chain_id and chain_id not in chains:
        # the caller may name the author chain; resolve it to the label chain
        resolved = {auth: lab for lab, c in chains.items()
                    for auth in {v[0] for v in c["auth"].values()}}
        if chain_id in resolved:
            chain_id = resolved[chain_id]
        else:
            return pd.DataFrame(), {"top_status": "unresolved",
                                    "reason": f"chain {chain_id} absent "
                                              f"(available {sorted(chains)})"}
    cand = [chain_id] if chain_id else sorted(chains)

    best = None
    for cid in cand:
        maps, idents, total = _all_maps(ref_seq, chains[cid]["poly"])
        if not maps:
            continue
        ident = idents[0] / max(1, len(ref_seq))
        if best is None or ident > best[0]:
            best = (ident, cid, maps, total)
    if best is None:
        return pd.DataFrame(), {"top_status": "unresolved", "reason": "no alignment"}

    ident, cid, maps, total = best
    c = chains[cid]
    truncated = total > len(maps)
    rows, n_amb = [], 0

    for pos in range(1, len(ref_seq) + 1):
        targets = {m.get(pos) for m in maps}       # None = absent from that alignment
        polymer = ""
        if targets == {None}:
            st = "outside_fragment"
        elif len(targets) > 1:
            st = "ambiguous_alignment"
            polymer = ";".join("" if t is None else str(t) for t in
                               sorted(targets, key=lambda x: (x is None, x)))
            n_amb += 1
        else:
            p = int(next(iter(targets)))
            polymer = str(p)
            r = c["rows"][p - 1]
            aa = AA3.get(r["mon"], "X")
            if aa != ref_seq[pos - 1]:
                st = "residue_mismatch"
            elif not (BACKBONE <= c["present"].get(p, set())):
                st = "missing_coordinates"
            else:
                st = "mapped_exact"

        r_now = c["rows"][int(polymer) - 1] if polymer.isdigit() else None
        rows.append({
            "reference_position1": pos, "reference_aa": ref_seq[pos - 1],
            "label_asym_id": cid,
            "auth_asym_id": (c["auth"].get(int(polymer), ("", "", ""))[0]
                             if polymer.isdigit() else ""),
            "polymer_position1": polymer,
            "auth_residue_number": (c["auth"].get(int(polymer), ("", "", ""))[1]
                                    if polymer.isdigit() else ""),
            "insertion_code": (c["auth"].get(int(polymer), ("", "", ""))[2]
                               if polymer.isdigit() else ""),
            "structure_aa": AA3.get(r_now["mon"], "X") if r_now else "",
            "has_ca": bool(r_now and "CA" in c["present"].get(int(polymer), set())),
            "backbone_complete": bool(r_now and BACKBONE <= c["present"].get(int(polymer), set())),
            "bfactor": c["bf"].get(int(polymer)) if polymer.isdigit() else None,
            "mpnn_tensor_index0": "",
            "mapping_status": st,
        })

    df = pd.DataFrame(rows)
    valid = df[df.mapping_status == "mapped_exact"]
    dup = int(valid.polymer_position1.duplicated().sum())
    if dup:
        df.loc[df.mapping_status == "mapped_exact", "mapping_status"] = "ambiguous_alignment"

    tgt = target_positions or set(range(1, len(ref_seq) + 1))
    ok = int(df[df.reference_position1.isin(tgt) &
                (df.mapping_status == "mapped_exact")].shape[0])
    if truncated:
        top = "unresolved"
    elif ok == len(tgt) and tgt:
        top = "fully_mapped"
    elif ok:
        top = "partially_mapped"
    else:
        top = "no_valid_target"
    info = {"top_status": top, "label_asym_id": cid, "model_num": meta["model_num"],
            "target_total": len(tgt), "target_mapped": ok,
            "ambiguous_positions": n_amb, "duplicate_targets": dup,
            "identity": round(ident, 4),
            "optimal_alignments": total if not truncated else f">{len(maps)}",
            "alignment_check_complete": not truncated,
            "reason": "alignment enumeration truncated" if truncated else ""}
    return df, info
