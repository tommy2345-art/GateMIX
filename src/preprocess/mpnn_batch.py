#!/usr/bin/env python3
"""
mpnn_llr.py — batched ProteinMPNN conditional probabilities (stage 3B).

Index resolution no longer assumes `polymer_position1 - 1`.  For every target we
take the N/CA/C/O coordinates of that residue **from the prepared PDB**, using the
author chain / residue number / insertion code recorded by the mapper, and then
locate the unique tensor position whose four backbone atoms match.  An index is
only accepted when the match is unique, the residue identity agrees, and the
position is modelled.

Three output layers:
    mpnn_site_log_probs.tsv     structure config x site  (raw 21-dim log-probs)
    mpnn_mutation_llr.tsv       site x WT x MT
    prepared_residue_mapping.tsv  original -> prepared identity, with tensor index
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "legacy" / "original_scripts"))

WEIGHTS = REPO / "checkpoints" / "mpnn" / "v_48_020.pt"
PREP = REPO / "data" / "structures" / "prepared"
MAPS = REPO / "data" / "structures" / "residue_mappings"
ST = REPO / "data" / "structures"
RES = REPO / "results"
ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
TOL = 1e-3
SITES = {"AFDB_P00644": 129, "AFDB_P02417": 57, "RCSB_1ARR": 16}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_model():
    import protein_mpnn_utils as U
    ck = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    m = U.ProteinMPNN(ca_only=False, num_letters=21, node_features=128,
                      edge_features=128, hidden_dim=128, num_encoder_layers=3,
                      num_decoder_layers=3, augment_eps=0.0,
                      k_neighbors=int(ck.get("num_edges", 48)), dropout=0.0)
    m.load_state_dict(ck["model_state_dict"])
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m.to("cuda"), ck, U


def featurize(U, prepared: Path, chain: str):
    batch = U.parse_PDB(str(prepared), [chain])
    name = batch[0]["name"]
    out = U.tied_featurize(batch=batch, device="cuda",
                           chain_dict={name: [[chain], []]}, ca_only=False)
    assert len(out) == 20, f"tied_featurize returned {len(out)}"
    (X, S, mask, _ln, chain_M, chain_enc, _a, _b, _c, _d,
     _cmp, _omit, residue_idx, _dh, _tp, _pc, _pb, _plo, _bbr, _tb) = out
    return {"X": X, "S": S, "mask": mask, "chain_M": chain_M,
            "chain_enc": chain_enc, "residue_idx": residue_idx}


def prepared_coords(pdb: Path):
    """(chain, resnum, icode) -> 4x3 backbone array, straight from the file."""
    from Bio.PDB import PDBParser
    s = PDBParser(QUIET=True).get_structure("p", str(pdb))
    m = next(iter(s))
    out = {}
    for ch in m:
        for res in ch:
            if res.id[0] != " ":
                continue
            if not all(a in res for a in ("N", "CA", "C", "O")):
                continue
            out[(ch.id, int(res.id[1]), str(res.id[2]).strip())] = np.array(
                [res["N"].coord, res["CA"].coord, res["C"].coord, res["O"].coord])
    return out


def resolve_index(t, xyz: np.ndarray):
    """Unique tensor index whose backbone matches the prepared coordinates."""
    X = t["X"][0].detach().float().cpu().numpy()          # [L,4,3]
    err = np.abs(X - xyz[None, :, :]).max(axis=(1, 2))
    cand = np.where((err <= TOL) & (t["mask"][0].cpu().numpy() == 1))[0]
    if len(cand) != 1:
        return None, float(err.min()), int(len(cand))
    return int(cand[0]), float(err[cand[0]]), 1


def site_lp(model, t, idx: int, seed_randn=None):
    L = t["S"].shape[1]
    target = torch.zeros_like(t["chain_M"])
    target[0, idx] = 1.0
    randn = (torch.linspace(0.5, 1.5, L, device=t["X"].device).unsqueeze(0)
             if seed_randn is None else seed_randn)
    order = torch.argsort((target + 1e-4) * randn.abs(), dim=-1)
    assert int(order[0, -1]) == idx, "target decoded last"
    with torch.inference_mode():
        lp = model.conditional_probs(X=t["X"], S=t["S"], mask=t["mask"],
                                     chain_M=target, residue_idx=t["residue_idx"],
                                     chain_encoding_all=t["chain_enc"],
                                     randn=randn, backbone_only=False)
    return lp[0, idx].float().cpu().numpy().astype("float64")


def main() -> int:
    model, ck, U = load_model()
    master = pd.concat([pd.read_csv(REPO / "data/processed/s2450_sequence_verified.tsv", sep="\t"),
                        pd.read_csv(REPO / "data/processed/s669_sequence_verified.tsv", sep="\t")])
    master = master[~master.direction.astype(str).str.lower().str.startswith("rev")]

    site_rows, llr_rows, prep_rows, failures = [], [], [], []
    controls = {}
    n_done = 0

    for key in SITES:
        m = pd.read_csv(MAPS / f"{key}.tsv", sep="\t")
        ok = m[(m.mapping_status == "mapped_exact") & (m.backbone_complete)].copy()
        rid = ok.reference_sequence_id.iloc[0]
        ds, acc = rid.split(":", 1)
        prep_pdb = PREP / f"{key}_model1_monomer_A.pdb"
        chain = str(ok.label_asym_id.iloc[0])

        t = featurize(U, prep_pdb, chain)
        coords = prepared_coords(prep_pdb)
        seq = "".join(ALPHABET[int(i)] for i in t["S"][0].tolist())

        exp = master[(master.dataset == ds)
                     & (master.canonical_protein_id.astype(str) == acc)]
        exp = exp[["sequence_position", "wt_aa", "mut_aa", "mutation_id", "pair_id"]] \
            .drop_duplicates()

        for _, r in ok.iterrows():
            pos = int(r.reference_position1)
            ck_key = (chain, int(r.auth_residue_number) if pd.notna(r.auth_residue_number) else -1,
                      "" if pd.isna(r.insertion_code) else str(r.insertion_code))
            xyz = coords.get(ck_key)
            if xyz is None:
                failures.append({"structure_key": key, "position": pos,
                                 "reason": "no_backbone_in_prepared"})
                continue
            idx, cerr, ncan = resolve_index(t, xyz)
            if idx is None:
                failures.append({"structure_key": key, "position": pos,
                                 "reason": f"coordinate_match_candidates={ncan}",
                                 "min_error": cerr})
                continue
            if seq[idx] != r.reference_aa:
                failures.append({"structure_key": key, "position": pos,
                                 "reason": f"aa_mismatch {seq[idx]}!={r.reference_aa}"})
                continue

            lp = site_lp(model, t, idx)
            lse = float(np.log(np.exp(lp).sum()))
            if not (abs(lse) <= 1e-5):
                failures.append({"structure_key": key, "position": pos,
                                 "reason": f"logsumexp {lse}"})
                continue
            n_done += 1
            site_rows.append({
                "structure_key": key, "reference_sequence_id": rid,
                "reference_position1": pos,
                "reference_aa": r.reference_aa,
                "prepared_chain_id": chain,
                "prepared_residue_number": ck_key[1],
                "prepared_insertion_code": ck_key[2],
                "mpnn_tensor_index0": idx,
                "coordinate_max_error": cerr,
                "logsumexp": lse,
                "logprobs": " ".join(f"{v:.6f}" for v in lp),
            })
            prep_rows.append({"reference_sequence_id": rid, "reference_position1": pos,
                              "prepared_chain_id": chain,
                              "prepared_residue_number": ck_key[1],
                              "prepared_insertion_code": ck_key[2],
                              "mpnn_tensor_index0": idx,
                              "mpnn_index_valid": True,
                              "coordinate_max_error": cerr,
                              "prepared_sha256": sha(prep_pdb)})

            # every real substitution at this site shares one distribution
            sub = exp[exp.sequence_position == pos]
            for _, e in sub.iterrows():
                wi, mi = ALPHABET.index(str(e.wt_aa)), ALPHABET.index(str(e.mut_aa))
                llr_rows.append({
                    "structure_key": key, "reference_sequence_id": rid,
                    "reference_position1": pos, "mutation_id": e.mutation_id,
                    "pair_id": e.pair_id, "wt_aa": e.wt_aa, "mut_aa": e.mut_aa,
                    "mpnn_tensor_index0": idx,
                    "llr_forward": float(lp[mi] - lp[wi]),
                    "llr_reverse": float(-(lp[mi] - lp[wi])),
                })

            if n_done <= 10:
                lp2 = site_lp(model, t, idx)
                S2 = t["S"].clone()
                S2[0, idx] = (int(t["S"][0, idx]) + 1) % 20
                target = torch.zeros_like(t["chain_M"])
                target[0, idx] = 1.0
                randn = torch.linspace(0.5, 1.5, t["S"].shape[1],
                                       device=t["X"].device).unsqueeze(0)
                with torch.inference_mode():
                    lps = model.conditional_probs(
                        X=t["X"], S=S2, mask=t["mask"], chain_M=target,
                        residue_idx=t["residue_idx"], chain_encoding_all=t["chain_enc"],
                        randn=randn, backbone_only=False)[0, idx].float().cpu().numpy()
                controls[f"{key}:{pos}"] = {
                    "repeat_max_abs": float(np.abs(lp2 - lp).max()),
                    "self_conditioning_max_abs": float(np.abs(lps - lp).max()),
                }

        print(f"  {key}: {sum(1 for s in site_rows if s['structure_key']==key)}/{SITES[key]}")

    pd.DataFrame(site_rows).to_csv(RES / "mpnn_site_log_probs.tsv", sep="\t", index=False)
    pd.DataFrame(llr_rows).to_csv(RES / "mpnn_mutation_llr.tsv", sep="\t", index=False)
    pd.DataFrame(prep_rows).to_csv(ST / "prepared_residue_mapping.tsv", sep="\t", index=False)
    if failures:
        pd.DataFrame(failures).to_csv(RES / "stage3b_mpnn_failures.tsv", sep="\t", index=False)

    expected = sum(SITES.values())
    ok_all = n_done == expected
    (RES / "stage3b_mpnn_controls.json").write_text(json.dumps({
        "utils_sha256": sha(Path(U.__file__)),
        "weights_sha256": sha(WEIGHTS),
        "tolerance_angstrom": TOL,
        "expected_sites": expected, "resolved_sites": n_done,
        "failures": len(failures),
        "mutations": len(llr_rows),
        "max_repeat": max((v["repeat_max_abs"] for v in controls.values()), default=None),
        "max_self_conditioning": max((v["self_conditioning_max_abs"]
                                      for v in controls.values()), default=None),
        "all_sites_resolved": ok_all,
        "per_site_controls": controls,
    }, indent=2), encoding="utf-8")
    print(f"\nresolved {n_done}/{expected} sites, {len(llr_rows)} mutation LLRs, "
          f"{len(failures)} failures")
    return 0 if ok_all else 3


if __name__ == "__main__":
    raise SystemExit(main())
