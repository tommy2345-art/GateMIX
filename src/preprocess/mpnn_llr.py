#!/usr/bin/env python3
"""
mpnn_llr.py — first real ProteinMPNN conditional probabilities.

The 20-tuple return of `tied_featurize` is unpacked in the order documented for
the legacy utils that ship with this project:
    0 X_out 1 S 2 mask 3 lengths 4 chain_M 5 chain_encoding_all 6 letter_list_list
    7 visible_list_list 8 masked_list_list 9 masked_chain_length_list_list
    10 chain_M_pos 11 omit_AA_mask 12 residue_idx 13 dihedral_mask
    14 tied_pos_list_of_lists_list 15 pssm_coef_all 16 pssm_bias_all
    17 pssm_log_odds_all 18 bias_by_res_all 19 tied_beta

The target tensor index is taken from the parsed sequence, never from
`reference_position1 - 1`.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "legacy" / "original_scripts"))

WEIGHTS = REPO / "checkpoints" / "mpnn" / "v_48_020.pt"
PREP = REPO / "data" / "structures" / "prepared"
MAPS = REPO / "data" / "structures" / "residue_mappings"
RES = REPO / "results"
CHAIN = "A"
ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
PLAN = {"AFDB_P00644": 4, "AFDB_P02417": 3, "RCSB_1ARR": 3}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_model():
    import protein_mpnn_utils as U
    ck = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    model = U.ProteinMPNN(ca_only=False, num_letters=21, node_features=128,
                          edge_features=128, hidden_dim=128, num_encoder_layers=3,
                          num_decoder_layers=3, augment_eps=0.0,
                          k_neighbors=int(ck.get("num_edges", 48)), dropout=0.0)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to("cuda"), ck, U


def run_site(model, U, prepared: Path, ppos: int, wt_aa: str, mut_aa: str) -> dict:
    batch = U.parse_PDB(str(prepared), [CHAIN])
    name = batch[0]["name"]
    out = U.tied_featurize(batch=batch, device="cuda",
                           chain_dict={name: [[CHAIN], []]}, ca_only=False)
    assert len(out) == 20, f"tied_featurize returned {len(out)} values"
    (X, S, mask, _lengths, chain_M, chain_encoding_all, _ll, _vl, _ml, _mcl,
     _cmp, _omit, residue_idx, _dh, _tp, _pc, _pb, _plo, _bbr, _tb) = out

    B, L = S.shape
    for t, nm in ((mask, "mask"), (chain_M, "chain_M"),
                  (residue_idx, "residue_idx"),
                  (chain_encoding_all, "chain_encoding_all")):
        assert isinstance(t, torch.Tensor), f"{nm} is {type(t)}"
        assert tuple(t.shape) == (B, L), f"{nm} shape {tuple(t.shape)}"
    assert X.ndim == 4 and tuple(X.shape[-2:]) == (4, 3), f"X {tuple(X.shape)}"

    seq = "".join(ALPHABET[int(i)] for i in S[0].tolist())
    # the prepared chain is the full polymer in order, so the tensor index is the
    # polymer position; searching by residue letter would hit the first occurrence
    idx = ppos - 1
    assert 0 <= idx < len(seq), f"index {idx} outside parsed length {len(seq)}"
    assert seq[idx] == wt_aa, f"residue {idx} is {seq[idx]}, expected {wt_aa}"
    assert int(mask[0, idx]) == 1, "target not modelled"

    target = torch.zeros_like(chain_M)
    target[0, idx] = 1.0
    randn = torch.linspace(0.5, 1.5, L, device=X.device).unsqueeze(0)
    order = torch.argsort((target + 0.0001) * randn.abs(), dim=-1)
    assert int(order[0, -1]) == idx, "target is not decoded last"

    with torch.inference_mode():
        lp = model.conditional_probs(X=X, S=S, mask=mask, chain_M=target,
                                     residue_idx=residue_idx,
                                     chain_encoding_all=chain_encoding_all,
                                     randn=randn, backbone_only=False)
        lp2 = model.conditional_probs(X=X, S=S, mask=mask, chain_M=target,
                                      residue_idx=residue_idx,
                                      chain_encoding_all=chain_encoding_all,
                                      randn=randn, backbone_only=False)
    lp_t = lp[0, idx]
    assert torch.isfinite(lp_t).all()
    lse = float(torch.logsumexp(lp_t, dim=-1))

    S2 = S.clone()
    S2[0, idx] = (int(S[0, idx]) + 1) % 20
    with torch.inference_mode():
        lp_self = model.conditional_probs(X=X, S=S2, mask=mask, chain_M=target,
                                          residue_idx=residue_idx,
                                          chain_encoding_all=chain_encoding_all,
                                          randn=randn, backbone_only=False)[0, idx]

    v = lp_t.float().cpu().numpy().astype("float64")
    wt_i, mt_i = ALPHABET.index(wt_aa), ALPHABET.index(mut_aa)
    llr_f = float(v[mt_i] - v[wt_i])
    return {
        "tensor_index": idx, "parsed_len": int(L), "logsumexp": lse,
        "repeat_max_abs": float((lp_t - lp2[0, idx]).abs().max()),
        "self_conditioning_max_abs": float((lp_self - lp_t).abs().max()),
        "llr_forward": llr_f, "llr_reverse": -llr_f,
        "logprob_wt": float(v[wt_i]), "logprob_mt": float(v[mt_i]),
        "logprobs": {ALPHABET[i]: round(float(v[i]), 6) for i in range(21)},
    }


def main() -> int:
    model, ck, U = load_model()
    print(f"utils: {U.__file__}")
    print(f"utils sha256: {sha(Path(U.__file__))}")

    master = pd.concat([pd.read_csv(REPO / "data/processed/s2450_sequence_verified.tsv", sep="\t"),
                        pd.read_csv(REPO / "data/processed/s669_sequence_verified.tsv", sep="\t")])
    master = master[~master.direction.astype(str).str.lower().str.startswith("rev")]

    picks = []
    for key, n in PLAN.items():
        m = pd.read_csv(MAPS / f"{key}.tsv", sep="\t")
        ok = m[(m.mapping_status == "mapped_exact") & (m.backbone_complete)]
        rid = ok.reference_sequence_id.iloc[0]
        ds, acc = rid.split(":", 1)
        # real experimental substitutions only; the initiator Met is not a mutation site
        exp = master[(master.dataset == ds)
                     & (master.canonical_protein_id.astype(str) == acc)
                     & (master.sequence_position > 1)]
        exp = exp[["sequence_position", "wt_aa", "mut_aa", "mutation_id"]].drop_duplicates()
        j = ok.merge(exp, left_on="reference_position1", right_on="sequence_position",
                     how="inner", validate="one_to_many")
        j = j.sort_values("reference_position1").drop_duplicates("reference_position1")
        step = max(1, len(j) // n)
        for _, r in j.iloc[::step].head(n).iterrows():
            picks.append({"structure_key": key,
                          "prepared": PREP / f"{key}_model1_monomer_{CHAIN}.pdb",
                          "ref_id": r.reference_sequence_id,
                          "pos": int(r.reference_position1),
                          "ppos": int(r.polymer_position1),
                          "wt": str(r.wt_aa), "mut": str(r.mut_aa),
                          "mutation_id": str(r.mutation_id)})

    rows, controls = [], {}
    for i, s in enumerate(picks):
        mut = s["mut"]
        try:
            r = run_site(model, U, s["prepared"], s["ppos"], s["wt"], mut)
        except Exception as e:                       # noqa: BLE001
            print(f"  [{i+1}] {s['structure_key']} p{s['pos']} FAILED: {e}")
            controls[f"{s['structure_key']}:{s['pos']}"] = {"error": str(e)[:300]}
            continue
        rows.append({"structure_key": s["structure_key"],
                     "reference_sequence_id": s["ref_id"],
                     "reference_position1": s["pos"],
                     "tensor_index": r["tensor_index"],
                     "wt_aa": s["wt"], "mut_aa": mut,
                     "mutation_id": s["mutation_id"],
                     "llr_forward": round(r["llr_forward"], 6),
                     "llr_reverse": round(r["llr_reverse"], 6),
                     "logsumexp": r["logsumexp"],
                     "repeat_max_abs": r["repeat_max_abs"],
                     "self_conditioning_max_abs": r["self_conditioning_max_abs"],
                     "logprobs_json": json.dumps(r["logprobs"])})
        controls[f"{s['structure_key']}:{s['pos']}"] = {
            k: r[k] for k in ("tensor_index", "logsumexp", "repeat_max_abs",
                              "self_conditioning_max_abs")}
        print(f"  [{i+1}/{len(picks)}] {s['structure_key']} p{s['pos']} {s['wt']}->{mut} "
              f"idx={r['tensor_index']} lse={r['logsumexp']:.2e} "
              f"LLR={r['llr_forward']:+.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(RES / "stage3b_mpnn_log_probs.tsv", sep="\t", index=False)
    (RES / "stage3b_mpnn_controls.json").write_text(json.dumps({
        "utils_path": str(U.__file__),
        "utils_sha256": sha(Path(U.__file__)),
        "weights_sha256": sha(WEIGHTS),
        "checkpoint_num_edges": ck.get("num_edges"),
        "augment_eps": 0.0, "backbone_only": False,
        "n_sites": len(df),
        "max_abs_logsumexp": float(df.logsumexp.abs().max()) if len(df) else None,
        "max_repeat_diff": float(df.repeat_max_abs.max()) if len(df) else None,
        "max_self_conditioning": (float(df.self_conditioning_max_abs.max())
                                  if len(df) else None),
        "per_site": controls,
    }, indent=2), encoding="utf-8")
    if not len(df):
        print("NO SITES COMPUTED")
        return 2
    print(f"\nsites {len(df)}  max|lse|={df.logsumexp.abs().max():.2e}  "
          f"repeat={df.repeat_max_abs.max():.2e}  "
          f"selfcond={df.self_conditioning_max_abs.max():.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
