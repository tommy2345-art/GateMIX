"""
schema.py — the master table contract.

One row = **one experimental measurement in one direction**.  Three concepts
that the legacy pipeline conflated are kept apart here:

    protein  <-- canonical_protein_id
    mutation <-- mutation_id      (direction-free: always written WT>MT forward)
    record   <-- sample_id        (one measured value, one direction)

Every downstream join must use ``sample_id`` for records and ``mutation_id``
only for attaching reusable features.

Validity is tracked **per modality**, never as one global status
---------------------------------------------------------------
A record whose 3-D structure is missing is still a perfectly good sequence
training example.  Collapsing everything into one ``feature_status`` and
dropping anything that is not ``ok`` would silently shrink 4900 back to 4820
or fewer.  Instead each modality carries a tri-state flag:

    True   verified usable
    False  verified unusable (and why is in feature_flags)
    NA     not yet verified  <-- the honest state before stages 2/3

``admissible()`` turns those flags into a boolean mask per model family.
"""
from __future__ import annotations

import pandas as pd

MASTER_COLUMNS: list[tuple[str, str, str]] = [
    # name,                   dtype,   meaning
    ("sample_id",             "str",   "stable record id, <dataset>:<row in source file>"),
    ("dataset",               "str",   "S2450 | S669"),
    ("source_file",           "str",   "which legacy file this row came from"),
    ("source_row",            "int",   "0-based row index in that file"),
    ("direction",             "str",   "Forward | Reverse"),
    ("mutation_id",           "str",   "direction-free mutation identity, <prot>_<WT><POS><MT>"),
    ("pair_id",               "str",   "id shared by the two directions of one mutation"),
    ("raw_protein_id",        "str",   "PDB column exactly as stored"),
    ("canonical_protein_id",  "str",   "raw id with any mutation suffix stripped"),
    ("wt_aa",                 "str",   "source residue of THIS record"),
    ("mut_aa",                "str",   "target residue of THIS record"),
    ("sequence_position",     "int",   "1-based position in the reference sequence"),
    ("ddg",                   "float", "experimental label, signed for this direction"),
    ("legacy_fold",           "Int64", "Strict_Fold as shipped (S669: NA)"),
    ("cvfold",                "Int64", "CVFOLD as shipped"),
    ("verified_fold",         "Int64", "re-derived fold; NA until stage 2"),
    ("fold_source",           "str",   "legacy | verified"),
    # ---- sequence identity: historical vs verified are different claims ----
    ("source_hash_legacy",    "str",   "md5 as shipped, re-ordered to true direction"),
    ("target_hash_legacy",    "str",   "md5 as shipped, re-ordered to true direction"),
    ("source_hash_verified",  "str",   "md5 of the verified reference sequence; stage 2"),
    ("target_hash_verified",  "str",   "md5 of the verified mutant sequence; stage 2"),
    # ---- features ----
    ("llr_legacy",            "float", "Delta_LogP_3D as shipped, per record"),
    ("llr_source",            "str",   "which file supplied llr_legacy"),
    ("rsa",                   "float", "relative solvent accessibility"),
    ("ss_type",               "str",   "H | E | C"),
    ("plddt",                 "float", "0-100, AlphaFold-style confidence"),
    ("delta_volume",          "float", "V(mut) - V(wt), A^3"),
    ("delta_hydropathy",      "float", "H(mut) - H(wt), KD units"),
    # ---- per-modality validity (boolean, NA = not yet verified) ----
    ("label_valid",           "boolean", "experimental DDG usable"),
    ("sequence_valid",        "boolean", "reference sequence + mutation site verified"),
    ("esm_valid",             "boolean", "ESM-2 embedding generated and checked"),
    ("structure_valid",       "boolean", "3-D structure and residue mapping verified"),
    ("llr_valid",             "boolean", "LLR is a real measurement, not a placeholder"),
    ("rsa_valid",             "boolean", "RSA is a measurement, not an imputed value"),
    ("ss_valid",              "boolean", "secondary structure from a real DSSP run"),
    ("plddt_valid",           "boolean", "pLDDT from a real AlphaFold prediction"),
    # ---- bookkeeping ----
    ("feature_flags",         "str",   "semicolon-separated advisories"),
    ("structure_id",          "str",   "structure file id; stage 3"),
    ("structure_residue_id",  "str",   "exact residue coordinate; stage 3"),
]

MASTER_NAMES = [c[0] for c in MASTER_COLUMNS]
VALIDITY_COLUMNS = ["label_valid", "sequence_valid", "esm_valid", "structure_valid",
                    "llr_valid", "rsa_valid", "ss_valid", "plddt_valid"]

PAIR_COLUMNS = [
    "mutation_id", "pair_id", "dataset",
    "forward_sample_id", "reverse_sample_id",
    "wt_aa", "mut_aa", "sequence_position", "canonical_protein_id",
    "ddg_forward", "ddg_reverse", "ddg_sum",
    "legacy_fold", "cvfold",
    "delta_volume_forward", "delta_hydropathy_forward",
    "delta_volume_reverse", "delta_hydropathy_reverse",
    "has_legacy_hash", "llr_forward", "llr_reverse",
]

SPLIT_COLUMNS = ["sample_id", "dataset", "mutation_id", "direction", "legacy_fold", "cvfold"]

VALIDITY_LEGEND = {
    "label_valid":     "DDG came from this record's own source row",
    "sequence_valid":  "reference sequence exists and wt_aa matches at sequence_position",
    "esm_valid":       "an ESM-2 tensor exists for this record and passed sanity checks",
    "structure_valid": "structure resolved and the mutated residue maps to a real coordinate",
    "llr_valid":       "LLR is finite and non-zero (0 and NaN are placeholders, not physics)",
    "rsa_valid":       "RSA is a measured value, not an imputed column mean",
    "ss_valid":        "secondary structure came from a real DSSP run",
    "plddt_valid":     "pLDDT came from a real AlphaFold prediction, not a fill value",
}

# Admission rules: which modalities a given model family actually needs.
#
# Two different research questions need two different denominators:
#   * "how good is the model on samples that have every structure feature?"
#     -> structure_complete, small and clean subset
#   * "how good is Gate-MIX on everything it can legitimately see?"
#     -> gatemix, keeps records whose structure features are missing, because
#        the model consumes them through an explicit modality mask.
# Reporting both is fine; conflating them is not.
ADMISSION = {
    "sequence_only":      ["label_valid", "sequence_valid"],
    "esm":                ["label_valid", "sequence_valid", "esm_valid"],
    "llr_only":           ["label_valid", "sequence_valid", "llr_valid"],
    "structure_complete": ["label_valid", "sequence_valid", "structure_valid",
                           "llr_valid", "rsa_valid", "ss_valid", "plddt_valid"],
    "gatemix":            ["label_valid", "sequence_valid", "esm_valid"],
}


def admissible(df: pd.DataFrame, family: str) -> pd.Series:
    """Boolean mask of rows that may enter a model of the given family.

    NA is treated as **not** admissible: a modality that has not been verified
    cannot be claimed as present.  The transparency win is that the count is
    reported per modality, so shrinkage is always visible and explained.
    """
    if family not in ADMISSION:
        raise KeyError(f"unknown model family {family!r}; known: {sorted(ADMISSION)}")
    mask = pd.Series(True, index=df.index)
    for col in ADMISSION[family]:
        v = df[col].astype("boolean")
        mask &= v.fillna(False).astype(bool)
    return mask
