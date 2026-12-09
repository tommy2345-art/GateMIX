"""
aa_constants.py — amino-acid volume and hydropathy tables.

PROVENANCE
----------
These values ARE recovered from the historical code.  They live in

    legacy/original_scripts/loose_desktop/e40713d7-dcdd-4638-9d4a-0e2a2623f18e.py
        lines 46-61:  AA_VOLUME, AA_HYDRO
    legacy/original_scripts/loose_desktop/e83edf32-06b7-43b2-ab0f-7d1b39b4a4a5.py
        same two dictionaries

and have been compared **element by element** against this module by
``tools/compare_aa_constants.py``: all 20 + 20 entries match exactly in both
files.  Re-run that tool (exit code 0) before trusting a new copy.

The numbers happen to be the standard published tables:

  * residue volume, Å³        Zamyatnin (1972), Prog. Biophys. Mol. Biol. 24:107
  * hydropathy index          Kyte & Doolittle (1982), J. Mol. Biol. 157:105

What this does NOT prove
------------------------
That the *final paper model* (Gate-MIX, 8-dim gated fusion) used these same
values.  The recovered dictionaries come from the earlier dual-stream line.
The paper's feature description is consistent with them, but no surviving file
ties the two together.  Treat the provenance as "matches the historical
dual-stream implementation", not as "verified for the paper model".

``CONSTANTS_VERSION`` fingerprints the two dicts so every derived artefact
records which table built it.
"""
from __future__ import annotations

import hashlib

# residue volume in Å³ (Zamyatnin 1972)
VOLUME: dict[str, float] = {
    "A": 88.6,  "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
    "Q": 143.8, "E": 138.4, "G": 60.1,  "H": 153.2, "I": 166.7,
    "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
    "S": 89.0,  "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}

# hydropathy index (Kyte & Doolittle 1982), higher = more hydrophobic
HYDROPATHY: dict[str, float] = {
    "A": 1.8,  "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8,  "K": -3.9, "M": 1.9,  "F": 2.8,  "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

AMINO_ACIDS = tuple(sorted(VOLUME))


def _version() -> str:
    """Fingerprint of the two tables, so artefacts can record which table built them."""
    payload = repr((VOLUME, HYDROPATHY)).encode()
    return hashlib.sha256(payload).hexdigest()[:12]


CONSTANTS_VERSION = _version()


def delta_volume(wt: str, mt: str) -> float:
    """V(mt) - V(wt), in Å³.

    IEEE-754 subtraction is exactly antisymmetric: ``a - b == -(b - a)`` for
    finite operands, so the reverse mutation is guaranteed to give the exact
    negative without any rounding asymmetry.
    """
    return VOLUME[mt] - VOLUME[wt]


def delta_hydropathy(wt: str, mt: str) -> float:
    """H(mt) - H(wt), in Kyte-Doolittle units. Exactly antisymmetric."""
    return HYDROPATHY[mt] - HYDROPATHY[wt]


def unknown_residues(values) -> set[str]:
    """Return any residue codes not present in the tables (should be empty)."""
    return {v for v in values if v not in VOLUME}
