"""
io_legacy.py — encoding-agnostic access to the legacy TSVs.

The eight surviving tables are a mix of UTF-8 and UTF-16-LE with BOM.  Every
reader in this project goes through :func:`read_table` so that no script ever
has to guess an encoding again.

Nothing here writes to ``legacy/``.  Reads only.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
LEGACY = REPO / "legacy"

TABLES = {
    # name                       relative path
    "s2450_strict":      "original_tables/S2450_5Fold_Strict.tsv",
    "s2450_more":        "original_tables/S2450_5Fold_Strict_more.tsv",
    "s2450_features":    "original_tables/S2450_5Fold_Features_LLR.tsv",
    "s669_raw":          "original_tables/S669.tsv",
    "s669_features":     "original_tables/S669_Features_LLR.tsv",
    "s669_more":         "original_tables/S669_more.tsv",
    "s669_predictions":  "original_predictions/S669_GateMIX_predictions.tsv",
}


def detect_encoding(path: Path) -> str:
    head = path.read_bytes()[:4]
    if head[:2] == b"\xff\xfe":
        return "utf-16-le"
    if head[:2] == b"\xfe\xff":
        return "utf-16-be"
    if head[:3] == b"\xef\xbb\xbf":
        return "utf-8-sig"
    return "utf-8"


def read_table(path: Path) -> tuple[pd.DataFrame, str]:
    """Read a legacy TSV, returning the frame and the encoding that worked."""
    enc = detect_encoding(path)
    if enc.startswith("utf-16"):
        # pandas' 'utf-16' strips the BOM for us
        df = pd.read_csv(path, sep="\t", encoding="utf-16")
        return df, "utf-16"
    df = pd.read_csv(path, sep="\t", encoding=enc)
    return df, enc


def load(name: str) -> pd.DataFrame:
    """Load one of the named legacy tables."""
    path = LEGACY / TABLES[name]
    df, _ = read_table(path)
    return df


def read_processed(path: Path) -> pd.DataFrame:
    """Read a file written by this project.

    ``float_precision="round_trip"`` matters: the default parser can lose the
    last bit of a float64, which breaks the exact-antisymmetry assertions
    (observed as ~1e-14 drift on delta_volume).  Always use this for our own
    artefacts.
    """
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def norm_id(x: object) -> str:
    """Normalise a protein identifier to the key used by the DDGemb FASTA.

    Legacy tables mix three shapes:
        P03050              UniProt accession
        1yyjA               PDB id + chain
        P04517WTE2143G      accession + literal "WT" + <wt><pos><mut>

    The suffixed form must be stripped at the **"WT" marker**, not at the last
    letter-digit-letter group: a naive regex turns ``O60885WTA420D`` into
    ``O60885W`` (it eats the W of "WT"), which then fails to match the FASTA
    record ``O60885``.  Verified against data/raw/ddgemb/S669.fasta: all 19
    suffixed ids resolve to an existing FASTA key with this rule.
    """
    import re

    s = str(x).strip().strip("'\"")
    m = re.match(r"^(.*?)WT([A-Z])(\d+)([A-Z])$", s)
    if m:
        return m.group(1)
    # fallback for a suffix without the literal "WT" marker
    m = re.match(r"^(.*?)([A-Z])(\d+)([A-Z])$", s)
    if m and len(m.group(2)) == 1 and len(m.group(4)) == 1:
        return m.group(1)
    return s
