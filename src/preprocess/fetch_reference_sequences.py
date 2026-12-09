#!/usr/bin/env python3
"""
fetch_reference_sequences.py — stage 2, step 1.

Downloads the FASTA files that ship with the DDGemb release and records their
provenance.  The point is to obtain the *original* reference sequences those
tables were built on, not to re-download whatever UniProt serves today.

    python src/preprocess/fetch_reference_sequences.py [--force]

Writes:
    data/raw/ddgemb/S2450.tsv, S2450.fasta, S669.tsv, S669.fasta
    data/raw/ddgemb/source_manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "raw" / "ddgemb"

BASE = "https://ddgemb.biocomp.unibo.it/static/ddgemb/data/"
FILES = ["S2450.tsv", "S2450.fasta", "S669.tsv", "S669.fasta"]
# documented on https://ddgemb.biocomp.unibo.it/ddgemb/datasets/
DOCUMENTED = {
    "S2450": {"variants": 2450, "proteins": 115,
              "note": "S2648 mapped onto full-length UniProt; homology-reduced "
                      "against S669 at >30% identity / 40% coverage"},
    "S669": {"variants": 669, "proteins": 87,
             "note": "S669 mapped onto full-length UniProt sequences"},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def fetch(name: str, force: bool = False) -> dict:
    url = BASE + name
    dest = OUT / name
    if dest.exists() and not force:
        print(f"  {name:12s} cached ({dest.stat().st_size:,} bytes)")
        return {"url": url, "path": str(dest.relative_to(REPO)), "cached": True,
                "bytes": dest.stat().st_size, "sha256": sha256(dest)}
    print(f"  {name:12s} downloading ...", end="", flush=True)
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)
    print(f" {len(r.content):,} bytes")
    return {"url": url, "path": str(dest.relative_to(REPO)), "cached": False,
            "bytes": len(r.content), "sha256": sha256(dest),
            "content_type": r.headers.get("Content-Type"),
            "last_modified": r.headers.get("Last-Modified")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 66)
    print("STAGE 2 - fetching DDGemb reference data")
    print("=" * 66)

    entries = {}
    for name in FILES:
        entries[name] = fetch(name, args.force)

    manifest = {
        "generated": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "source_page": "https://ddgemb.biocomp.unibo.it/ddgemb/datasets/",
        "base_url": BASE,
        "documented": DOCUMENTED,
        "files": entries,
        "note": "Downloaded as-is. The TSVs are NOT used to overwrite the stage-1 "
                "master tables; they are compared against them first.",
    }
    (OUT / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print()
    for name, e in entries.items():
        print(f"  {name:12s} sha256={e['sha256'][:16]}  {e['bytes']:>9,} bytes")
    print(f"\nmanifest -> {(OUT / 'source_manifest.json').relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
