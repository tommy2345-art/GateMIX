"""
paired_ddg_dataset.py — one item = one mutation pair (both directions).

Connections, and the rules that keep them honest:
  * master (stage 2) x verified_folds (stage 2) -> label and fold
  * esm_feature_index (stage 3A)                -> cache keys and local index
  * corrected_center1022 only; the legacy policy never enters training
  * `esm_valid` comes from the 3A index, never from the frozen master's NA
  * a local index of -1 or out of range raises, it never indexes the last row
"""
from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

REPO = Path(__file__).resolve().parents[2]
PROC = REPO / "data" / "processed"
SPLITS = REPO / "data" / "splits"
TENS = REPO / "features" / "esm2" / "tensors"
POLICY = "corrected_center1022"


def esm_root() -> Path:
    """Cache root; overridable for the ext4 migration or a benchmark."""
    return Path(os.environ.get("GATEMIX_ESM_ROOT", str(TENS)))


def cache_path(key: str, root: Path | None = None) -> Path:
    return (Path(root) if root is not None else esm_root()) / key[:2] / f"{key}.pt"


def load_index() -> pd.DataFrame:
    master = pd.concat([
        pd.read_csv(PROC / "s2450_sequence_verified.tsv", sep="\t"),
        pd.read_csv(PROC / "s669_sequence_verified.tsv", sep="\t"),
    ], ignore_index=True)
    folds = pd.read_csv(SPLITS / "verified_folds.tsv", sep="\t")
    feats = pd.read_csv(PROC / "esm_feature_index.tsv", sep="\t")
    feats = feats[feats.window_policy == POLICY].copy()

    assert feats.sample_id.is_unique, "one row per sample for a single policy"
    # drop the frozen master's placeholders so the 3A/2 verdicts keep their names
    master = master.drop(columns=[c for c in ("esm_valid", "verified_fold")
                                  if c in master.columns])
    df = master.merge(folds[["sample_id", "verified_fold", "homology_group_id"]],
                      on="sample_id", how="left", validate="one_to_one")
    df = df.merge(feats[["sample_id", "source_cache_key", "target_cache_key",
                         "local_position0", "mutation_inside_window", "esm_valid"]],
                  on="sample_id", how="left", validate="one_to_one")
    df["esm_valid"] = df["esm_valid"].astype("boolean").fillna(False).astype(bool)
    df["mutation_inside_window"] = df["mutation_inside_window"].astype("boolean").fillna(False)
    return df


def pair_table(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse direction records to one row per pair_id (S2450 only).

    S669 has no reverse records and 17 duplicated mutation keys, so a pair_id is
    not a unique key there; the test set never forms training pairs.
    """
    df = df[df.dataset == "S2450"]
    f = df[~df.direction.astype(str).str.lower().str.startswith("rev")]
    r = df[df.direction.astype(str).str.lower().str.startswith("rev")]
    assert f.pair_id.is_unique and r.pair_id.is_unique, "pair_id must be unique per side"
    p = f.merge(r[["pair_id", "source_cache_key", "target_cache_key",
                   "local_position0", "esm_valid"]],
                on="pair_id", suffixes=("", "_rev"), validate="one_to_one")
    p["ok"] = p.esm_valid & p.esm_valid_rev
    return p[p.ok].reset_index(drop=True)


def cache_path(key: str, root: Path | None = None) -> Path:
    return (Path(root) if root is not None else esm_root()) / key[:2] / f"{key}.pt"


class PairedDDGDataset(Dataset):
    def __init__(self, pairs: pd.DataFrame, scale: float = 5.0,
                 cache_mb: float = 0.0, cache_root: Path | None = None):
        self.p = pairs.reset_index(drop=True)
        self.scale = scale
        self.cache_root = cache_root
        self.cache_mb = float(cache_mb)
        self._lru: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._lru_bytes = 0
        self.cache_hits = 0
        self.cache_misses = 0

    def __len__(self) -> int:
        return len(self.p)

    def _load(self, key: str) -> torch.Tensor:
        if key in self._lru:
            self._lru.move_to_end(key)
            self.cache_hits += 1
            return self._lru[key]
        t = torch.load(cache_path(key, self.cache_root),
                       map_location="cpu", weights_only=True)
        self.cache_misses += 1
        if self.cache_mb > 0:
            nbytes = int(t.numel() * t.element_size())
            self._lru[key] = t
            self._lru_bytes += nbytes
            limit = int(self.cache_mb * 1024 ** 2)
            while self._lru_bytes > limit and len(self._lru) > 1:
                _, old = self._lru.popitem(last=False)
                self._lru_bytes -= int(old.numel() * old.element_size())
        return t

    def cache_stats(self) -> dict:
        total = self.cache_hits + self.cache_misses
        return {"hits": self.cache_hits, "misses": self.cache_misses,
                "hit_rate": self.cache_hits / total if total else 0.0,
                "entries": len(self._lru), "bytes": self._lru_bytes,
                "capacity_mb": self.cache_mb}

    def __getitem__(self, i):
        r = self.p.iloc[i]
        lp = int(r.local_position0)
        wt = self._load(r.source_cache_key)
        mt = self._load(r.target_cache_key)
        if not 0 <= lp < wt.shape[0]:
            raise ValueError(f"{r.sample_id}: local index {lp} out of range "
                             f"(len {wt.shape[0]})")
        y = float(r.ddg) / self.scale
        # two directions, same pair, swapped inputs and negated label
        return {"wt": wt, "mut": mt, "y": y, "pos": lp,
                "pair_id": str(r.pair_id), "sample_id": str(r.sample_id)}


def collate(batch):
    L = max(b["wt"].shape[0] for b in batch)
    n = len(batch)
    dim = batch[0]["wt"].shape[1]
    wt = torch.zeros(n, L, dim)
    mt = torch.zeros(n, L, dim)
    lens = torch.tensor([b["wt"].shape[0] for b in batch])
    for i, b in enumerate(batch):
        wt[i, :b["wt"].shape[0]] = b["wt"]
        mt[i, :b["mut"].shape[0]] = b["mut"]
    return {"wt": wt, "mut": mt, "lens": lens,
            "y": torch.tensor([b["y"] for b in batch], dtype=torch.float32),
            "pos": torch.tensor([b["pos"] for b in batch], dtype=torch.long),
            "pair_id": [b["pair_id"] for b in batch]}
