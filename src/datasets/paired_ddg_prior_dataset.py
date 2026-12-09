#!/usr/bin/env python3
"""
paired_ddg_prior_dataset.py — ESM pair + optional eight-feature prior block.

The prior block is standardized on the rows it is given (inner-train for epoch
selection, full outer-train for the final refit).  Missing features stay at 0 and
carry mask=0; they are never silently treated as a real zero measurement.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from datasets.paired_ddg_dataset import PairedDDGDataset, collate

PRIOR8 = ["llr", "rsa", "ss_h", "ss_e", "ss_c", "delta_v", "delta_h", "plddt"]
MASK8 = ["llr_valid", "rsa_valid", "ss_h_valid", "ss_e_valid", "ss_c_valid",
         "delta_v_valid", "delta_h_valid", "plddt_valid"]
PRIOR1 = ["llr"]
MASK1 = ["llr_valid"]
PRIOR7 = ["rsa", "ss_h", "ss_e", "ss_c", "delta_v", "delta_h", "plddt"]
MASK7 = ["rsa_valid", "ss_h_valid", "ss_e_valid", "ss_c_valid",
         "delta_v_valid", "delta_h_valid", "plddt_valid"]


@dataclass
class PriorScaler:
    columns: list[str]
    mask_columns: list[str]
    mean: np.ndarray
    scale: np.ndarray

    @property
    def n_priors(self) -> int:
        return len(self.columns)

    def raw(self, table: pd.DataFrame, pair_ids) -> tuple[np.ndarray, np.ndarray]:
        X = table.loc[list(pair_ids), self.columns].to_numpy(float)
        M = table.loc[list(pair_ids), self.mask_columns].to_numpy(bool)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X.astype(np.float32), M.astype(np.float32)

    def transform(self, table: pd.DataFrame, pair_ids) -> tuple[np.ndarray, np.ndarray]:
        X, M = self.raw(table, pair_ids)
        Z = (X - self.mean) / self.scale
        Z = np.where(M > 0, Z, 0.0)
        return Z.astype(np.float32), M

    def to_dict(self) -> dict:
        return {"columns": self.columns, "mask_columns": self.mask_columns,
                "mean": self.mean.tolist(), "scale": self.scale.tolist()}


def fit_prior_scaler(table: pd.DataFrame, pair_ids, columns: list[str],
                     mask_columns: list[str]) -> PriorScaler:
    X = table.loc[list(pair_ids), columns].to_numpy(float)
    M = table.loc[list(pair_ids), mask_columns].to_numpy(bool)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    mean = np.zeros(len(columns))
    scale = np.ones(len(columns))
    for j in range(len(columns)):
        vals = X[M[:, j], j]
        if len(vals) > 1:
            mean[j] = float(vals.mean())
            sd = float(vals.std())
            scale[j] = sd if sd > 0 else 1.0
    return PriorScaler(columns, mask_columns, mean, scale)


class PairedDDGPriorDataset(Dataset):
    def __init__(self, pairs: pd.DataFrame, prior: np.ndarray, mask: np.ndarray,
                 scale: float = 5.0, cache_mb: float = 0.0,
                 cache_root=None):
        self.base = PairedDDGDataset(pairs, scale=scale, cache_mb=cache_mb,
                                     cache_root=cache_root)
        assert len(prior) == len(mask) == len(self.base)
        self.prior = torch.tensor(np.asarray(prior), dtype=torch.float32)
        self.mask = torch.tensor(np.asarray(mask), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.base)

    def cache_stats(self) -> dict:
        return self.base.cache_stats()

    def __getitem__(self, i):
        b = self.base[i]
        b["prior"] = self.prior[i]
        b["mask"] = self.mask[i]
        return b


def collate_prior(batch):
    out = collate(batch)
    out["prior"] = torch.stack([b["prior"] for b in batch])
    out["mask"] = torch.stack([b["mask"] for b in batch])
    return out
