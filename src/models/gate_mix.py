#!/usr/bin/env python3
"""
gate_mix.py — the unified M1–M5 sequence/prior/gate model.

M1-Global    : 3 BiGRU branches (768)                         -> head 768
M1-Hybrid128 : 768 + 128 local                                 -> head 896
M2           : 768 + 256 local                                 -> head 1024
M3           : 768 + 256 local + [LLR, LLR_mask]               -> head 1026
M4           : 768 + 256 local + [prior(8), mask(8)]           -> head 1040
M5           : M4 with an 8-way sigmoid gate on the priors     -> head 1040

The gate is a fixed implementation choice: Linear(1024,128) -> BatchNorm -> GELU
-> Linear(128,8) -> Sigmoid.  The model never decides its own width from the
outer score.

`SafeBatchNorm1d` handles a last batch of size 1 by using the running statistics
instead of dropping the sample or crashing.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class SafeBatchNorm1d(nn.BatchNorm1d):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.size(0) == 1:
            return F.batch_norm(x, self.running_mean, self.running_var,
                                self.weight, self.bias, False,
                                self.momentum, self.eps)
        return super().forward(x)


class GateNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, n_priors: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            SafeBatchNorm1d(hidden),
            nn.GELU(),
            nn.Linear(hidden, n_priors),
            nn.Sigmoid(),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class GateMIX(nn.Module):
    def __init__(self, dim: int = 1280, hidden: int = 128, local_dim: int = 256,
                 local_mode: str = "diff_prod", n_priors: int = 8,
                 use_prior: bool = False, use_gate: bool = False,
                 gate_mode: str = "dynamic", dropout: float = 0.3,
                 head_hidden: int = 256, gate_hidden: int = 128):
        super().__init__()
        self.dim = dim
        self.hidden = hidden
        self.local_dim = local_dim
        self.local_mode = local_mode
        self.n_priors = n_priors
        self.use_prior = bool(use_prior)
        self.use_gate = bool(use_gate)
        self.gate_mode = gate_mode
        assert not (use_gate and not use_prior), "gate requires priors"
        assert local_mode in ("mut", "diff_prod"), local_mode
        assert gate_mode in ("dynamic", "static"), gate_mode

        self.wt_gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        self.mut_gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        self.diff_gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        seq_dim = hidden * 2 * 3

        if local_dim > 0:
            local_in = dim if local_mode == "mut" else 2 * dim
            self.local = nn.Sequential(nn.Linear(local_in, local_dim), nn.GELU())
            seq_dim += local_dim
        else:
            self.local = None

        prior_dim = n_priors * 2 if self.use_prior else 0
        head_in = seq_dim + prior_dim
        self.head_input_dim = head_in
        self.gate = (GateNet(seq_dim, gate_hidden, n_priors)
                     if (self.use_gate and gate_mode == "dynamic") else None)
        self.static_gate = nn.Parameter(torch.zeros(n_priors)) \
            if (self.use_gate and gate_mode == "static") else None
        self.head = nn.Sequential(
            nn.Linear(head_in, head_hidden),
            SafeBatchNorm1d(head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, hidden),
            SafeBatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def _encode(self, gru: nn.GRU, x: torch.Tensor,
                lens: torch.Tensor) -> torch.Tensor:
        packed = pack_padded_sequence(x, lens.cpu(), batch_first=True,
                                      enforce_sorted=False)
        out, _ = gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True,
                                     total_length=x.size(1))
        mask = (torch.arange(x.size(1), device=x.device)[None, :]
                < lens.to(x.device)[:, None])
        out = out.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        return out.max(dim=1).values

    def forward(self, wt: torch.Tensor, mut: torch.Tensor, lens: torch.Tensor,
                pos: torch.Tensor, prior: torch.Tensor | None = None,
                mask: torch.Tensor | None = None, return_gate: bool = False):
        f_wt = self._encode(self.wt_gru, wt, lens)
        f_mut = self._encode(self.mut_gru, mut, lens)
        f_diff = self._encode(self.diff_gru, mut - wt, lens)
        h = torch.cat([f_wt, f_mut, f_diff], dim=-1)
        if self.local is not None:
            idx = pos.long().to(wt.device)
            mut_i = mut[torch.arange(wt.size(0), device=wt.device), idx]
            if self.local_mode == "mut":
                local_in = mut_i
            else:
                wt_i = wt[torch.arange(wt.size(0), device=wt.device), idx]
                # paper Local Slice: [e_mut - e_wt, e_mut * e_wt] at the site
                local_in = torch.cat([mut_i - wt_i, mut_i * wt_i], dim=-1)
            h = torch.cat([h, self.local(local_in)], dim=-1)

        gate = None
        if self.use_prior:
            if prior is None or mask is None:
                raise ValueError("this model requires prior and mask")
            z = prior * mask
            if self.gate is not None:
                gate = self.gate(h)          # (B, n_priors), sigmoid
                z = z * gate
            elif self.static_gate is not None:
                gate = torch.sigmoid(self.static_gate).expand(
                    wt.size(0), -1)
                z = z * gate
            z = z * mask                     # missing stays silent
            h = torch.cat([h, z, mask], dim=-1)

        y = self.head(h).squeeze(-1)
        return (y, gate) if return_gate else y
