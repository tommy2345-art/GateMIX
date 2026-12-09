"""
masked_bigru.py — three bidirectional GRU branches over frozen ESM-2 features.

The historical implementation pooled over padded outputs, so a sequence's
prediction could change when batched with longer sequences.  Here the GRUs only
ever see real residues (pack_padded_sequence) and the pooling is masked, which
makes the representation length-invariant by construction.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class MaskedBiGRU(nn.Module):
    def __init__(self, dim: int = 1280, hidden: int = 128, dropout: float = 0.3,
                 head_hidden: int = 256):
        super().__init__()
        self.wt_gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        self.mut_gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        self.diff_gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        feat = hidden * 2 * 3

        self.local = nn.Sequential(nn.Linear(dim, hidden), nn.GELU())
        feat += hidden

        self.head = nn.Sequential(
            nn.Linear(feat, head_hidden), nn.BatchNorm1d(head_hidden),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(head_hidden, hidden), nn.BatchNorm1d(hidden),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def _encode(self, gru, x, lens):
        packed = pack_padded_sequence(x, lens.cpu(), batch_first=True,
                                      enforce_sorted=False)
        out, _ = gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (torch.arange(x.size(1), device=x.device)[None, :]
                < lens.to(x.device)[:, None])
        out = out.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        return out.max(dim=1).values

    def forward(self, wt, mut, lens, pos):
        f_wt = self._encode(self.wt_gru, wt, lens)
        f_mut = self._encode(self.mut_gru, mut, lens)
        f_diff = self._encode(self.diff_gru, mut - wt, lens)
        local = torch.stack([mut[i, int(pos[i])] for i in range(wt.size(0))])
        return self.head(torch.cat([f_wt, f_mut, f_diff, self.local(local)], dim=-1)).squeeze(-1)
