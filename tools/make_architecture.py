#!/usr/bin/env python3
"""Draw the GateMIX-Prior architecture diagram (no external assets)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "figures" / "architecture.png"

INK = "#1f2933"
MUTED = "#7b8794"
SEQ = "#dbeafe"
LOC = "#dcfce7"
PRI = "#fef3c7"
HEAD = "#e5e7eb"


def box(ax, x, y, w, h, text, fc="#ffffff", fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.6,rounding_size=1.2",
                                linewidth=1.0, edgecolor=MUTED, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=INK, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=11, linewidth=1.0, color=MUTED,
                                 shrinkA=2, shrinkB=2))


def main() -> int:
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    ax.set_xlim(0, 116)
    ax.set_ylim(8, 60)
    ax.axis("off")

    box(ax, 2, 45, 15, 8, "sequence\nWT / MUT")
    box(ax, 20, 45, 18, 8, "ESM-2 · layer 33\nfrozen · 1280-d")
    box(ax, 41, 45, 16, 8, "3 × BiGRU\nwt / mut / diff")
    box(ax, 60, 45, 15, 8, "masked max\n768-d", SEQ)
    arrow(ax, 17, 49, 20, 49)
    arrow(ax, 38, 49, 41, 49)
    arrow(ax, 57, 49, 60, 49)

    box(ax, 2, 29, 15, 7.5, "mutation site")
    box(ax, 20, 29, 18, 7.5, "local slice\n[mut−wt, mut*wt]")
    box(ax, 41, 29, 16, 7.5, "linear → 256-d", LOC)
    arrow(ax, 17, 32.7, 20, 32.7)
    arrow(ax, 38, 32.7, 41, 32.7)

    box(ax, 2, 13, 16, 7.5, "8 priors\nllr · rsa · ss\nΔV · ΔH · pLDDT", fs=7.5)
    box(ax, 21, 13, 17, 7.5, "sign + mask\nmissing → 0")
    box(ax, 41, 13, 16, 7.5, "16-d", PRI)
    arrow(ax, 18, 16.7, 21, 16.7)
    arrow(ax, 38, 16.7, 41, 16.7)

    box(ax, 78, 14, 7, 38, "concat\n1040-d", HEAD, fs=8)
    arrow(ax, 75, 49, 78, 46)
    arrow(ax, 57, 32.7, 78, 33)
    arrow(ax, 57, 16.7, 78, 20)

    box(ax, 89, 22, 15, 20, "MLP head\n256 → 128 → 1\nGELU · dropout 0.3")
    arrow(ax, 85, 33, 89, 33)
    box(ax, 107, 28, 8, 10, "ΔΔG", "#fee2e2", fs=10, bold=True)
    arrow(ax, 104, 33, 107, 33)

    ax.text(2, 57, "frozen encoder", fontsize=7.5, color=MUTED, style="italic")
    ax.text(2, 41, "site-level features", fontsize=7.5, color=MUTED, style="italic")
    ax.text(2, 25, "structure context", fontsize=7.5, color=MUTED, style="italic")

    ax.text(0.5, 9.5,
            "GateMIX-Prior (M4). Only the head and the projection layers are trained.",
            fontsize=7.5, color=MUTED)

    fig.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
