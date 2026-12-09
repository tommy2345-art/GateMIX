#!/usr/bin/env python3
"""Figures for the published-method comparison module.

    python tools/make_comparison_figures.py

Reads results/published_comparison.json (measured values + reported values with
their source) and writes two panels into results/figures/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "results" / "figures"
SRC = REPO / "results" / "published_comparison.json"

INK = "#1f2933"
MUTED = "#7b8794"
MEAS = "#2f6f9f"
REPORTED = "#b8c2cc"
GRID = "#e4e7eb"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def protocol_figure() -> None:
    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#ffffff", fs=8.5, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.6,rounding_size=1.3",
                                    linewidth=1.0, edgecolor=MUTED, facecolor=fc))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=INK, fontweight="bold" if bold else "normal",
                linespacing=1.3)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=11, linewidth=1.0, color=MUTED))

    box(3, 17, 24, 12, "S669 experiment\n669 mutations\n(652 unique)")
    box(33, 28, 24, 9, "forward prediction\nf(WT → MT)")
    box(33, 9, 24, 9, "reverse prediction\nr(MT → WT)")
    arrow(27, 26, 33, 32.5)
    arrow(27, 20, 33, 13.5)

    box(63, 27, 14, 7, "Direct\n669", "#e8f1f8")
    box(63, 12, 14, 7, "Reverse\n669", "#e8f1f8")
    arrow(57, 32.5, 63, 30.5)
    arrow(57, 13.5, 63, 15.5)

    box(84, 17, 17, 12, "Total\n1338 records", "#dbeafe", bold=True)
    arrow(77, 30.5, 84, 26)
    arrow(77, 15.5, 84, 20)

    ax.text(3, 33, "same five models, equal-weight ensemble", fontsize=7.5,
            color=MUTED, style="italic")
    ax.text(3, 4,
            "Total concatenates both directions: 1338 rows from 669 experiments, so the\n"
            "rows are not independent. Direct PCC is the accuracy on the experiments.",
            fontsize=7.5, color=MUTED, linespacing=1.4)

    fig.tight_layout()
    fig.savefig(FIG / "benchmark_protocol.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def comparison_figure(data: dict) -> None:
    methods = ["PROSTATA", "DDGemb", "GateMIX-Prior"]
    keys = {"PROSTATA": "PROSTATA", "DDGemb": "DDGemb", "GateMIX-Prior": "GateMIX"}

    reported = {p["method"]: p for p in data["published"]}
    meas = data["measured"]

    def value(method, view, metric):
        if method == "GateMIX-Prior":
            return meas[view][metric]
        rec = reported.get(method)
        if rec is None or rec.get(view) is None:
            return None
        return rec[view][metric]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for ax, metric, title in zip(axes, ("pcc", "mae"),
                                 ("Pearson correlation (higher is better)",
                                  "MAE, kcal/mol (lower is better)")):
        x = np.arange(2)
        width = 0.26
        for i, method in enumerate(methods):
            vals = [value(method, "direct", metric), value(method, "total", metric)]
            vals = [np.nan if v is None else v for v in vals]
            off = (i - 1) * width
            if method == "GateMIX-Prior":
                bars = ax.bar(x + off, vals, width * 0.92, color=MEAS,
                              label="GateMIX-Prior (this repo)")
            else:
                shade = "#cfd8e3" if method == "PROSTATA" else "#aab6c4"
                bars = ax.bar(x + off, vals, width * 0.92, color=shade,
                              edgecolor=MUTED, hatch="//",
                              label=f"{method} (reported)")
            for b, v in zip(bars, vals):
                if np.isnan(v):
                    continue
                txt = f"{v:.4f}" if method == "GateMIX-Prior" else f"{v:.2f}"
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, txt,
                        ha="center", va="bottom", fontsize=7.2, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(["Direct (669)", "Total (1338)"], color=INK, fontsize=9)
        ax.set_title(title, color=INK, fontsize=10.5, loc="left", pad=8)
        style(ax)
        if metric == "pcc":
            ax.set_ylim(0, 0.82)
        else:
            ax.set_ylim(0, 1.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.text(0.01, -0.06,
             "Hatched bars: values as reported in Savojardo et al., Bioinformatics 2025, Table 2 (2 decimals).\n"
             "Solid: this repository, five-fold ensemble (4 decimals). Same 669 mutations; no per-sample "
             "predictions were released by the other methods, so no paired test is performed.",
             fontsize=7, color=MUTED, linespacing=1.5, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "published_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    protocol_figure()
    comparison_figure(data)
    print("wrote", FIG / "benchmark_protocol.png", "and", FIG / "published_comparison.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
