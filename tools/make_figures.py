#!/usr/bin/env python3
"""Generate the evaluation figures from results/s669_predictions_m4.tsv.

    python tools/make_figures.py

Writes four PNGs into results/figures/ and asserts that the recomputed metrics
agree with results/m4_metrics.json, so a stale figure cannot drift from the
published table.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "results" / "figures"
TAB = REPO / "results" / "s669_predictions_m4.tsv"
MET = REPO / "results" / "m4_metrics.json"

INK = "#1f2933"
MUTED = "#7b8794"
ACCENT = "#2f6f9f"
GRID = "#e4e7eb"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(TAB, sep="\t")
    y, p, r = d["y_true"].to_numpy(), d["y_pred"].to_numpy(), d["y_rev"].to_numpy()

    mae = float(np.abs(p - y).mean())
    pcc = float(np.corrcoef(p, y)[0, 1])
    scc = float(pd.Series(p).corr(pd.Series(y), method="spearman"))
    ref = json.loads(MET.read_text(encoding="utf-8"))["s669"]["direct"]
    assert abs(mae - ref["mae"]) < 5e-4, (mae, ref["mae"])
    assert abs(pcc - ref["pcc"]) < 5e-4, (pcc, ref["pcc"])
    assert abs(scc - ref["scc"]) < 5e-4, (scc, ref["scc"])
    total_pcc = float(np.corrcoef(np.concatenate([p, r]),
                                  np.concatenate([y, -y]))[0, 1])
    total_ref = json.loads(MET.read_text(encoding="utf-8"))["s669"]["total"]
    assert abs(total_pcc - total_ref["pcc"]) < 5e-4, (total_pcc, total_ref["pcc"])
    print(f"metrics ok: MAE {mae:.4f} PCC {pcc:.4f} SCC {scc:.4f} TotalPCC {total_pcc:.4f}")

    # 1. predicted vs measured -------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    lim = (-6, 4)
    ax.plot(lim, lim, color=MUTED, lw=1, ls="--", zorder=1, label="identity")
    hb = ax.hexbin(y, p, gridsize=36, extent=(*lim, *lim), cmap="Blues",
                   mincnt=1, norm=LogNorm(), linewidths=0.2)
    slope, icept = np.polyfit(p, y, 1)
    xs = np.linspace(*lim, 50)
    ax.plot(xs, slope * xs + icept, color="#b45309", lw=1.4, zorder=3,
            label=f"fit: y = {slope:.2f}p {icept:+.2f}")
    cb = fig.colorbar(hb, ax=ax, pad=0.02, shrink=0.85)
    cb.set_label("mutations per bin", color=MUTED, fontsize=9)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("measured ΔΔG (kcal/mol)", color=INK, fontsize=10)
    ax.set_ylabel("predicted ΔΔG (kcal/mol)", color=INK, fontsize=10)
    ax.set_title("GateMIX-Prior on S669", color=INK, fontsize=12, loc="left", pad=12)
    ax.text(0.03, 0.97,
            f"n = {len(d)}\nMAE = {mae:.3f}\nPCC = {pcc:.3f}\nSCC = {scc:.3f}\n"
            f"SD pred / meas = {p.std():.2f} / {y.std():.2f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GRID))
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "s669_pred_vs_true.png", dpi=200)
    plt.close(fig)

    # 2. residuals -------------------------------------------------------------
    res = p - y
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.hist(res, bins=45, color=ACCENT, alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.axvline(res.mean(), color="#b45309", lw=1.2,
               label=f"mean {res.mean():+.2f}")
    ax.set_xlabel("predicted − measured (kcal/mol)", color=INK, fontsize=10)
    ax.set_ylabel("count", color=INK, fontsize=10)
    ax.set_title("Residual distribution, S669", color=INK, fontsize=12, loc="left", pad=12)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "s669_residuals.png", dpi=200)
    plt.close(fig)

    # 3. forward vs reverse ----------------------------------------------------
    ratio = float(np.abs(p + r).sum() / (np.abs(p).sum() + np.abs(r).sum()))
    corr = float(np.corrcoef(p, r)[0, 1])
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    lim2 = (-4, 4)
    ax.scatter(p, r, s=12, alpha=0.55, color=ACCENT, edgecolors="none")
    ax.plot(lim2, [-v for v in lim2], color=MUTED, lw=1, ls="--", label="perfect antisymmetry")
    ax.set_xlim(lim2); ax.set_ylim(lim2)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("forward prediction (kcal/mol)", color=INK, fontsize=10)
    ax.set_ylabel("reverse prediction (kcal/mol)", color=INK, fontsize=10)
    ax.set_title("Directional consistency", color=INK, fontsize=12, loc="left", pad=12)
    ax.text(0.03, 0.97,
            f"corr(f, r) = {corr:.3f}\nanti_ratio = {ratio:.3f}\nmean|f+r| = "
            f"{np.abs(p + r).mean():.3f}\nmean(f+r) = {np.mean(p + r):+.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GRID))
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", labelcolor=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "s669_antisymmetry.png", dpi=200)
    plt.close(fig)

    # 4. error by effect size --------------------------------------------------
    edges = [0, 0.5, 1, 2, 4, np.inf]
    labels = ["<0.5", "0.5–1", "1–2", "2–4", ">4"]
    mag = np.abs(y)
    err = np.abs(p - y)
    idx = np.digitize(mag, edges[1:-1], right=False)
    means = [err[idx == k].mean() if (idx == k).any() else np.nan for k in range(len(labels))]
    counts = [int((idx == k).sum()) for k in range(len(labels))]

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    bars = ax.bar(labels, means, color=ACCENT, width=0.62)
    ax.axhline(mae, color="#b45309", lw=1.2, ls="--", label=f"pooled MAE {mae:.2f}")
    for b, c, m in zip(bars, counts, means):
        if np.isfinite(m):
            ax.text(b.get_x() + b.get_width() / 2, m + 0.04, f"n={c}",
                    ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.set_xlabel("|measured ΔΔG| (kcal/mol)", color=INK, fontsize=10)
    ax.set_ylabel("MAE (kcal/mol)", color=INK, fontsize=10)
    ax.set_title("Error grows with effect size", color=INK, fontsize=12, loc="left", pad=12)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "s669_error_by_magnitude.png", dpi=200)
    plt.close(fig)

    print("figures written to", FIG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
