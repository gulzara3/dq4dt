"""Figures 5 and 6 of the revised manuscript (TR-2026-1676.R1).

Both are drawn from the result tables of the revision notebook. Fig. 1 has its own script,
make_fig1_framework.py. Figs. 2, 3 and 4 are written by the notebook itself.

Usage:
    python scripts/make_revision_figures.py [tables_dir] [out_dir]

Defaults: tables_dir = results/tables, out_dir = figures (both relative to the
repository root, found from the location of this file).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Arc, Rectangle
from scipy import stats as sps

NAVY, EDGE, FACE, ACC, GREY, BAND = "#1F3A5F", "#AEBBCF", "#F4F7FB", "#C2410C", "#6B6B6B", "#FBF1E3"
BLUE, VERM, DARK = "#0072B2", "#D55E00", "#333333"


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Serif", "mathtext.fontset": "dejavuserif",
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "legend.title_fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left", "axes.titleweight": "regular",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out", "axes.linewidth": 0.8,
        "savefig.dpi": 600, "savefig.bbox": "standard", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


# --------------------------------------------------------------------------- Fig. 5
def fig_missed_failures(tables, out, subset="FD004", horizon=30):
    """Fig. 5: missed-failure rate against severity for the two dimensions with the largest effect."""
    style()
    d = pd.read_csv(Path(tables) / "T_R14_decision_level.csv")
    g = d[(d.subset == subset) & (d.horizon == horizon)]
    policies = [("point", "Point estimate", BLUE, "o", "-"),
                ("interval sigma-scale", "Lower bound, variance scaling", VERM, "s", "--"),
                ("interval conformal", "Lower bound, split conformal", DARK, "^", ":")]
    panels = [("completeness_MNAR", "Missing, MNAR", r"missing probability $p$"), ("timeliness", "Timeliness", r"delay $\delta$ (cycles)")]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.3), sharey=True)
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.18, top=0.66, wspace=0.06)
    for ax, (dim, title, xl) in zip(axes, panels):
        for key, lab, col, mk, ls in policies:
            s = g[(g.dim == dim) & (g.policy == key)].sort_values("theta")
            ax.fill_between(s.theta, s.mfr_lo, s.mfr_hi, color=col, alpha=0.13, lw=0)
            ax.plot(s.theta, s.missed_failure_rate, color=col, marker=mk, ms=3.2, lw=1.1, ls=ls, label=lab)
        ax.set_title(title); ax.set_xlabel(xl); ax.margins(x=0.06); ax.set_ylim(-0.04, 0.9)
    axes[0].set_ylabel("Missed-failure rate")
    axes[0].set_xticks([0, 0.25, 0.5]); axes[1].set_xticks([0, 2, 4, 6, 8])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncol=1, bbox_to_anchor=(0.12, 1.0), handlelength=2.4, handletextpad=0.6, labelspacing=0.25, borderaxespad=0.2)
    fig.savefig(out)
    return fig


# --------------------------------------------------------------------------- Fig. 6
def _auroc(score, label):
    r = sps.rankdata(score); n1 = label.sum(); n0 = (~label).sum()
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fig_monitor(tables, out, subset="FD004", kappa=1.3):
    """Fig. 6: predicted against realised RMSE ratio, and ROC curves of three monitor scores."""
    style()
    g = pd.read_csv(Path(tables) / f"_monitor_scenarios_{subset}.csv")
    viol = (g.realised_ratio > kappa).values
    scores = [("Additive, Eq. (14)", g.pred_with_timestamps.values, BLUE, "-"),
              ("Linear, Eq. (13)", -g.linear_eq13.values, VERM, "--"),
              ("Baseline", -g.legacy_monitor.values, DARK, ":")]
    archs = [("lstm", "LSTM", BLUE, "o"), ("transformer", "Transformer", VERM, "s"), ("pinn", "Mono-TCN", DARK, "^")]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.3))
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.185, top=0.9, wspace=0.26)
    ax = axes[0]
    hi = float(np.nanpercentile(g.realised_ratio, 99))
    for key, lab, col, mk in archs:
        s = g[g.model == key]
        ax.scatter(s.pred_with_timestamps, s.realised_ratio, s=5, color=col, marker=mk, alpha=0.55, lw=0, label=lab, rasterized=True)
    ax.plot([1, hi], [1, hi], color=GREY, lw=0.7, ls=":")
    ax.axhline(kappa, color=GREY, lw=0.7, ls="--")
    ax.set_xlim(0.93, hi + 0.05); ax.set_ylim(0.93, hi + 0.05)
    ax.set_xlabel("Predicted RMSE ratio, Eq. (14)"); ax.set_ylabel("Realised RMSE ratio")
    ax.set_title("Prediction on held-out engines")
    ax.legend(loc="upper left", markerscale=1.8, handletextpad=0.2, borderaxespad=0.2)
    ax = axes[1]
    for lab, s, col, ls in scores:
        thr = np.sort(np.unique(s))[::-1]
        tpr = [(s[viol] >= t).mean() for t in thr]; fpr = [(s[~viol] >= t).mean() for t in thr]
        ax.plot([0] + fpr + [1], [0] + tpr + [1], color=col, ls=ls, lw=1.2, label=f"{lab}: {_auroc(s, viol):.2f}")
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.7, ls=":")
    ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate"); ax.set_title(f"Detecting a ratio above {kappa:g}")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.03)
    leg = ax.legend(loc="lower right", title="Score: AUROC", handlelength=2.2, borderaxespad=0.2, labelspacing=0.2)
    leg._legend_box.align = "left"
    fig.savefig(out)
    return fig


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    tables = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "results" / "tables"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.close(fig_missed_failures(tables, out / "fig5_missed_failures_FD004.png"))
    plt.close(fig_monitor(tables, out / "fig6_monitor_validation_FD004.png"))
    print("wrote fig5_missed_failures_FD004.png and fig6_monitor_validation_FD004.png to", out)
