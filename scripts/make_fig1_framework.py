"""Fig. 1 of the revised manuscript (TR-2026-1676.R1): the DQ4DT framework with three data insets.

Panel a is a schematic. Panel b uses one FD001 test engine, panel c the collapse table of the
revision notebook (T_R6_breakpoints.csv) and panel d its interval-coverage table (T_R12b_uq_summary.csv).

Usage:
    python scripts/make_fig1_framework.py <cmapss_dir> [tables_dir] [out_dir]

cmapss_dir holds train_FD001.txt, test_FD001.txt and RUL_FD001.txt. Defaults: tables_dir =
results/tables, out_dir = figures (both relative to the repository root).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mc
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Arc, Rectangle, Polygon, Ellipse

NAVY, EDGE, GREY = "#1F3A5F", "#9FB0C8", "#6B6B6B"
BLUE, VERM, GREEN, DGREEN = "#0072B2", "#D55E00", "#009E73", "#0B6E4F"
P_LEFT, P_MID, P_RIGHT = "#EEF1F5", "#E4F2E7", "#E9F0F8"
S_LEFT, S_MID, S_RIGHT = "#C9D1DC", "#BBD9C2", "#C3D2E6"
SENSORS = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]          # the 14 non-constant C-MAPSS sensors


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Serif", "mathtext.fontset": "dejavuserif",
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "legend.title_fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left", "axes.titleweight": "regular",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out", "axes.linewidth": 0.8,
        "savefig.dpi": 600, "savefig.bbox": "standard", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def mix(c, other, f):
    a, b = np.array(mc.to_rgb(c)), np.array(mc.to_rgb(other))
    return tuple(a + (b - a) * f)


def iso_box(ax, x, y, w, h, d, col, z=3):
    """A box seen from the front, slightly above and to the right."""
    dx, dy = d * 0.8, d * 0.5
    ec = mix(col, "black", 0.35)
    ax.add_patch(Polygon([(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)], fc=mix(col, "white", 0.45), ec=ec, lw=0.5, zorder=z))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)], fc=mix(col, "black", 0.25), ec=ec, lw=0.5, zorder=z))
    ax.add_patch(Rectangle((x, y), w, h, fc=col, ec=ec, lw=0.5, zorder=z))


def platform(ax, pts, face, slab):
    (x0, y0), (x1, _), _, _ = pts
    ax.add_patch(Polygon([(x0, y0), (x1, y0), (x1, y0 - 0.06), (x0, y0 - 0.06)], fc=slab, ec="none", zorder=0))
    ax.add_patch(Polygon(pts, fc=face, ec=slab, lw=0.6, zorder=0))


def trace(ax, x0, y0, w, h, v, color, lw=0.8, z=5, ls="-"):
    t = np.linspace(0, 1, len(v))
    ax.plot(x0 + 0.03 + t * (w - 0.06), y0 + 0.03 + np.clip(v, 0, 1) * (h - 0.06), color=color, lw=lw, zorder=z, ls=ls, solid_capstyle="round")


def thin_arrow(ax, a, b, color=NAVY, lw=0.9, ms=7):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, zorder=6, shrinkA=0, shrinkB=0))


def fat_arrow(ax, a, b, color):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="simple,head_width=13,head_length=8,tail_width=6", color=color, alpha=0.55, lw=0, zorder=6, shrinkA=0, shrinkB=0))


# --------------------------------------------------------------------------- panel a
def schematic(ax):
    ax.set_xlim(0, 7.0); ax.set_ylim(0, 3.18); ax.set_aspect("equal"); ax.axis("off")
    y0, y1 = 0.44, 3.00
    platform(ax, [(0.06, y0), (2.74, y0), (2.96, y1), (0.28, y1)], P_LEFT, S_LEFT)
    platform(ax, [(2.90, y0), (4.26, y0), (4.12, y1), (3.04, y1)], P_MID, S_MID)
    platform(ax, [(4.42, y0), (6.94, y0), (6.72, y1), (4.20, y1)], P_RIGHT, S_RIGHT)
    ax.text(0.42, 2.83, "Sensing and degradation", fontsize=9, fontweight="bold", color=NAVY, va="center")
    ax.text(3.58, 2.83, "Surrogates", fontsize=9, fontweight="bold", color=NAVY, va="center", ha="center")
    ax.text(4.42, 2.83, "Reliability analysis", fontsize=9, fontweight="bold", color=NAVY, va="center")

    # ---- left: engine, sensor windows, operator array
    ex, ey = 0.46, 2.25
    ax.add_patch(FancyBboxPatch((ex + 0.04, ey), 0.58, 0.30, boxstyle="round,pad=0,rounding_size=0.10", fc="#D5DBE4", ec=NAVY, lw=0.7, zorder=3))
    ax.add_patch(Polygon([(ex + 0.62, ey + 0.05), (ex + 0.62, ey + 0.25), (ex + 0.76, ey + 0.15)], fc="#AEB8C6", ec=NAVY, lw=0.6, zorder=2))
    for k in (0.24, 0.36, 0.48):
        ax.plot([ex + k, ex + k], [ey + 0.02, ey + 0.28], color=EDGE, lw=0.5, zorder=4)
    ax.add_patch(Ellipse((ex + 0.07, ey + 0.15), 0.13, 0.31, fc=NAVY, ec=NAVY, lw=0.6, zorder=5))
    for ang in np.linspace(0, np.pi, 7)[:-1]:
        ax.plot([ex + 0.07 - 0.055 * np.cos(ang), ex + 0.07 + 0.055 * np.cos(ang)], [ey + 0.15 - 0.14 * np.sin(ang), ey + 0.15 + 0.14 * np.sin(ang)], color="#8FA3BF", lw=0.4, zorder=6)
    ax.add_patch(Ellipse((ex + 0.07, ey + 0.15), 0.035, 0.08, fc="white", ec="none", zorder=7))
    ax.text(0.42, 2.17, "Turbofan fleet", fontsize=8, va="top", color="black")
    ax.text(0.42, 2.035, "C-MAPSS\nFD001 to FD004,\nN-CMAPSS DS02", fontsize=7, va="top", color="black", linespacing=1.1)
    thin_arrow(ax, (0.80, 1.60), (0.80, 1.47))
    t = np.linspace(0, 1, 60)
    for k in (2, 1, 0):
        ax.add_patch(Rectangle((0.44 + 0.05 * k, 0.98 + 0.05 * k), 0.66, 0.34, fc="white", ec=EDGE, lw=0.6, zorder=3 + (2 - k) * 0.1))
    for j, (a, ph, base, col) in enumerate([(0.10, 0.0, 0.78, NAVY), (0.08, 1.3, 0.50, GREY), (0.09, 2.4, 0.22, GREY)]):
        trace(ax, 0.44, 0.98, 0.66, 0.34, base + a * np.sin(9 * t + ph) + 0.10 * t ** 2 * (1 if j < 2 else -1), col, lw=0.7)
    ax.text(0.42, 0.93, "Windows $X$", fontsize=8, va="top")
    ax.text(0.42, 0.80, "$L$ \u00d7 $d$ entries", fontsize=7, va="top")
    thin_arrow(ax, (1.24, 1.22), (1.37, 1.40))

    rng = np.random.default_rng(5)
    b = 0.5 + 0.22 * np.sin(2 * np.pi * (1.2 * t + 0.1))
    gap = lambda m: np.where(m, np.nan, b)
    ops = [("noise", b + 0.10 * rng.standard_normal(60)), ("offset", b + 0.22), ("bias", b + 0.20 + 0.07 * rng.standard_normal(60)),
           ("MCAR", gap(rng.random(60) < 0.35)), ("MAR", gap((t > 0.5) & (rng.random(60) < 0.75))), ("MNAR", gap(b > 0.60)),
           ("timeliness", 0.5 + 0.22 * np.sin(2 * np.pi * (1.2 * (t - 0.17) + 0.1))), ("drift", b + 0.34 * t - 0.05), ("consistency", 0.5 + 1.7 * (b - 0.5) + 0.08)]
    ax.text(1.40, 2.62, "Nine operators", fontsize=8, va="center")
    tw, th, px, py = 0.40, 0.27, 0.445, 0.455
    for i, (name, v) in enumerate(ops):
        r, c = divmod(i, 3)
        tx, ty = 1.40 + c * px, 2.24 - r * py
        ax.add_patch(FancyBboxPatch((tx, ty), tw, th, boxstyle="round,pad=0,rounding_size=0.035", fc="white", ec=EDGE, lw=0.6, zorder=3))
        trace(ax, tx, ty, tw, th, b, "#B7C0CC", lw=0.6, z=4)
        trace(ax, tx, ty, tw, th, v, VERM, lw=0.8, z=5)
        ax.text(tx + tw / 2, ty - 0.025, name, fontsize=7, ha="center", va="top")
    ax.text(2.045, 0.93, r"$\tilde{X}=\mathcal{O}_j(X;\theta_j)$", fontsize=7, va="top", ha="center")
    ax.text(2.045, 0.775, r"$q_j=1-\ell_j(\theta_j)$; 9 to 29 levels", fontsize=7, va="top", ha="center")

    # ---- middle: three surrogates and the predictive distribution
    ax.text(3.58, 2.64, "8 seeds, 120 models", fontsize=7, ha="center", va="center")
    for k, name in enumerate(["LSTM", "Transformer", "Mono-TCN"]):
        by = 2.24 - k * 0.33
        iso_box(ax, 3.13, by, 0.82, 0.20, 0.09, "#3B6EA8")
        ax.text(3.13 + 0.41, by + 0.10, name, fontsize=8, color="white", ha="center", va="center", zorder=7)
    thin_arrow(ax, (3.58, 1.52), (3.58, 1.38))
    g = np.linspace(-1, 1, 120)
    bx, bw, base, hh = 3.58, 0.44, 0.94, 0.38
    dens = np.exp(-0.5 * (g / 0.36) ** 2)
    inside = np.abs(g) <= 0.36 * 1.645
    ax.fill_between(bx + bw * g[inside], base, base + hh * dens[inside], color=BLUE, alpha=0.22, lw=0, zorder=4)
    ax.plot(bx + bw * g, base + hh * dens, color=NAVY, lw=0.9, zorder=5)
    ax.plot([bx - bw - 0.04, bx + bw + 0.04], [base, base], color=GREY, lw=0.6, zorder=5)
    ax.plot([bx, bx], [base, base + hh], color=NAVY, lw=0.6, ls=(0, (1.5, 1.5)), zorder=5)
    ax.text(3.58, 0.89, r"RUL mean $\mu$, spread $\sigma$", fontsize=7, ha="center", va="top")
    ax.text(3.58, 0.765, "and 90% interval:\nfour constructions,\nensemble, MC dropout", fontsize=7, ha="center", va="top", linespacing=1.1)

    # ---- right: fidelity vector, response curve, decisions
    ax.text(4.90, 2.62, "Fidelity", fontsize=8, va="center", ha="center")
    for k, name in enumerate(["RMSE", r"score $\bar{S}$", "ECE", r"cov$_{90}$"]):
        ty = 2.28 - k * 0.255
        ax.add_patch(FancyBboxPatch((4.58, ty), 0.64, 0.20, boxstyle="round,pad=0,rounding_size=0.035", fc="white", ec=NAVY, lw=0.6, zorder=3))
        ax.text(4.90, ty + 0.10, name, fontsize=8, ha="center", va="center", zorder=5)
    thin_arrow(ax, (5.27, 2.00), (5.50, 2.00))
    ax.text(6.66, 2.62, "Elasticity and collapse", fontsize=8, va="center", ha="right")
    cx0, cy0, cw, ch = 5.72, 1.66, 0.95, 0.80
    ax.plot([cx0, cx0, cx0 + cw], [cy0 + ch, cy0, cy0], color=GREY, lw=0.7, zorder=4)
    psi = 0.60
    ax.plot([cx0 + 0.03, cx0 + psi * cw, cx0 + 0.96 * cw], [cy0 + 0.12 * ch, cy0 + 0.25 * ch, cy0 + 0.93 * ch], color=NAVY, lw=1.2, zorder=5)
    ax.plot([cx0 + psi * cw] * 2, [cy0, cy0 + 0.93 * ch], color=VERM, lw=0.8, ls=(0, (1.5, 1.5)), zorder=4)
    ax.add_patch(Circle((cx0 + psi * cw, cy0 + 0.25 * ch), 0.028, fc=VERM, ec=VERM, zorder=6))
    ax.text(cx0 + psi * cw, cy0 - 0.03, r"$\psi$", fontsize=8, color=VERM, ha="center", va="top")
    ax.text(cx0 + 0.26 * cw, cy0 + 0.30 * ch, r"slope $\eta_j$", fontsize=7, ha="center", va="bottom", color=NAVY)
    ax.text(cx0 + cw, cy0 - 0.035, r"$1-q_j$", fontsize=7, ha="right", va="top")
    ax.text(cx0 - 0.04, cy0 + ch / 2, "RMSE ratio", fontsize=7, ha="right", va="center", rotation=90)
    thin_arrow(ax, (4.90, 1.47), (4.90, 1.30))
    gx, gy, r = 4.90, 0.84, 0.30
    ax.add_patch(Arc((gx, gy), 2 * r, 2 * r, theta1=0, theta2=180, color=GREY, lw=2.4, zorder=4))
    ax.add_patch(Arc((gx, gy), 2 * r, 2 * r, theta1=0, theta2=48, color=VERM, lw=2.4, zorder=5))
    for ang in (0, 45, 90, 135, 180):
        a = np.deg2rad(ang)
        ax.plot([gx + 0.80 * r * np.cos(a), gx + 0.92 * r * np.cos(a)], [gy + 0.80 * r * np.sin(a), gy + 0.92 * r * np.sin(a)], color=GREY, lw=0.6, zorder=4)
    a = np.deg2rad(64)
    ax.plot([gx, gx + 0.74 * r * np.cos(a)], [gy, gy + 0.74 * r * np.sin(a)], color=NAVY, lw=1.3, solid_capstyle="round", zorder=6)
    ax.add_patch(Circle((gx, gy), 0.03, fc=NAVY, ec=NAVY, zorder=7))
    ax.text(5.40, 1.20, "Decisions", fontsize=8, va="center")
    ax.text(5.40, 1.10, "Maintenance policy: flag at\nRUL \u2264 30 cycles; missed\nfailures and false alarms", fontsize=7, va="top", linespacing=1.1)

    # ---- flows between the platforms, and the monitor loop
    fat_arrow(ax, (2.77, 1.86), (3.10, 1.86), VERM)
    ax.text(2.93, 2.04, r"$\tilde{X}$", fontsize=8, color=VERM, ha="center", va="center")
    fat_arrow(ax, (4.07, 1.86), (4.50, 1.86), BLUE)
    ax.text(4.28, 2.04, r"$\mu,\sigma$", fontsize=8, color=BLUE, ha="center", va="center")
    ax.plot([6.30, 6.30, 0.90], [0.38, 0.25, 0.25], color=GREEN, lw=1.3, zorder=6, solid_joinstyle="round")
    thin_arrow(ax, (0.90, 0.25), (0.90, 0.40), color=GREEN, lw=1.3, ms=9)
    ax.text(3.60, 0.11, "Online monitor: six estimators read each received window, predict the RMSE ratio and raise an alarm",
            fontsize=7, color=DGREEN, ha="center", va="center")


# --------------------------------------------------------------------------- data for the insets
def window_example(data_dir, p=0.4, seed=11, sensor=11, L=30):
    """One FD001 test window of one sensor, clean and after MNAR masking with forward filling.
    The mask follows the operator of the revision notebook: P(missing) = 2 p sigmoid(3 (x - m))."""
    cols = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    tr = pd.read_csv(Path(data_dir) / "train_FD001.txt", sep=r"\s+", header=None, names=cols)
    te = pd.read_csv(Path(data_dir) / "test_FD001.txt", sep=r"\s+", header=None, names=cols)
    rul = np.loadtxt(Path(data_dir) / "RUL_FD001.txt")
    sc = [f"s{i}" for i in SENSORS]
    mu, sd = tr[sc].mean(), tr[sc].std(ddof=0)
    z = (te[sc] - mu) / sd
    ops = (te[["op1", "op2", "op3"]] - tr[["op1", "op2", "op3"]].min()) / (tr[["op1", "op2", "op3"]].max() - tr[["op1", "op2", "op3"]].min() + 1e-8)
    feats = pd.concat([ops, z], axis=1)
    last = [feats[te.unit == u].tail(L).values for u in sorted(te.unit.unique()) if (te.unit == u).sum() >= L]
    m = float(np.mean(np.stack(last)))                                 # global mean of the test features
    lens = te.groupby("unit").cycle.max()
    ok = [u for u in lens.index if lens[u] >= L]
    unit = min(ok, key=lambda u: rul[u - 1])                            # the test engine closest to failure
    x = z.loc[te.unit == unit, f"s{sensor}"].tail(L).to_numpy()
    prob = np.clip(2 * p / (1 + np.exp(-3 * (x - m))), 0, 1)
    miss = np.random.default_rng(seed).random(L) < prob
    filled = pd.Series(np.where(miss, np.nan, x)).ffill().fillna(0.0).to_numpy()   # a leading gap takes the feature mean, as in the notebook
    return dict(unit=int(unit), rul=float(rul[unit - 1]), x=x, miss=miss, filled=filled, p=p, m=m, sensor=sensor)


def collapse_points(tables):
    b = pd.read_csv(Path(tables) / "T_R6_breakpoints.csv")
    g = b[(b.protocol == "F") & (b.model == "pooled") & (b.dim == "completeness_MNAR")].set_index("subset")
    return g.loc[["FD001", "FD002", "FD003", "FD004", "N-DS02"], ["psi_1mq", "psi_1mq_lo", "psi_1mq_hi"]]


def coverage(tables):
    u = pd.read_csv(Path(tables) / "T_R12b_uq_summary.csv")
    u = u[u.subset.isin(["FD001", "FD002", "FD003", "FD004"])]
    rows = [("single", "raw", "Single, raw"), ("single", "sigma-scale", "Single, var. scaling"), ("single", "conformal", "Single, conformal"),
            ("ensemble", "conformal", "Ensemble, conformal"), ("mc-dropout", "conformal", "MC dropout, conformal")]
    out = []
    for pr, cal, lab in rows:
        s = u[(u.predictor == pr) & (u.calibration == cal)].groupby("severity").cov90.mean()
        out.append((lab, float(s["clean"]), float(s["maximum"])))
    return pd.DataFrame(out, columns=["method", "clean", "maximum"])


# --------------------------------------------------------------------------- the figure
def fig_framework(tables, data_dir, out=None):
    style()
    W, H = 7.0, 4.85
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 1 - 3.18 / H, 1, 3.18 / H])
    schematic(ax)
    fig.text(0.006, 0.985, "a", fontsize=10, fontweight="bold", va="top")

    yb, hb, ty, ly = 0.092, 0.172, 1.26, 0.295
    # b: one real window
    e = window_example(data_dir)
    axb = fig.add_axes([0.062, yb, 0.275, hb])
    k = np.arange(1, len(e["x"]) + 1)
    axb.plot(k, e["x"], color=GREY, lw=0.9, zorder=2)
    axb.plot(k[~e["miss"]], e["x"][~e["miss"]], ls="none", marker="o", ms=2.6, color=GREY, zorder=3, label="received")
    axb.plot(k[e["miss"]], e["x"][e["miss"]], ls="none", marker="o", ms=2.8, mfc="white", mec=VERM, mew=0.8, zorder=4, label="masked")
    axb.step(k, e["filled"], where="mid", color=VERM, lw=1.1, zorder=3, label="forward filled")
    axb.set_xlabel("cycle in window"); axb.set_ylabel("reading (s.d.)")
    axb.set_title("MNAR masking, then forward fill", y=ty)
    axb.margins(x=0.03, y=0.12)
    axb.legend(loc="lower left", bbox_to_anchor=(-0.14, 0.99), ncol=3, fontsize=7, handlelength=1.5, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.0)
    fig.text(0.006, yb + hb + 0.078, "b", fontsize=10, fontweight="bold", va="top")

    # c: collapse onset under MNAR
    cp = collapse_points(tables)
    axc = fig.add_axes([0.468, yb, 0.165, hb])
    names = ["FD001", "FD002", "FD003", "FD004", "N-DS02"]; shown = names[:4] + ["N-CMAPSS"]
    ypos = np.arange(len(names))[::-1]
    for yv, nme in zip(ypos, names):
        r = cp.loc[nme]
        col = NAVY if nme != "N-DS02" else VERM
        axc.plot([r.psi_1mq_lo, r.psi_1mq_hi], [yv, yv], color=col, lw=1.2, solid_capstyle="butt")
        axc.plot(r.psi_1mq, yv, marker="o" if nme != "N-DS02" else "s", ms=4, color=col)
        axc.text(r.psi_1mq_hi + 0.008, yv, f"{r.psi_1mq:.3f}", fontsize=7, va="center", ha="left")
    axc.set_yticks(ypos); axc.set_yticklabels(shown)
    axc.set_xlim(0.27, 0.455); axc.set_ylim(-0.6, len(names) - 0.4)
    axc.set_xticks([0.30, 0.35, 0.40])
    axc.set_xlabel("missing fraction $1-q$")
    axc.set_title("MNAR collapse onset", x=-0.42, y=ty)
    fig.text(0.382, yb + hb + 0.078, "c", fontsize=10, fontweight="bold", va="top")

    # d: coverage of the nominal 90% interval
    cv = coverage(tables)
    axd = fig.add_axes([0.815, yb, 0.172, hb])
    ypos = np.arange(len(cv))[::-1]
    for yv, (_, r) in zip(ypos, cv.iterrows()):
        axd.plot([r["maximum"], r["clean"]], [yv, yv], color=EDGE, lw=1.2, zorder=1)
        axd.plot(r["clean"], yv, marker="o", ms=4.2, mfc="white", mec=NAVY, mew=1.0, zorder=3)
        axd.plot(r["maximum"], yv, marker="o", ms=4.2, color=VERM, zorder=3)
    axd.axvline(0.90, color=GREY, lw=0.7, ls=":")
    axd.set_yticks(ypos); axd.set_yticklabels(cv.method)
    axd.set_xlim(0.33, 1.0); axd.set_ylim(-0.6, len(cv) - 0.25)
    axd.set_xticks([0.4, 0.6, 0.9])
    axd.set_xlabel("coverage")
    axd.set_title("90% interval coverage", x=-0.73, y=ty)
    axd.plot([], [], ls="none", marker="o", ms=4.2, mfc="white", mec=NAVY, mew=1.0, label="clean")
    axd.plot([], [], ls="none", marker="o", ms=4.2, color=VERM, label="maximum severity")
    axd.legend(loc="lower left", bbox_to_anchor=(-1.02, 0.99), ncol=2, fontsize=7, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.0)
    fig.text(0.668, yb + hb + 0.078, "d", fontsize=10, fontweight="bold", va="top")
    if out is not None:
        fig.savefig(out)
    return fig, dict(example=e, collapse=cp, coverage=cv)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    root = Path(__file__).resolve().parents[1]
    data_dir = Path(sys.argv[1])
    tables = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "results" / "tables"
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig, shown = fig_framework(tables, data_dir, out / "fig1_framework.png")
    plt.close(fig)
    e = shown["example"]
    print("panel b: FD001 test engine", e["unit"], "| masked", int(e["miss"].sum()), "of", len(e["x"]))
    print(shown["collapse"].round(3).to_string())
    print(shown["coverage"].round(3).to_string())
    print("wrote", out / "fig1_framework.png")
