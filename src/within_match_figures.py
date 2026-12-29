#!/usr/bin/env python3
"""Manuscript figures for the within-match analysis (static PDF + PNG)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "data" / "within_match" / "results"
FIG = HERE / "manuscript_wm" / "figures"

# validated reference palette, slots 1-3 (all-pairs safe)
C_CTRL, C_UPS, C_BASE = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 2, "legend.frameon": False, "savefig.dpi": 300,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def band(ax, x, m, se, color, label):
    ax.plot(x, m, color=color, marker="o", ms=4, label=label)
    ax.fill_between(x, m - 1.96 * se, m + 1.96 * se, color=color, alpha=0.15, lw=0)


def fig1_gap():
    c = pd.read_csv(RES / "rq1_curve_deciles.csv")
    s = pd.read_csv(RES / "rq1_match_slopes.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9),
                               gridspec_kw=dict(width_ratios=[1.6, 1]))
    for up, col, lab in ((0, C_CTRL, "Controls"), (1, C_UPS, "Upsets")):
        d = c[c.upset == up]
        x = (d.tau_bin + 0.5) / 10
        band(a, x, d["mean"], d["sem"], col, lab)
        a.annotate(lab, (x.iloc[-1], d["mean"].iloc[-1]), xytext=(6, 0),
                   textcoords="offset points", color=INK, va="center")
    a.axhline(0, color=INK2, lw=0.8)
    a.set_xlabel(r"Normalised match time $\tau$")
    a.set_ylabel(r"Emergence gap $g=\Psi_{und}-\Psi_{fav}$ (nats)")
    a.set_title("(a) Gap trajectory, decile means ± 95% CI", loc="left", fontsize=9)
    a.set_xlim(0, 1.12)
    rng = np.random.default_rng(0)
    for i, (up, col) in enumerate(((0, C_CTRL), (1, C_UPS))):
        v = s.loc[s.upset == up, "beta"].dropna()
        b.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=10, color=col,
                  alpha=0.6, lw=0)
        b.errorbar(i + 0.32, v.mean(), yerr=1.96 * v.std() / np.sqrt(len(v)),
                   fmt="o", color=INK, ms=5, capsize=3, lw=1.2)
    b.axhline(0, color=INK2, lw=0.8)
    b.set_xticks([0, 1], ["Controls", "Upsets"])
    b.set_ylabel(r"Per-match slope $\hat\beta_m$ (nats / match)")
    b.set_title("(b) Per-match gap slopes", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "fig1_gap_trajectory")


def fig2_roles():
    c = pd.read_csv(RES / "rq4_curves.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, rl, t in zip(axs, ("underdog", "favourite"),
                         ("(a) Underdog", "(b) Favourite")):
        for up, col, lab in ((0, C_CTRL, "Controls"), (1, C_UPS, "Upsets")):
            d = c[(c.upset == up) & (c.role == rl)]
            x = (d.tau_bin + 0.5) / 10
            band(ax, x, d["mean"], d["sem"], col, lab)
        ax.set_title(f"{t} " + r"$\Psi^{(1)}(V_{all})$", loc="left", fontsize=9)
        ax.set_xlabel(r"Normalised match time $\tau$")
    axs[0].set_ylabel(r"$\Psi$ (nats)")
    axs[1].legend(loc="lower right")
    fig.tight_layout()
    save(fig, "fig2_role_trajectories")


def fig3_anchor():
    c = pd.read_csv(RES / "rq3_curves.csv")
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for who, col, lab in (("scoring", C_UPS, "Scoring team"),
                          ("conceding", C_CTRL, "Conceding team"),
                          ("baseline", C_BASE, "Random baseline")):
        d = c[c.who == who].sort_values("rel_t")
        ax.plot(d.rel_t, d["mean"], color=col, lw=2)
        ax.fill_between(d.rel_t, d["mean"] - 1.96 * d["sem"],
                        d["mean"] + 1.96 * d["sem"], color=col, alpha=0.15, lw=0)
        ax.annotate(lab, (d.rel_t.iloc[-1], d["mean"].iloc[-1]), xytext=(5, 0),
                    textcoords="offset points", color=INK, va="center", fontsize=8)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlim(-60, 22)
    ax.set_xlabel("Seconds before goal (window end)")
    ax.set_ylabel(r"$\Delta\Psi(V_{all})$ vs. $t=-60$ s (nats)")
    fig.tight_layout()
    save(fig, "fig3_goal_anchored")


def fig4_features():
    t = pd.read_csv(RES / "rq5_by_feature.csv")
    order = ["V_com", "V_dist", "V_fast", "V_cdist", "V_cvel", "V_all"]
    t = t.set_index("feature").loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    y = np.arange(len(t))
    ax.barh(y - 0.18, t.gap_g, height=0.34, color=C_UPS, label="Gap trend")
    ax.barh(y + 0.18, t.fav_g, height=0.34, color=C_CTRL, label="Favourite trend")
    ax.set_yticks(y, [f.replace("V_", "V$_{") + "}$" + f"  (q={q:.2f})"
                      for f, q in zip(t.feature, t.gap_q)])
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Hedges' g, upsets minus controls (per-match slope)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
    fig.tight_layout()
    save(fig, "fig4_by_feature")


def fig5_spec():
    S = pd.read_csv(RES / "robust_spec_curve.csv")
    feats = [("V_all", r"$V_{all}$"), ("V_cvel", r"$V_{clust,vel}$"),
             ("V_cdist", r"$V_{clust,dist}$")]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, (f, lab) in zip(axs, feats):
        s = S[S.feature == f].sort_values("hedges_g").reset_index(drop=True)
        sig = s.p_two < 0.05
        ax.scatter(s.index[~sig], s.hedges_g[~sig], s=7, color="#b3b3b3", lw=0,
                   label="p ≥ 0.05")
        ax.scatter(s.index[sig], s.hedges_g[sig], s=8, color=C_UPS, lw=0,
                   label="p < 0.05")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"{lab}: {sig.sum()}/{len(s)} significant", loc="left",
                     fontsize=9)
        ax.set_xlabel("Specification, sorted")
    axs[0].set_ylabel("Hedges' g (upset − control)")
    axs[2].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "fig5_spec_curve")


if __name__ == "__main__":
    for f in (fig1_gap, fig2_roles, fig3_anchor, fig4_features, fig5_spec):
        f()
    print("figures ->", FIG)
