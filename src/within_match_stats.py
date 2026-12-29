#!/usr/bin/env python3
"""
within_match_stats.py -- RQ1-RQ5 of the within-match research plan.

Reads data/within_match/{main,anchor,sens,meta}/ written by within_match.py
and writes tables (CSV + a JSON of headline numbers) to
data/within_match/results/.

Inference follows the plan (sec. 5.4): permutation of whole-match upset labels
(20,000 draws) for every match-level contrast, so within-match autocorrelation
is preserved. Mixed models and a match-fixed-effects within-estimator with
match-clustered standard errors are reported alongside.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
WM = HERE / "data" / "within_match"
RES = WM / "results"
N_PERM = 20_000
SEED = 20261222
PRIMARY = "V_all"
FEATURES = ["V_com", "V_dist", "V_cvel", "V_cdist", "V_all", "V_fast"]
LINEAR, NONLINEAR = ["V_com", "V_dist"], ["V_cvel", "V_cdist"]
H = {}                                  # headline numbers -> results/headline.json


# ===========================================================================
# loading
# ===========================================================================
def _load(kind):
    fs = sorted((WM / kind).glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def load():
    meta = pd.DataFrame([json.load(open(f)) for f in sorted((WM / "meta").glob("*.json"))])
    meta = meta[meta.status == "ok"].copy()
    meta["upset"] = (meta.outcome == "upset").astype(int)
    main, anchor, sens = _load("main"), _load("anchor"), _load("sens")
    for d in (main, anchor, sens):
        d["upset"] = (d.outcome == "upset").astype(int)
    return meta, main, anchor, sens


def gap_panel(main, feature):
    """Window-level panel of g = Psi_und - Psi_fav for one feature."""
    d = main[main.feature == feature]
    key = ["match_id", "upset", "competition", "period", "window_start",
           "t_end", "tau"]
    u = d[d.role == "underdog"].set_index(key)
    f = d[d.role == "favourite"].set_index(key)
    idx = u.index.intersection(f.index)
    g = pd.DataFrame({
        "psi_und": u.loc[idx, "psi"], "psi_fav": f.loc[idx, "psi"],
        "gd_und": u.loc[idx, "goal_diff"], "poss_und": u.loc[idx, "poss_share"],
        "frames_und": u.loc[idx, "n_frames"], "frames_fav": f.loc[idx, "n_frames"],
        "i_cross": u.loc[idx, "i_cross"],
    }).reset_index()
    g["g"] = g.psi_und - g.psi_fav
    g["dc_ic"] = 1.0 - np.exp(-2.0 * g.i_cross.clip(lower=0))
    return g.dropna(subset=["g"])


# ===========================================================================
# generic helpers
# ===========================================================================
def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5 or np.ptp(x[m]) == 0:
        return np.nan
    return np.polyfit(x[m], y[m], 1)[0]


def theil_sen(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan
    return stats.theilslopes(np.asarray(y)[m], np.asarray(x)[m])[0]


def late_minus_early(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return np.nanmean(y[x >= 2 / 3]) - np.nanmean(y[x < 1 / 3])


def hedges_g(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    d = (a.mean() - b.mean()) / sp
    return d * (1 - 3 / (4 * (na + nb) - 9))


def perm_diff(values, labels, n=N_PERM, seed=SEED):
    """Difference in means (label==1 minus label==0) with a two-sided and both
    one-sided permutation p-values over whole-match labels."""
    v = np.asarray(values, float)
    lab = np.asarray(labels, int)
    m = np.isfinite(v)
    v, lab = v[m], lab[m]
    obs = v[lab == 1].mean() - v[lab == 0].mean()
    rng = np.random.default_rng(seed)
    n1 = lab.sum()
    P = np.argsort(rng.random((n, len(v))), axis=1)[:, :n1]
    s1 = v[P].sum(1)
    null = s1 / n1 - (v.sum() - s1) / (len(v) - n1)
    return dict(diff=obs,
                p_two=(np.sum(np.abs(null) >= abs(obs)) + 1) / (n + 1),
                p_less=(np.sum(null <= obs) + 1) / (n + 1),
                p_greater=(np.sum(null >= obs) + 1) / (n + 1),
                null_sd=null.std())


def boot_ci(v, n=5000, seed=SEED):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    b = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return np.percentile(b, [2.5, 97.5])


def group_contrast(per_match, col, label="upset"):
    """Upset vs control contrast of a per-match statistic."""
    pm = per_match.dropna(subset=[col])
    a, b = pm.loc[pm[label] == 1, col], pm.loc[pm[label] == 0, col]
    pr = perm_diff(pm[col], pm[label])
    ca, cb = boot_ci(a), boot_ci(b)
    return dict(n_upset=len(a), n_control=len(b),
                mean_upset=a.mean(), ci_upset_lo=ca[0], ci_upset_hi=ca[1],
                mean_control=b.mean(), ci_control_lo=cb[0], ci_control_hi=cb[1],
                diff=pr["diff"], hedges_g=hedges_g(a, b),
                p_perm_two=pr["p_two"], p_perm_less=pr["p_less"],
                p_perm_greater=pr["p_greater"],
                p_upset_vs0=stats.wilcoxon(a).pvalue if len(a) > 5 else np.nan,
                p_control_vs0=stats.wilcoxon(b).pvalue if len(b) > 5 else np.nan,
                p_welch=stats.ttest_ind(a, b, equal_var=False).pvalue)


def mixed(formula, data, group="match_id", re_formula=None):
    try:
        m = smf.mixedlm(formula, data, groups=data[group],
                        re_formula=re_formula).fit(method="lbfgs", reml=True)
        return m
    except Exception as e:
        print("  mixedlm failed:", e)
        return None


def coef_rows(model, spec, terms):
    out = []
    if model is None:
        return out
    for t in terms:
        if t in model.params:
            ci = model.conf_int().loc[t]
            out.append(dict(spec=spec, term=t, coef=model.params[t],
                            se=model.bse[t], ci_lo=ci[0], ci_hi=ci[1],
                            p=model.pvalues[t], n_obs=int(model.nobs)))
    return out


def save(df, name):
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / f"{name}.csv", index=False)
    return df


# ===========================================================================
# descriptives
# ===========================================================================
def descriptives(meta, main):
    comp = (meta.groupby("competition")
                .agg(matches=("match_id", "size"), upsets=("upset", "sum"),
                     goals=("n_goals", "sum"))
                .reset_index().sort_values("matches", ascending=False))
    save(comp, "t0_sample_composition")
    v = main[(main.feature == PRIMARY)]
    windows = v.groupby("match_id").window_start.nunique()
    H["n_matches"] = int(len(meta))
    H["n_upsets"] = int(meta.upset.sum())
    H["n_controls"] = int(len(meta) - meta.upset.sum())
    H["n_goals"] = int(meta.n_goals.sum())
    H["n_red_card_matches"] = int(np.isfinite(meta.red_card_t.astype(float)).sum())
    H["windows_per_match_median"] = float(windows.median())
    H["window_valid_share"] = float(v.psi.notna().mean())
    lv = (main.groupby("feature").psi
              .agg(mean="mean", sd="std", share_pos=lambda s: (s > 0).mean())
              .reset_index())
    save(lv, "t0_psi_levels")


# ===========================================================================
# RQ1 -- temporal dynamics of the emergence gap
# ===========================================================================
def per_match_trends(g, col="g", fn=slope):
    return (g.groupby(["match_id", "upset"])
             .apply(lambda d: fn(d.tau.to_numpy(), d[col].to_numpy()))
             .rename("beta").reset_index())


def rq1(main, meta):
    g = gap_panel(main, PRIMARY)
    pm = per_match_trends(g)
    pm.to_csv(RES / "rq1_match_slopes.csv", index=False)
    rows = [dict(spec="primary: OLS slope of g on tau, V_all, l=1",
                 **group_contrast(pm, "beta"))]

    # pre-first-goal subsample: game state held at level
    first_goal = (g[g.gd_und != 0].groupby("match_id").tau.min())
    g0 = g.merge(first_goal.rename("tau_fg"), on="match_id", how="left")
    g0 = g0[(g0.tau_fg.isna()) | (g0.tau < g0.tau_fg)]
    span = g0.groupby("match_id").tau.agg(lambda t: t.max() - t.min())
    g0 = g0[g0.match_id.isin(span[span >= 0.25].index)]
    pm0 = per_match_trends(g0)
    rows.append(dict(spec="pre-first-goal windows only (score level; span>=0.25)",
                     **group_contrast(pm0, "beta")))
    G0 = g0

    # regulation only
    pmr = per_match_trends(g[g.period <= 2])
    rows.append(dict(spec="regulation periods only", **group_contrast(pmr, "beta")))
    # robust summaries
    rows.append(dict(spec="Theil-Sen slope",
                     **group_contrast(per_match_trends(g, fn=theil_sen), "beta")))
    rows.append(dict(spec="late-minus-early third",
                     **group_contrast(per_match_trends(g, fn=late_minus_early), "beta")))
    # coordinate micro variables (Sprint-3 convention)
    gc = g.copy()
    d = main[main.feature == PRIMARY]
    key = ["match_id", "period", "window_start"]
    uc = d[d.role == "underdog"].set_index(key).psi_c
    fc = d[d.role == "favourite"].set_index(key).psi_c
    gc = gc.set_index(key)
    gc["g"] = uc.reindex(gc.index) - fc.reindex(gc.index)
    rows.append(dict(spec="coordinate micro variables (psi_l1c)",
                     **group_contrast(per_match_trends(gc.reset_index()), "beta")))
    # no red-card matches
    ok = meta.loc[~np.isfinite(meta.red_card_t.astype(float)), "match_id"]
    rows.append(dict(spec="excluding matches with a red card",
                     **group_contrast(pm[pm.match_id.isin(ok)], "beta")))
    t = save(pd.DataFrame(rows), "rq1_gap_trend")
    H["rq1_primary"] = t.iloc[0].to_dict()
    H["rq1_prefirstgoal"] = t.iloc[1].to_dict()

    # mixed models and within-estimator
    co = []
    gg = g.copy()
    gg["poss_diff"] = 2 * gg.poss_und - 1
    m1 = mixed("g ~ upset * tau", gg)
    co += coef_rows(m1, "MixedLM random intercept", ["tau", "upset:tau", "upset"])
    m2 = mixed("g ~ upset * tau", gg, re_formula="~tau")
    co += coef_rows(m2, "MixedLM random intercept + slope", ["tau", "upset:tau"])
    m3 = mixed("g ~ upset * tau + gd_und + poss_diff", gg, re_formula="~tau")
    co += coef_rows(m3, "MixedLM + game state + possession",
                    ["tau", "upset:tau", "gd_und", "poss_diff"])
    fe = smf.ols("g ~ C(match_id) + tau + upset:tau + gd_und + poss_diff",
                 gg).fit(cov_type="cluster", cov_kwds={"groups": gg.match_id})
    co += coef_rows(fe, "Match FE, cluster-robust SE (within estimator)",
                    ["tau", "upset:tau", "gd_und", "poss_diff"])
    fe2 = smf.ols("g ~ C(match_id) + tau + upset:tau", gg).fit(
        cov_type="cluster", cov_kwds={"groups": gg.match_id})
    co += coef_rows(fe2, "Match FE, no game-state controls", ["tau", "upset:tau"])
    fe0 = smf.ols("g ~ C(match_id) + tau + upset:tau", G0).fit(
        cov_type="cluster", cov_kwds={"groups": G0.match_id})
    co += coef_rows(fe0, "Match FE, pre-first-goal windows (0-0 state)", ["tau", "upset:tau"])
    t2 = save(pd.DataFrame(co), "rq1_models")
    H["rq1_fe"] = t2[(t2.spec.str.startswith("Match FE, cluster")) &
                     (t2.term == "upset:tau")].iloc[0].to_dict()

    # decile curves for the figure
    g["tau_bin"] = np.minimum((g.tau * 10).astype(int), 9)
    curve = (g.groupby(["match_id", "upset", "tau_bin"]).g.mean().reset_index()
              .groupby(["upset", "tau_bin"]).g.agg(["mean", "sem", "count"]).reset_index())
    save(curve, "rq1_curve_deciles")
    return g, pm


# ===========================================================================
# RQ2 -- tipping point
# ===========================================================================
def binseg_one(x, min_size=12):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2 * min_size:
        return None, None
    cs, cs2 = np.cumsum(x), np.cumsum(x ** 2)
    best, arg = np.inf, None
    for c in range(min_size, n - min_size + 1):
        l1, l2 = c, n - c
        s1, s2 = cs[c - 1], cs[-1] - cs[c - 1]
        q1, q2 = cs2[c - 1], cs2[-1] - cs2[c - 1]
        cost = (q1 - s1 ** 2 / l1) + (q2 - s2 ** 2 / l2)
        if cost < best:
            best, arg = cost, c
    shift = x[arg:].mean() - x[:arg].mean()
    return arg, shift


def rq2(g, meta):
    rows = []
    for (mid, up), d in g.sort_values("tau").groupby(["match_id", "upset"]):
        c, shift = binseg_one(d.g.to_numpy())
        if c is None:
            continue
        sm = d.g.rolling(9, center=True, min_periods=5).mean().to_numpy()
        cross = np.where((sm[:-1] <= 0) & (sm[1:] > 0))[0]
        rows.append(dict(match_id=mid, upset=up, tau_star=d.tau.iloc[c],
                         shift=shift, up_shift=int(shift > 0),
                         first_overtake=(d.tau.iloc[cross[0] + 1]
                                         if len(cross) else np.nan)))
    cp = pd.DataFrame(rows).merge(meta[["match_id", "decisive_tau"]], on="match_id")
    cp.to_csv(RES / "rq2_changepoints.csv", index=False)
    u, c = cp[cp.upset == 1], cp[cp.upset == 0]
    out = []
    for col in ("tau_star", "first_overtake"):
        a, b = u[col].dropna(), c[col].dropna()
        out.append(dict(test=f"{col}: upset < control (Mann-Whitney, one-sided)",
                        n_upset=len(a), n_control=len(b),
                        median_upset=a.median(), median_control=b.median(),
                        stat=stats.mannwhitneyu(a, b, alternative="less").statistic,
                        p=stats.mannwhitneyu(a, b, alternative="less").pvalue,
                        p_perm=perm_diff(cp[col], cp.upset)["p_less"]))
    # direction of the break
    tab = pd.crosstab(cp.upset, cp.up_shift)
    out.append(dict(test="share of breaks where underdog gains (Fisher)",
                    n_upset=len(u), n_control=len(c),
                    median_upset=u.up_shift.mean(), median_control=c.up_shift.mean(),
                    stat=np.nan, p=stats.fisher_exact(tab.values)[1], p_perm=np.nan))
    # mean shift size
    pr = perm_diff(cp["shift"], cp.upset)
    out.append(dict(test="size of mean shift at break (perm)",
                    n_upset=len(u), n_control=len(c),
                    median_upset=u["shift"].mean(), median_control=c["shift"].mean(),
                    stat=pr["diff"], p=pr["p_two"], p_perm=pr["p_two"]))
    # relation to decisive goal, upsets only
    ud = u.dropna(subset=["decisive_tau"])
    rho = stats.spearmanr(ud.tau_star, ud.decisive_tau)
    lead = ud.tau_star - ud.decisive_tau
    out.append(dict(test="upsets: Spearman(tau*, decisive-goal tau)",
                    n_upset=len(ud), n_control=np.nan,
                    median_upset=rho.statistic, median_control=np.nan,
                    stat=rho.statistic, p=rho.pvalue, p_perm=np.nan))
    out.append(dict(test="upsets: tau* precedes decisive goal (sign test)",
                    n_upset=len(ud), n_control=np.nan,
                    median_upset=(lead < 0).mean(), median_control=np.nan,
                    stat=float((lead < 0).sum()),
                    p=stats.binomtest(int((lead < 0).sum()), len(lead), 0.5).pvalue,
                    p_perm=np.nan))
    t = save(pd.DataFrame(out), "rq2_tipping_point")
    H["rq2"] = t.to_dict(orient="records")
    return cp


# ===========================================================================
# RQ3 -- goal-anchored dynamics
# ===========================================================================
def rq3(anchor):
    a = anchor[anchor.feature == PRIMARY].copy()
    a["x"] = a.rel_t / 60.0                      # minutes, -1 .. 0
    seg = ["match_id", "upset", "goal_idx", "kind", "seg_end", "team", "role",
           "scorer_role", "is_scorer", "is_decisive"]
    sl = (a.groupby(seg).apply(lambda d: slope(d.x, d.psi)).rename("beta")
           .reset_index())
    # baseline: mean over the random draws, per goal and team
    gk = ["match_id", "upset", "goal_idx", "team", "role", "scorer_role",
          "is_scorer", "is_decisive"]
    goal = sl[sl.kind == "goal"].set_index(gk).beta.rename("beta_goal")
    base = (sl[sl.kind == "baseline"].groupby(gk).beta.mean()
              .rename("beta_base"))
    G = pd.concat([goal, base], axis=1).reset_index().dropna()
    G["delta"] = G.beta_goal - G.beta_base
    G.to_csv(RES / "rq3_goal_slopes.csv", index=False)

    def match_level(df, col):
        return df.groupby(["match_id", "upset"])[col].mean().reset_index()

    def signflip(v, n=N_PERM, seed=SEED):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        rng = np.random.default_rng(seed)
        s = rng.choice([-1, 1], (n, len(v)))
        null = (s * v).mean(1)
        return (np.sum(np.abs(null) >= abs(v.mean())) + 1) / (n + 1)

    rows = []
    for who, sub in (("scoring team", G[G.is_scorer]),
                     ("conceding team", G[~G.is_scorer])):
        for col, lab in (("beta_goal", "pre-goal slope"),
                         ("delta", "pre-goal minus baseline")):
            ml = match_level(sub, col)
            ci = boot_ci(ml[col])
            rows.append(dict(team=who, quantity=lab, n_goals=len(sub),
                             n_matches=len(ml), mean=ml[col].mean(),
                             ci_lo=ci[0], ci_hi=ci[1],
                             p_signflip=signflip(ml[col]),
                             p_wilcoxon=stats.wilcoxon(ml[col]).pvalue))
        # moderation by upset (match-label permutation)
        ml = match_level(sub, "delta")
        pr = perm_diff(ml.delta, ml.upset)
        rows.append(dict(team=who, quantity="pre-goal minus baseline: upset - control",
                         n_goals=len(sub), n_matches=len(ml), mean=pr["diff"],
                         ci_lo=np.nan, ci_hi=np.nan, p_signflip=pr["p_two"],
                         p_wilcoxon=np.nan))
    # who scores: underdog vs favourite goals
    for sr in ("underdog", "favourite"):
        sub = G[(G.is_scorer) & (G.scorer_role == sr)]
        ml = match_level(sub, "delta")
        if len(ml) > 5:
            ci = boot_ci(ml.delta)
            rows.append(dict(team=f"scoring team = {sr}",
                             quantity="pre-goal minus baseline", n_goals=len(sub),
                             n_matches=len(ml), mean=ml.delta.mean(), ci_lo=ci[0],
                             ci_hi=ci[1], p_signflip=signflip(ml.delta),
                             p_wilcoxon=stats.wilcoxon(ml.delta).pvalue))
    # decisive goals in upsets
    sub = G[(G.upset == 1) & G.is_decisive]
    for who, s2 in (("upset decisive goal: underdog (scorer)", sub[sub.is_scorer]),
                    ("upset decisive goal: favourite (conceder)", sub[~sub.is_scorer])):
        if len(s2) > 5:
            ci = boot_ci(s2.delta)
            rows.append(dict(team=who, quantity="pre-goal minus baseline",
                             n_goals=len(s2), n_matches=s2.match_id.nunique(),
                             mean=s2.delta.mean(), ci_lo=ci[0], ci_hi=ci[1],
                             p_signflip=signflip(s2.delta),
                             p_wilcoxon=stats.wilcoxon(s2.delta).pvalue))
    t = save(pd.DataFrame(rows), "rq3_goal_anchored")
    H["rq3"] = t.to_dict(orient="records")

    # mean trajectories for the figure (match-averaged, then across matches)
    a["who"] = np.where(a.kind == "baseline", "baseline",
                        np.where(a.is_scorer, "scoring", "conceding"))
    tr = (a.groupby(["match_id", "who", "rel_t"]).psi.mean().reset_index())
    # centre each trajectory on its value 60 s before the goal
    tr["psi_c"] = tr.psi - tr.groupby(["match_id", "who"]).psi.transform(
        lambda s: s.iloc[0])
    curve = (tr.groupby(["who", "rel_t"]).psi_c.agg(["mean", "sem", "count"])
               .reset_index())
    save(curve, "rq3_curves")

    # all-feature version of the headline test (for RQ5)
    return G


# ===========================================================================
# RQ4 -- disruption of the favourite
# ===========================================================================
def rq4(main, g):
    rows, co = [], []
    for rl in ("favourite", "underdog"):
        d = main[(main.feature == PRIMARY) & (main.role == rl)].dropna(subset=["psi"])
        pm = (d.groupby(["match_id", "upset"])
               .apply(lambda x: slope(x.tau, x.psi)).rename("beta").reset_index())
        rows.append(dict(quantity=f"{rl} Psi trend", **group_contrast(pm, "beta")))
        m = mixed("psi ~ upset * tau", d, re_formula="~tau")
        co += coef_rows(m, f"{rl}: MixedLM random intercept + slope",
                        ["tau", "upset:tau"])
        d = d.assign(poss=d.poss_share)
        fe = smf.ols("psi ~ C(match_id) + tau + upset:tau + goal_diff + poss",
                     d).fit(cov_type="cluster", cov_kwds={"groups": d.match_id})
        co += coef_rows(fe, f"{rl}: match FE + game state + possession",
                        ["tau", "upset:tau", "goal_diff", "poss"])
    # disruption coefficient
    pm = (g.dropna(subset=["dc_ic"]).groupby(["match_id", "upset"])
           .apply(lambda x: slope(x.tau, x.dc_ic)).rename("beta").reset_index())
    rows.append(dict(quantity="dc_ic trend", **group_contrast(pm, "beta")))
    lv = g.groupby(["match_id", "upset"]).dc_ic.mean().rename("beta").reset_index()
    rows.append(dict(quantity="dc_ic level (match mean)", **group_contrast(lv, "beta")))
    m = mixed("dc_ic ~ upset * tau", g.dropna(subset=["dc_ic"]))
    co += coef_rows(m, "dc_ic: MixedLM random intercept", ["tau", "upset", "upset:tau"])
    t = save(pd.DataFrame(rows), "rq4_disruption")
    save(pd.DataFrame(co), "rq4_models")
    H["rq4"] = t.to_dict(orient="records")

    # role-level decile curves
    d = main[main.feature == PRIMARY].dropna(subset=["psi"]).copy()
    d["tau_bin"] = np.minimum((d.tau * 10).astype(int), 9)
    curve = (d.groupby(["match_id", "upset", "role", "tau_bin"]).psi.mean()
              .reset_index().groupby(["upset", "role", "tau_bin"]).psi
              .agg(["mean", "sem"]).reset_index())
    save(curve, "rq4_curves")


# ===========================================================================
# RQ5 -- spatial signature
# ===========================================================================
def rq5(main, anchor, meta):
    rows, per_feat = [], {}
    for f in FEATURES:
        g = gap_panel(main, f)
        pm = per_match_trends(g)
        per_feat[f] = pm.set_index(["match_id", "upset"]).beta
        r = group_contrast(pm, "beta")
        fav = main[(main.feature == f) & (main.role == "favourite")].dropna(subset=["psi"])
        pf = (fav.groupby(["match_id", "upset"]).apply(lambda x: slope(x.tau, x.psi))
                 .rename("beta").reset_index())
        rf = group_contrast(pf, "beta")
        rows.append(dict(feature=f, linear=f in LINEAR + ["V_fast"],
                         gap_diff=r["diff"], gap_g=r["hedges_g"],
                         gap_p=r["p_perm_two"], gap_p_less=r["p_perm_less"],
                         fav_diff=rf["diff"], fav_g=rf["hedges_g"],
                         fav_p=rf["p_perm_two"]))
    t = pd.DataFrame(rows)
    t["gap_q"] = multipletests(t.gap_p, method="fdr_bh")[1]
    t["fav_q"] = multipletests(t.fav_p, method="fdr_bh")[1]

    # goal-anchored, per feature (scoring-team delta)
    for f in FEATURES:
        a = anchor[anchor.feature == f].copy()
        a["x"] = a.rel_t / 60
        sl = (a.groupby(["match_id", "goal_idx", "kind", "seg_end", "is_scorer"])
               .apply(lambda d: slope(d.x, d.psi)).rename("b").reset_index())
        gb = sl[sl.kind == "goal"].groupby(["match_id", "goal_idx", "is_scorer"]).b.mean()
        bb = sl[sl.kind == "baseline"].groupby(["match_id", "goal_idx", "is_scorer"]).b.mean()
        dlt = (gb - bb).rename("d").reset_index()
        for who, flag in (("scoring", True), ("conceding", False)):
            ml = dlt[dlt.is_scorer == flag].groupby("match_id").d.mean()
            t.loc[t.feature == f, f"anchor_{who}_delta"] = ml.mean()
            t.loc[t.feature == f, f"anchor_{who}_p"] = stats.wilcoxon(ml.dropna()).pvalue
    save(t, "rq5_by_feature")
    H["rq5"] = t.to_dict(orient="records")

    # linear vs non-linear: |g| contrast with match bootstrap
    B = pd.DataFrame(per_feat).reset_index()
    rng = np.random.default_rng(SEED)
    ids = B.match_id.unique()

    def absg(df, cols):
        return np.mean([abs(hedges_g(df.loc[df.upset == 1, c],
                                     df.loc[df.upset == 0, c])) for c in cols])
    obs = absg(B, NONLINEAR) - absg(B, LINEAR)
    boots = []
    for _ in range(2000):
        s = B.set_index("match_id").loc[rng.choice(ids, len(ids))].reset_index()
        if s.upset.nunique() == 2:
            boots.append(absg(s, NONLINEAR) - absg(s, LINEAR))
    ci = np.percentile(boots, [2.5, 97.5])
    lin = pd.DataFrame([dict(contrast="mean |g| non-linear minus linear (gap trend)",
                             estimate=obs, ci_lo=ci[0], ci_hi=ci[1],
                             p_boot=2 * min(np.mean(np.array(boots) <= 0),
                                            np.mean(np.array(boots) >= 0)))])
    save(lin, "rq5_linear_vs_nonlinear")
    H["rq5_lin_vs_nonlin"] = lin.iloc[0].to_dict()

    # random forest on match-level trajectory summaries
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score
    X = []
    for f in FEATURES:
        g = gap_panel(main, f)
        s = g.groupby("match_id").apply(lambda d: pd.Series({
            f"{f}_gap_slope": slope(d.tau, d.g), f"{f}_gap_mean": d.g.mean(),
            f"{f}_fav_slope": slope(d.tau, d.psi_fav),
            f"{f}_und_slope": slope(d.tau, d.psi_und),
            f"{f}_dc_slope": slope(d.tau, d.dc_ic)}))
        X.append(s)
    X = pd.concat(X, axis=1).reset_index().merge(meta[["match_id", "upset"]])
    X = X.dropna()
    y = X.upset.to_numpy()
    Xm = X.drop(columns=["match_id", "upset"]).to_numpy()

    def cv_auc(yy, seed):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        rf = RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced",
                                    random_state=seed, n_jobs=-1)
        p = cross_val_predict(rf, Xm, yy, cv=cv, method="predict_proba")[:, 1]
        return roc_auc_score(yy, p)
    aucs = [cv_auc(y, s) for s in range(10)]
    null = [cv_auc(np.random.default_rng(1000 + i).permutation(y), i)
            for i in range(200)]
    rf = RandomForestClassifier(1000, min_samples_leaf=3, class_weight="balanced",
                                random_state=0, n_jobs=-1).fit(Xm, y)
    imp = (pd.Series(rf.feature_importances_,
                     index=X.drop(columns=["match_id", "upset"]).columns)
             .sort_values(ascending=False).rename("mdi").reset_index())
    save(imp, "rq5_rf_importance")
    rfres = pd.DataFrame([dict(n=len(y), n_upset=int(y.sum()),
                               auc_mean=np.mean(aucs), auc_sd=np.std(aucs),
                               null_mean=np.mean(null), null_95=np.percentile(null, 95),
                               p_perm=(np.sum(np.array(null) >= np.mean(aucs)) + 1) / 201)])
    save(rfres, "rq5_rf")
    H["rq5_rf"] = rfres.iloc[0].to_dict()


# ===========================================================================
# robustness: W/k grid and 324-cell specification curve
# ===========================================================================
def robustness(main, sens, meta):
    # put the production (60,4) grid on the same 30-s step as sens
    m = main[main.feature.isin(["V_all", "V_cvel", "V_cdist"])
             & (main.window_start % 30 == 0)].copy()
    m["W"], m["k"] = 60, 4
    cols = ["match_id", "upset", "role", "period", "W", "k", "window_start",
            "tau", "feature", "psi"]
    S = pd.concat([m[cols], sens[cols]], ignore_index=True)
    key = ["match_id", "upset", "period", "W", "k", "window_start", "tau", "feature"]
    u = S[S.role == "underdog"].set_index(key).psi
    f = S[S.role == "favourite"].set_index(key).psi
    G = (u - f).rename("g").dropna().reset_index()
    red = set(meta.loc[np.isfinite(meta.red_card_t.astype(float)), "match_id"])

    summaries = {"OLS slope": slope, "Theil-Sen": theil_sen,
                 "late-minus-early": late_minus_early}
    outlier_rules = ["none", "trim |z|>4 windows", "drop red-card matches"]
    samples = ["all periods", "regulation only"]
    rows = []
    for (feat, W, k), d in G.groupby(["feature", "W", "k"]):
        for samp in samples:
            ds = d if samp == "all periods" else d[d.period <= 2]
            for rule in outlier_rules:
                dd = ds
                if rule.startswith("trim"):
                    z = (dd.g - dd.g.mean()) / dd.g.std()
                    dd = dd[z.abs() <= 4]
                elif rule.startswith("drop"):
                    dd = dd[~dd.match_id.isin(red)]
                for sname, fn in summaries.items():
                    pm = (dd.groupby(["match_id", "upset"])
                            .apply(lambda x: fn(x.tau.to_numpy(), x.g.to_numpy()))
                            .rename("beta").reset_index())
                    pr = perm_diff(pm.beta, pm.upset, n=2000)
                    a = pm.loc[pm.upset == 1, "beta"]
                    b = pm.loc[pm.upset == 0, "beta"]
                    rows.append(dict(feature=feat, W=W, k=k, sample=samp,
                                     outliers=rule, summary=sname,
                                     diff=pr["diff"], hedges_g=hedges_g(a, b),
                                     p_two=pr["p_two"], p_less=pr["p_less"]))
    sc = save(pd.DataFrame(rows), "robust_spec_curve")
    H["spec_curve"] = dict(
        n_specs=len(sc), share_negative=float((sc["diff"] < 0).mean()),
        share_p05_two=float((sc.p_two < 0.05).mean()),
        share_p05_less=float((sc.p_less < 0.05).mean()),
        median_g=float(sc.hedges_g.median()),
        primary_cells=sc[(sc.feature == "V_all") & (sc.summary == "OLS slope")
                         & (sc.outliers == "none") & (sc.sample == "all periods")]
        [["W", "k", "hedges_g", "p_two"]].to_dict(orient="records"))

    # placebo: role-swap within control matches, and random-label null centre
    rng = np.random.default_rng(SEED)
    gp = gap_panel(main, PRIMARY)
    pm = per_match_trends(gp)
    plac = []
    for i in range(1000):
        lab = rng.permutation(pm.upset.to_numpy())
        a, b = pm.beta[lab == 1], pm.beta[lab == 0]
        plac.append(hedges_g(a, b))
    obs = hedges_g(pm.beta[pm.upset == 1], pm.beta[pm.upset == 0])
    H["placebo"] = dict(obs_g=obs, placebo_mean=float(np.mean(plac)),
                        placebo_sd=float(np.std(plac)),
                        share_more_extreme=float(np.mean(np.abs(plac) >= abs(obs))))


# ===========================================================================
# measurement validation: Cheng et al. possession correlation
# ===========================================================================
def cheng_check(main):
    rows = []
    for f in FEATURES:
        d = main[main.feature == f].dropna(subset=["psi"])
        mm = d.groupby(["match_id", "role"]).agg(psi=("psi", "mean"),
                                                 poss=("poss_share", "mean")).unstack()
        dpsi = mm["psi"]["underdog"] - mm["psi"]["favourite"]
        dposs = mm["poss"]["underdog"] - mm["poss"]["favourite"]
        r = stats.pearsonr(dpsi, dposs)
        # within-match: window-level correlation, averaged over matches
        w = (d.groupby(["match_id", "role"])
              .apply(lambda x: stats.pearsonr(x.psi, x.poss_share)[0]
                     if x.poss_share.std() > 0 else np.nan))
        rows.append(dict(feature=f, between_match_R=r.statistic,
                         between_match_p=r.pvalue, n=len(dpsi),
                         within_match_mean_r=w.mean(),
                         within_match_p=stats.wilcoxon(w.dropna()).pvalue))
    t = save(pd.DataFrame(rows), "validation_cheng_possession")
    H["cheng_check"] = t.to_dict(orient="records")


# ===========================================================================

# ===========================================================================
# extras: game-state decomposition by feature; goal play patterns
# ===========================================================================
def gamestate_by_feature(main):
    rows = []
    for f in ["V_all", "V_dist", "V_fast", "V_com", "V_cvel", "V_cdist"]:
        g = gap_panel(main, f)
        g["poss_diff"] = 2 * g.poss_und - 1
        for spec, form in [("FE, no controls", "g ~ C(match_id) + tau + upset:tau"),
                           ("FE + score + possession",
                            "g ~ C(match_id) + tau + upset:tau + gd_und + poss_diff"),
                           ("FE + score only",
                            "g ~ C(match_id) + tau + upset:tau + gd_und")]:
            m = smf.ols(form, g).fit(cov_type="cluster", cov_kwds={"groups": g.match_id})
            rows.append(dict(feature=f, spec=spec, coef=m.params["upset:tau"],
                             se=m.bse["upset:tau"], p=m.pvalues["upset:tau"]))
        fg = g[g.gd_und != 0].groupby("match_id").tau.min().rename("fg")
        g0 = g.merge(fg, on="match_id", how="left")
        g0 = g0[g0.fg.isna() | (g0.tau < g0.fg)]
        m = smf.ols("g ~ C(match_id) + tau + upset:tau", g0).fit(
            cov_type="cluster", cov_kwds={"groups": g0.match_id})
        rows.append(dict(feature=f, spec="FE, pre-first-goal windows (0-0)",
                         coef=m.params["upset:tau"], se=m.bse["upset:tau"],
                         p=m.pvalues["upset:tau"]))
        m = smf.ols("g ~ C(match_id) + tau + upset:tau + poss_diff", g0).fit(
            cov_type="cluster", cov_kwds={"groups": g0.match_id})
        rows.append(dict(feature=f, spec="FE, pre-first-goal + possession",
                         coef=m.params["upset:tau"], se=m.bse["upset:tau"],
                         p=m.pvalues["upset:tau"]))
        r = smf.ols("g ~ C(match_id) + gd_und + poss_diff", g).fit()
        g["gr"] = r.resid
        c = group_contrast(per_match_trends(g, col="gr"), "beta")
        rows.append(dict(feature=f, spec="perm on slopes of score/possession-residualised g",
                         coef=c["diff"], se=np.nan, p=c["p_perm_two"], g=c["hedges_g"]))
    t = save(pd.DataFrame(rows), "rq1_gamestate_by_feature")
    H["gamestate_by_feature"] = t.to_dict(orient="records")


def goal_patterns(meta):
    import within_match as W
    W.init()
    rows, fg = [], []
    for mid in meta.match_id:
        r = W.P.roles()[int(mid)]
        M = W.match_events(mid)
        gl = W.goals_of(M)
        tot = sum(M["period_len"].values())
        fg.append(dict(match_id=mid, first_goal_tau=gl[0][2] / tot if gl else np.nan))
        for e in W.P.read_events(mid):
            if e["type"]["name"] == "Shot" and e["shot"]["outcome"]["name"] == "Goal":
                rows.append(dict(match_id=mid, outcome=r["outcome"],
                                 scorer="underdog" if e["team"]["name"] == r["underdog"] else "favourite",
                                 pattern=e["play_pattern"]["name"],
                                 shot_type=e["shot"]["type"]["name"]))
    g = pd.DataFrame(rows)
    g["set_piece"] = (g.pattern.isin(["From Corner", "From Free Kick", "From Throw In"])
                      | g.shot_type.isin(["Penalty", "Free Kick"]))
    g["counter"] = g.pattern.eq("From Counter")
    save(g, "goal_play_patterns")
    tab = g.groupby("scorer")[["set_piece", "counter"]].mean()
    H["goal_patterns"] = dict(tab.to_dict(), n=g.scorer.value_counts().to_dict(),
                              fisher_p_set_piece=stats.fisher_exact(
                                  pd.crosstab(g.scorer, g.set_piece).values)[1])
    cp = pd.read_csv(RES / "rq2_changepoints.csv").merge(pd.DataFrame(fg), on="match_id")
    m = smf.ols("tau_star ~ upset + first_goal_tau", cp.dropna()).fit()
    H["rq2_firstgoal"] = dict(coef_upset=m.params["upset"], p_upset=m.pvalues["upset"],
                              median_fg=cp.groupby("upset").first_goal_tau.median().to_dict())


def run_extras():
    meta, main, anchor, sens = load()
    gamestate_by_feature(main)
    goal_patterns(meta)
    old = json.load(open(RES / "headline.json"))
    old.update(H)
    json.dump(old, open(RES / "headline.json", "w"), indent=2, default=float)


def run_partial():
    meta, main, anchor, sens = load()
    descriptives(meta, main)
    g, pm = rq1(main, meta)
    rq5(main, anchor, meta)
    robustness(main, sens, meta)
    cheng_check(main)
    old = json.load(open(RES / "headline.json")) if (RES / "headline.json").exists() else {}
    old.update(H)
    json.dump(old, open(RES / "headline.json", "w"), indent=2, default=float)


def run():
    RES.mkdir(parents=True, exist_ok=True)
    meta, main, anchor, sens = load()
    print(f"[stats] {len(meta)} matches, {meta.upset.sum()} upsets; "
          f"{len(main):,} main rows, {len(anchor):,} anchor rows, {len(sens):,} sens rows")
    descriptives(meta, main)
    print("[stats] RQ1"); g, pm = rq1(main, meta)
    print("[stats] RQ2"); rq2(g, meta)
    print("[stats] RQ3"); rq3(anchor)
    print("[stats] RQ4"); rq4(main, g)
    print("[stats] RQ5"); rq5(main, anchor, meta)
    print("[stats] robustness"); robustness(main, sens, meta)
    print("[stats] Cheng possession check"); cheng_check(main)
    print("[stats] extras"); gamestate_by_feature(main); goal_patterns(meta)
    json.dump(H, open(RES / "headline.json", "w"), indent=2, default=float)
    print(f"[stats] wrote {RES}")


if __name__ == "__main__":
    import sys
    if "--extras" in sys.argv:
        run_extras()
    elif "--partial" in sys.argv:
        run_partial()
    else:
        run()
