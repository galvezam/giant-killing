#!/usr/bin/env python3
"""
within_match.py -- Giant Killing, new direction: within-match causal emergence
==============================================================================

Implements the empirical strategy of "Giant Killing as a Natural Experiment in
Asymmetric Competition: A Within-Match Causal Emergence Analysis" (research
plan, 13 Sep 2026), following the within-match design of Cheng, Chang & Doya
(2025, Entropy 27:224).

This module reuses the estimator, macro features and role map of pipeline.py
unchanged, and replaces the tracking reconstruction. Four defects in the
pilot reconstruction are fixed here (see `--stage audit`):

  1. Coordinate frame. StatsBomb 360 freeze-frame locations are expressed in
     the frame of the team performing the event (always attacking left to
     right). The pilot never mapped them to a fixed frame, so a team's
     coordinates were reflected (x -> 120-x, y -> 80-y) every time the acting
     team changed. Here every location is mapped to the home team's frame.
  2. Team assignment. `teammate` is relative to the ACTOR of the event, not the
     possession team. The pilot used the possession team, mis-assigning both
     teams in ~21% of frames.
  3. Match clock. Both pilot clock formulas collide at half-time (`minute`
     restarts at 45 in period 2, so first-half stoppage time overlaps the
     start of the second half). Here each period is reconstructed on its own
     grid from the period-relative `timestamp`, and windows never span a
     period boundary. Elapsed match time concatenates the periods.
  4. Same-instant frames. Several events can share a timestamp (pass and
     receipt), each with its own freeze frame of the same instant; ~63% of
     frames share their timestamp. Pooling them (as the pilot did, numbering
     players within each whole second) puts the same player in several slots.
     Here one frame per team and instant is kept, the one showing most of that
     team's players.

Player identity: 360 frames are anonymous. Visible outfielders are linked to
ten persistent slots per team by Hungarian assignment on distance to each
slot's last observed position (Penn et al. 2023, sec. 5.2, without the ARMAX
predictor), then each slot is linearly interpolated onto a 1 Hz grid within
the period.

Stages
------
  audit     quantify the three reconstruction defects on the corpus
  compute   Psi on the sliding grid, goal-anchored windows and random
            baselines, plus sensitivity grids  -> data/within_match/
  stats     RQ1-RQ5 and robustness              -> data/within_match/results/

    python within_match.py --stage compute --jobs 7
    python within_match.py --stage stats
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as P  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = HERE.parent
OUT = HERE / "data" / "within_match"

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
PERIODS = (1, 2, 3, 4)          # regulation + extra time; shoot-outs excluded
N_SLOTS = 10
NEW_SLOT_COST = 25.0            # metres: open a fresh slot rather than link
W_MAIN, K_MAIN, STEP_MAIN = 60, 4, 10
FEATURES = list(P.Config.MACRO_FEATURES)
ANCHOR_LEN = 60                 # seconds of pre-goal trajectory
N_BASELINE = 3                  # random baseline trajectories per goal
BASELINE_CLEAR = 120            # baseline must end >= this far from any goal
SENS_GRID = [(30, 4), (90, 4), (60, 3), (60, 7), (60, 10)]
SENS_FEATURES = ["V_all", "V_cvel", "V_cdist"]


def init():
    if P.CFG is None:
        P.CFG = P.Config(ROOT)
    P.Config.CLOCK_MODE = "corrected"


# ===========================================================================
# 1. events, goals, cards, possession on a period-relative clock
# ===========================================================================
def _ts(e) -> float:
    h, m, s = e["timestamp"].split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def match_events(mid):
    ev = P.read_events(mid)
    home, away = P.match_teams(mid)
    if not ev or home is None:
        return None
    rows = []
    for e in ev:
        if e["period"] not in PERIODS:
            continue
        rows.append(dict(
            id=e["id"], idx=e["index"], period=e["period"], ts=_ts(e),
            type=e["type"]["name"], team=(e.get("team") or {}).get("name"),
            poss=(e.get("possession_team") or {}).get("name"),
            shot_outcome=(e.get("shot") or {}).get("outcome", {}).get("name"),
            card=((e.get("bad_behaviour") or {}).get("card", {}).get("name")
                  or (e.get("foul_committed") or {}).get("card", {}).get("name")),
        ))
    d = pd.DataFrame(rows).sort_values("idx").reset_index(drop=True)
    dur = d.groupby("period").ts.max()
    offset = dur.cumsum().shift(fill_value=0.0)
    d["t_el"] = d.ts + d.period.map(offset)
    return dict(ev=d, home=home, away=away,
                period_len=dur.to_dict(), period_off=offset.to_dict())


def goals_of(M):
    """[(period, ts, t_el, scoring_team)] -- own goals credited correctly."""
    d, home, away = M["ev"], M["home"], M["away"]
    other = {home: away, away: home}
    out = []
    for r in d.itertuples():
        if r.type == "Shot" and r.shot_outcome == "Goal":
            out.append((r.period, r.ts, r.t_el, r.team))
        elif r.type == "Own Goal Against":
            out.append((r.period, r.ts, r.t_el, other.get(r.team)))
    return sorted(out, key=lambda g: g[2])


def first_red(M):
    d = M["ev"]
    red = d[d.card.isin(P.Config.RED_CARDS)]
    return float(red.t_el.min()) if len(red) else np.inf


# ===========================================================================
# 2. reconstruction: fixed frame, actor-relative teams, Hungarian slots
# ===========================================================================
def frame_obs(mid, M):
    """Freeze frames -> DataFrame(period, ts, t_el, team, x, y) in the HOME
    team's frame, team assigned relative to the event actor, keepers out."""
    fr = P.read_360(mid)
    if not fr:
        return None
    d, home, away = M["ev"], M["home"], M["away"]
    other = {home: away, away: home}
    look = d.set_index("id")[["period", "ts", "t_el", "team"]]
    rows = []
    for f in fr:
        uid = f["event_uuid"]
        if uid not in look.index:
            continue
        per, ts, tel, actor = look.loc[uid]
        if actor not in other:
            continue
        flip = actor != home
        for p in f["freeze_frame"]:
            if p["keeper"]:
                continue
            x, y = p["location"]
            if flip:
                x, y = 120.0 - x, 80.0 - y
            rows.append((uid, per, ts, tel,
                         actor if p["teammate"] else other[actor], x, y))
    d = pd.DataFrame(rows, columns=["eid", "period", "ts", "t_el", "team", "x", "y"])
    # Several events can share one timestamp (e.g. a pass and its receipt),
    # each with its own freeze frame of the same instant. Pooling them would
    # put the same player in the frame twice; keep, per team and instant, the
    # single frame that shows the most of that team's players.
    n = d.groupby(["period", "ts", "team", "eid"]).size().rename("n").reset_index()
    keep = (n.sort_values(["n", "eid"], ascending=[False, True])
              .drop_duplicates(["period", "ts", "team"]))
    return d.merge(keep[["period", "ts", "team", "eid"]],
                   on=["period", "ts", "team", "eid"])


def link_slots(obs: pd.DataFrame):
    """One team, one period -> list of (ts, slot, x, y) via Hungarian linking."""
    last = np.full((N_SLOTS, 2), np.nan)
    recs = []
    for ts, g in obs.groupby("ts", sort=True):
        xy = g[["x", "y"]].to_numpy()[:N_SLOTS]
        seen = np.isfinite(last[:, 0])
        C = np.full((len(xy), N_SLOTS), NEW_SLOT_COST)
        if seen.any():
            C[:, seen] = np.sqrt(((xy[:, None, :] - last[None, seen, :]) ** 2).sum(-1))
        r, c = linear_sum_assignment(C)
        last[c] = xy[r]
        recs.extend((ts, int(s), *xy[i]) for i, s in zip(r, c))
    return recs


def reconstruct(mid, M, obs):
    """-> {period: {team: dict(pos, vel, macro, n_obs)}} on a 1 Hz grid
    (grid index = whole seconds since period start)."""
    out = {}
    t_red = first_red(M)
    for per, plen in M["period_len"].items():
        T = int(np.floor(plen)) + 1
        grid = np.arange(T, dtype=float)
        red_idx = (int(np.ceil(t_red - M["period_off"][per]))
                   if np.isfinite(t_red) else T)
        out[per] = {}
        for tm in (M["home"], M["away"]):
            o = obs[(obs.period == per) & (obs.team == tm)]
            if o.ts.nunique() < 10:
                continue
            recs = pd.DataFrame(link_slots(o), columns=["ts", "slot", "x", "y"])
            pos = np.full((T, N_SLOTS, 2), np.nan)
            for s, g in recs.groupby("slot"):
                g = g.drop_duplicates("ts")
                if len(g) < 2:
                    continue
                inr = (grid >= g.ts.min()) & (grid <= g.ts.max())
                pos[:, s, 0] = np.where(inr, np.interp(grid, g.ts, g.x), np.nan)
                pos[:, s, 1] = np.where(inr, np.interp(grid, g.ts, g.y), np.nan)
            if 0 <= red_idx < T:                 # match is 10 v 11 from here
                pos[max(red_idx, 0):] = np.nan
            elif red_idx < 0:
                pos[:] = np.nan
            vel = np.full_like(pos, np.nan)
            vel[1:] = np.diff(pos, axis=0)
            n_obs = np.bincount(np.floor(o.ts.unique()).astype(int).clip(0, T - 1),
                                minlength=T)
            out[per][tm] = dict(pos=pos, vel=vel, n_obs=n_obs,
                                macro=P.macro_features(pos, vel))
    return out


def possession_series(M, per, T):
    """Per-second possession team (forward-filled) within one period."""
    d = M["ev"][M["ev"].period == per]
    sec = np.floor(d.ts.to_numpy()).astype(int).clip(0, T - 1)
    s = pd.Series(d.poss.to_numpy(), index=sec)
    s = s[~s.index.duplicated(keep="last")].reindex(range(T)).ffill().bfill()
    return s.to_numpy()


# ===========================================================================
# 3. Psi for one window, both teams
# ===========================================================================
def psi_window(rec, s, W, k, feats):
    res, meta = P.window_terms(rec["pos"], rec["macro"], s, orders=(1,), k=k,
                               features=feats, window=W, lag=1, seed=0)
    return res, meta


def _row(res, meta, f):
    r = res.get(f, {})
    return dict(psi=r.get("psi_l1", np.nan), psi_c=r.get("psi_l1c", np.nan),
                I_macro=r.get("I_macro", np.nan),
                I_micro=r.get("I_micro_l1", np.nan), n_eff=meta["n_eff"])


def score_at(goals, t_el, team):
    f = sum(1 for g in goals if g[2] <= t_el and g[3] == team)
    a = sum(1 for g in goals if g[2] <= t_el and g[3] != team)
    return f - a


# ===========================================================================
# 4. per-match computation
# ===========================================================================
def compute_match(mid, overwrite=False):
    init()
    mid = int(mid)
    paths = {k: OUT / k / f"{mid}.parquet" for k in ("main", "anchor", "sens")}
    if not overwrite and all(p.exists() for p in paths.values()):
        return dict(match_id=mid, status="skipped_exists")
    t0 = time.time()
    role = P.roles().get(mid)
    if role is None:
        return dict(match_id=mid, status="no_role")
    M = match_events(mid)
    if M is None:
        return dict(match_id=mid, status="no_events")
    obs = frame_obs(mid, M)
    if obs is None or obs.empty:
        return dict(match_id=mid, status="no_360")
    B = reconstruct(mid, M, obs)
    goals = goals_of(M)
    und, fav = role["underdog"], role["favourite"]
    total = sum(M["period_len"].values())
    base = dict(match_id=mid, outcome=role["outcome"],
                competition=role["competition"], underdog=und, favourite=fav)

    # ---------------- main sliding grid (W=60, k=4, step 10 s) --------------
    main = []
    for per, teams in B.items():
        if und not in teams or fav not in teams:
            continue
        T = teams[und]["pos"].shape[0]
        poss = possession_series(M, per, T)
        off = M["period_off"][per]
        for s in range(0, T - W_MAIN + 1, STEP_MAIN):
            t_end = off + s + W_MAIN - 1
            w_poss = poss[s:s + W_MAIN]
            res = {}
            for tm in (und, fav):
                res[tm] = psi_window(teams[tm], s, W_MAIN, K_MAIN, FEATURES)
            # cross-team information on V_t' (disruption)
            dcs = {}
            _, tp = P.window_indices(s, W_MAIN, 1)
            for f in FEATURES:
                Vu = teams[und]["macro"][f][tp]
                Vf = teams[fav]["macro"][f][tp]
                m = np.all(np.isfinite(Vu), 1) & np.all(np.isfinite(Vf), 1)
                if m.sum() >= P.Config.MIN_SAMPLES:
                    dcs[f] = P.ksg_mi(P.zscore(Vu[m]), P.zscore(Vf[m]), K_MAIN)
                else:
                    dcs[f] = np.nan
            for tm, rl in ((und, "underdog"), (fav, "favourite")):
                fres, meta = res[tm]
                nobs = int(teams[tm]["n_obs"][s:s + W_MAIN].sum())
                for f in FEATURES:
                    main.append(dict(
                        base, team=tm, role=rl, period=per, window_start=s,
                        t_end=t_end, tau=t_end / total, feature=f,
                        n_frames=nobs, poss_share=float(np.mean(w_poss == tm)),
                        goal_diff=score_at(goals, off + s, tm),
                        i_cross=dcs[f], **_row(fres, meta, f)))

    # ---------------- goal-anchored + random baselines ----------------------
    anchor = []
    rng = np.random.default_rng(mid)
    gl = [g for g in goals if g[0] in B]
    fs = [g for g in goals if g[3] == role["underdog"]]
    n_und, n_fav = len(fs), len(goals) - len(fs)
    # decisive goal: the winner's (loser_goals + 1)-th goal
    winner = und if n_und > n_fav else fav if n_fav > n_und else None
    decisive = None
    if winner:
        wg = [g for g in goals if g[3] == winner]
        decisive = wg[min(n_und, n_fav)][2]
    for gi, (per, ts, tel, scorer) in enumerate(gl):
        teams = B[per]
        if und not in teams or fav not in teams:
            continue
        T = teams[und]["pos"].shape[0]
        g_end = int(np.floor(ts))
        segs = [("goal", g_end)]
        others = [g[1] for g in goals if g[0] == per]
        lo, hi = W_MAIN + ANCHOR_LEN - 1, T - 1
        cand = [e for e in range(lo, hi + 1)
                if all(abs(e - o) >= BASELINE_CLEAR for o in others)]
        if cand:
            for b in rng.choice(cand, size=min(N_BASELINE, len(cand)),
                                replace=False):
                segs.append(("baseline", int(b)))
        for kind, e_end in segs:
            for j in range(ANCHOR_LEN + 1):
                s = e_end - j - W_MAIN + 1
                if s < 0 or s + W_MAIN > T:
                    continue
                for tm in (und, fav):
                    fres, meta = psi_window(teams[tm], s, W_MAIN, K_MAIN, FEATURES)
                    for f in FEATURES:
                        anchor.append(dict(
                            base, goal_idx=gi, kind=kind, period=per,
                            seg_end=e_end, rel_t=-j, team=tm,
                            role="underdog" if tm == und else "favourite",
                            scorer_role="underdog" if scorer == und else "favourite",
                            is_scorer=tm == scorer,
                            is_decisive=bool(decisive is not None
                                             and abs(tel - decisive) < 1e-6),
                            goal_tau=tel / total, feature=f,
                            **_row(fres, meta, f)))

    # ---------------- sensitivity grid --------------------------------------
    sens = []
    for per, teams in B.items():
        if und not in teams or fav not in teams:
            continue
        T = teams[und]["pos"].shape[0]
        off = M["period_off"][per]
        for (W, k) in SENS_GRID:
            for s in range(0, T - W + 1, 30):
                t_end = off + s + W - 1
                for tm, rl in ((und, "underdog"), (fav, "favourite")):
                    fres, meta = psi_window(teams[tm], s, W, k, SENS_FEATURES)
                    for f in SENS_FEATURES:
                        sens.append(dict(base, team=tm, role=rl, period=per,
                                         W=W, k=k, window_start=s, t_end=t_end,
                                         tau=t_end / total, feature=f,
                                         **_row(fres, meta, f)))

    for key, rows in (("main", main), ("anchor", anchor), ("sens", sens)):
        paths[key].parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(paths[key], index=False)

    # match-level metadata
    meta = dict(base, home=M["home"], away=M["away"],
                n_goals=len(goals), goals_und=n_und, goals_fav=n_fav,
                decisive_tau=(decisive / total) if decisive else np.nan,
                red_card_t=first_red(M), total_sec=total,
                periods=sorted(B), n_frames_360=int(obs.groupby(["period", "ts"]).ngroups),
                fav_rank=role["fav_rank"], und_rank=role["und_rank"],
                seconds=round(time.time() - t0, 1), status="ok",
                rows_main=len(main), rows_anchor=len(anchor), rows_sens=len(sens))
    (OUT / "meta").mkdir(parents=True, exist_ok=True)
    json.dump(meta, open(OUT / "meta" / f"{mid}.json", "w"), default=str)
    return meta


def corpus_ids():
    init()
    R = P.roles()
    have = P.local_360_ids()
    ev = {int(p.stem) for p in P.CFG.sb_events.glob("*.json")}
    return sorted(m for m in R if m in have and m in ev)


def stage_compute(jobs=7, limit=None, overwrite=False, ids=None):
    from joblib import Parallel, delayed
    ids = ids or corpus_ids()
    if limit:
        ids = ids[:limit]
    print(f"[compute] {len(ids)} matches on {jobs} workers")
    t0 = time.time()

    def safe(m):
        try:
            return compute_match(m, overwrite)
        except Exception as e:
            return dict(match_id=m, status="error", error=str(e),
                        tb=traceback.format_exc()[-1500:])

    logs = Parallel(n_jobs=jobs, verbose=5)(delayed(safe)(m) for m in ids)
    log = pd.DataFrame(logs)
    OUT.mkdir(parents=True, exist_ok=True)
    log.to_csv(OUT / "compute_log.csv", index=False)
    print(log.status.value_counts().to_string())
    print(f"[compute] done in {(time.time() - t0) / 60:.1f} min")
    if (log.status == "error").any():
        print(log[log.status == "error"][["match_id", "error"]].to_string())


# ===========================================================================
# 5. audit of the pilot reconstruction
# ===========================================================================
def stage_audit(limit=None):
    """Quantify defects 1-3 against the pilot conventions, per match."""
    init()
    ids = corpus_ids()[:limit] if limit else corpus_ids()
    rows = []
    for mid in ids:
        ev = P.read_events(mid)
        fr = P.read_360(mid)
        home, away = P.match_teams(mid)
        other = {home: away, away: home}
        evd = {e["id"]: e for e in ev}
        n_fr = n_diff = 0
        recs = {k: [] for k in ("pilot", "fixed")}
        for f in fr:
            e = evd.get(f["event_uuid"])
            if not e or "team" not in e or e["period"] not in PERIODS:
                continue
            act, poss = e["team"]["name"], e["possession_team"]["name"]
            n_fr += 1
            n_diff += act != poss
            t = e["period"] * 10_000 + _ts(e)
            for p in f["freeze_frame"]:
                if p["keeper"]:
                    continue
                x, y = p["location"]
                recs["pilot"].append((t, e["index"], poss if p["teammate"] else other[poss], x))
                fx = 120 - x if act != home else x
                recs["fixed"].append((t, e["index"], act if p["teammate"] else other[act], fx))
        r = dict(match_id=mid, frames=n_fr, actor_ne_possession=n_diff / max(n_fr, 1))
        for k, v in recs.items():
            d = pd.DataFrame(v, columns=["t", "idx", "team", "x"])
            g = (d.groupby(["team", "t", "idx"]).x.agg(["mean", "size"]).reset_index()
                  .sort_values(["size", "idx"], ascending=[False, True])
                  .drop_duplicates(["team", "t"]).sort_values(["team", "t"])
                  .rename(columns={"mean": "x"}))
            g["dx"] = g.groupby("team").x.diff().abs()
            g["dt"] = g.groupby("team").t.diff()
            r[f"jitter_{k}"] = g.loc[g.dt <= 3, "dx"].mean()
        # half-time overlap under the "corrected" clock
        p1 = [e["minute"] * 60 + e["second"] for e in ev if e["period"] == 1]
        p2 = [e["minute"] * 60 + e["second"] for e in ev if e["period"] == 2]
        r["ht_overlap_sec"] = max(0, max(p1) - min(p2)) if p1 and p2 else 0
        rows.append(r)
    a = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    a.to_csv(OUT / "reconstruction_audit.csv", index=False)
    print(a.describe().T[["mean", "50%", "min", "max"]].round(3).to_string())
    return a


# ===========================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", default=["compute"])
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--ids", type=int, nargs="*")
    a = ap.parse_args()
    for st in a.stage:
        if st == "audit":
            stage_audit(a.limit)
        elif st == "compute":
            stage_compute(a.jobs, a.limit, a.overwrite, a.ids)
        elif st == "stats":
            import within_match_stats as S
            S.run()
        else:
            raise SystemExit(f"unknown stage {st}")
