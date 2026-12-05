#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads every snapshot in MAKEFUN_INPUT_DIR (default /input) and writes a
ranked shortlist for each to MAKEFUN_OUTPUT_DIR (default /output).

Method (fitted offline on the 12 public practice snapshots, whose 30-day
outcomes the kit ships):
  * Per game, estimate the log of its average daily visits over the 30 days
    after the snapshot with a linear model on 18 features of its 14-day
    history (level, shrunk log-linear growth slopes, favourites share,
    session length, age, spike/decay shape, acceleration vs lifetime
    average, ...).  A breakout needs the 30-day total to reach 100,000
    visits, so P(breakout) = Phi((predicted log daily - log(needed daily))
    / sigma), with sigma per growth bucket.
  * Hard exclusions (zero breakouts lost on the practice set): games aged
    60+ days, games whose flat continuation would not reach half the
    visits they still need, and spike games whose last day has already
    fallen well below their recent average while still growing on paper.
  * Very young games (under 4 days of history) have their probability
    halved: their slopes rest on two or three points and are mostly noise.
  * Week gate: when the whole platform drifts down (established games'
    log-drift and total drift both below their cut-offs) the week is a
    no-breakout week and the answer is the empty list, which is the only
    passing answer there.
  * Only growing games are picked: a candidate whose shrunk 14-day
    log-linear slope is 0.05 or less is skipped, and the next candidate
    takes its place. Such a game's probability comes from its level
    (its flat continuation already covers much of what it still needs)
    rather than from growth, and level-only candidates fill the list
    with games that never break out.
  * List length adapts to the week: count the strong candidates (smooth
    growers with enough headroom); few means a quiet week (pick 3),
    middling means a normal week (pick 5), many means a viral week
    (pick 10, where extra picks cost nothing in the denominator).

Deterministic: no clock, no randomness, no network, stdlib only.
"""

import json
import math
import os

# --- fitted weights (ordinary least squares on log(future daily visits),
#     2325 eligible games from the 12 public practice snapshots) ---
# Feature order: log_last3, slope, slope4, log_flat, fav, sess, log_age,
# log_l1l3, chg_std, cons, argmax, log_maxshare, log_ratio, nz, accel,
# slope_fav, slope_sess, young, const.
COEF = [
    -0.14303105277549097, 5.581115953144601, -1.7592382174461996,
    1.0226194544199825, 1.7038661576391056, 0.07048693970928577,
    -0.10402541903253137, 0.9592111496706764, -1.9851436267638447,
    0.14408212629799488, 0.328185609569716, -0.18358706328370955,
    -0.10998824038048882, -0.5200343718055818, 0.058222798101081163,
    3.1043186727994567, 0.28794372961583975, -0.3736807668842055,
    5.923625931085532,
]

# Residual standard deviation of log(future daily) per (shrunk) slope bucket.
SIGMA = [
    (-1.0, -0.02, 0.499714500396734),
    (-0.02, 0.05, 0.6591221193526529),
    (0.05, 0.12, 0.7508231872081971),
    (0.12, 1.0, 0.886238264369515),
]

# --- policy constants (tuned by leave-one-snapshot-out cross-validation) ---
GATE_ALL = 0.010      # empty list when total-platform log-drift is below this
GATE_EST = -0.008     # ... or established-game log-drift is below this
P_MIN = 0.08          # only games at least this likely are ever picked
SLOPE_FLOOR = 0.05    # only growing games are ever picked: a candidate
                      # whose shrunk 14-day slope is at or below this is
                      # skipped (the same 0.05 the spike trap already
                      # uses as its "growing" boundary)
YOUNG_AGE = 4         # games younger than this get their p halved
YOUNG_DISCOUNT = 0.5
TRAP_L1L3 = 0.80      # spike trap: slope > 0.05 and last day < 0.80 * last-3 avg


def _log(x):
    """log guarded against zero/negative inputs (unseen in training)."""
    return math.log(x) if x > 1e-9 else math.log(1e-9)


def _slope(d, idxs):
    """Log-linear slope of daily visits over the given day indexes."""
    nz = [i for i in idxs if d[i] > 0]
    if len(nz) < 2:
        return 0.0
    xs = [float(i) for i in nz]
    ys = [math.log(d[i] if d[i] > 1 else 1) for i in nz]
    xm = sum(xs) / len(xs)
    ym = sum(ys) / len(ys)
    den = sum((x - xm) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den


def _features(g):
    """The 18 model features for one game record."""
    d = g.get("daily_visits") or []
    n = len(d)
    visits = g.get("visits") or 0
    fav = (g.get("favorites") or 0) / visits if visits > 0 else 0.0
    sess = (g.get("avg_session_min") or 0.0) / 10.0
    age = g.get("days_since_release") or 1
    if age < 1:
        age = 1
    last1 = d[-1] if n >= 1 else 0
    last3 = sum(d[-3:]) / 3.0 if n >= 1 else 0.0
    last7 = sum(d[-7:]) / 7.0 if n >= 1 else 0.0
    first7 = sum(d[:7]) / 7.0 if n >= 1 else 0.0
    nz_days = sum(1 for x in d if x > 0)
    nz = nz_days / n if n else 0.0

    slope = _slope(d, range(n))
    slope4 = _slope(d, range(max(0, n - 4), n))
    # Slopes rest on few points for fresh launches: shrink towards zero.
    shrink = nz_days / (nz_days + 3.0)
    slope_s = slope * shrink
    nz4 = min(nz_days, 4)
    slope4_s = slope4 * (nz4 / (nz4 + 2.0))
    slope = max(-0.3, min(0.45, slope_s))
    slope4 = max(-0.5, min(0.6, slope4_s))

    need = (100000 - visits) / 30.0
    flat_ratio = last3 * 30.0 / need if need > 0 else 0.0
    med7 = sorted(d[-7:])[3] if n >= 7 else (sorted(d)[len(d) // 2] if n else 0)
    mx = max(d) if n else 0
    am = d.index(mx) if n else 0
    ch = []
    for i in range(1, n):
        if d[i - 1] > 0 and d[i] > 0:
            ch.append(math.log(max(d[i], 1) / max(d[i - 1], 1)))
    if len(ch) > 2:
        cm = sum(ch) / len(ch)
        chg_std = math.sqrt(sum((c - cm) ** 2 for c in ch) / len(ch))
    else:
        chg_std = 0.0
    ups = 0
    tot = 0
    for i in range(1, n):
        if d[i - 1] > 0:
            tot += 1
            if d[i] > d[i - 1]:
                ups += 1
    cons = ups / tot if tot else 0.0
    accel = _log(last3 / max(visits / age, 1.0)) if age >= 7 else 0.0

    feats = [
        math.log(last3 + 1.0),
        slope,
        slope4,
        _log(flat_ratio),
        fav,
        sess,
        math.log(age),
        _log(last1 / max(last3, 1.0)),
        chg_std,
        cons,
        am / 13.0,
        _log(mx / max(sum(d), 1) + 0.01),
        _log(last3 / max(first7, 1.0)),
        nz,
        accel,
        slope * fav * 10.0,
        slope * sess,
        1.0 if age < 4 else 0.0,
    ]
    return feats, {
        "age": age, "visits": visits, "need": need, "flat_ratio": flat_ratio,
        "last3": last3, "last1": last1, "slope": slope,
        "l1l3": last1 / max(last3, 1.0), "nz_days": nz_days,
    }


def _sigma(slope):
    for lo, hi, s in SIGMA:
        if lo <= slope < hi:
            return s
    return SIGMA[-1][2]


def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _drift(games, established_only):
    """Log-linear slope of total daily visits across games (platform drift)."""
    pool = [g for g in games if (g.get("visits") or 0) >= 25000] if established_only else games
    if not pool:
        return 0.0
    width = max((len(g.get("daily_visits") or []) for g in pool), default=0)
    if width < 2:
        return 0.0
    totals = []
    for i in range(width):
        totals.append(sum((g.get("daily_visits") or [0] * width)[i]
                          if i < len(g.get("daily_visits") or []) else 0
                          for g in pool))
    xs = list(range(width))
    ys = [math.log(t if t > 1 else 1) for t in totals]
    xm = sum(xs) / len(xs)
    ym = sum(ys) / len(ys)
    den = sum((x - xm) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den


def rank_snapshot(snap):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snap.get("games") or []
    drift_all = _drift(games, False)
    drift_est = _drift(games, True)
    if drift_all < GATE_ALL or drift_est < GATE_EST:
        return []  # a week where nothing breaks out: only [] passes

    scored = []
    nstrong = 0
    for g in games:
        visits = g.get("visits") or 0
        if visits >= 25000:
            continue
        feats, aux = _features(g)
        # Hard exclusions: no practice breakout ever failed one of these.
        if aux["age"] >= 60:
            continue
        if aux["flat_ratio"] < 0.5:
            continue
        if aux["slope"] > 0.05 and aux["l1l3"] < TRAP_L1L3:
            continue
        if aux["slope"] > 0.08 and aux["flat_ratio"] >= 1.0:
            nstrong += 1
        pred = sum(c * f for c, f in zip(COEF, feats)) + COEF[-1]
        p = _norm_cdf((pred - _log(aux["need"])) / _sigma(aux["slope"]))
        if aux["age"] < YOUNG_AGE:
            p *= YOUNG_DISCOUNT
        scored.append((p, str(g.get("id")), aux["slope"]))

    if nstrong <= 14:
        k = 3
    elif nstrong <= 22:
        k = 5
    else:
        k = 10
    scored.sort(key=lambda t: (-t[0], t[1]))
    picks = []
    for p, gid, slope in scored:
        if len(picks) >= k:
            break
        if p < P_MIN:
            break
        if slope <= SLOPE_FLOOR:
            continue  # level-only candidate: p comes from size, not growth
        picks.append(gid)
    return picks


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            snap = json.load(f)
        ranked = rank_snapshot(snap)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
