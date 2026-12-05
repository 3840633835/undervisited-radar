#!/usr/bin/env python3
"""Undervisited Radar -- rank the next Roblox breakout (round 3 rewrite).

Reads one JSON snapshot of Roblox game records from
$MAKEFUN_INPUT_DIR/<id>.in and writes a ranked shortlist of at most 10
game ids to $MAKEFUN_OUTPUT_DIR/<id>.out. Only games under 25,000 total
visits are eligible. The program is offline, deterministic, standard
library only, and uses no clock or randomness.

Method (fitted offline on the 12 public practice snapshots' 30-day
outcomes; the weights below are the least-squares fit, baked in):

1. Forecast each game. An OLS model predicts the log of a game's average
   daily visits over the 30 days after the snapshot from 19 features of
   its 14-day history: recent level, shrunk log-linear growth slopes
   (measured over the days since release only, so a new launch's
   pre-release zeros do not fake a slope), favourites share, session
   length, age, spike/decay shape, and acceleration against its lifetime
   average. A game breaks out when its 30-day total reaches 100,000
   visits, so P(breakout) = Phi((predicted log daily - log(needed
   daily)) / sigma), with sigma per growth bucket: fast growers are
   noisier, so their tails -- and their breakout chances -- are fatter.
2. Filter out the traps. Games aged 60+ days never broke out in the
   practice set; one-day-spike games whose last day has already fallen
   well below their recent average are fading, not growing; games under
   4 days old get their probability halved (their slopes rest on two or
   three points and are mostly noise). And only growing games are ever
   picked: a candidate whose shrunk 14-day log-linear slope is 0.05 or
   less is skipped -- such a game's probability comes from its level
   rather than from growth, and level-only candidates fill the list
   with games that never break out.
3. Read the week. When the whole platform drifts down (the established
   games' log-drift and total drift both below their cut-offs) the week
   is a no-breakout week and the answer is the empty list -- the only
   passing answer there.
4. Size the list to the week. The count of surviving candidates tells a
   quiet week (pick 3) from a normal week (pick 6) from a viral week
   (pick 10, where extra picks cost nothing in the score's denominator).
"""

import json
import math
import os
import sys

# --- fitted model (least squares on the 12 public practice snapshots) ---
# Feature order (see _features): intercept, log recent-3d level, log 14d
# level, log 7d level, shrunk 14d slope, shrunk 7d slope, shrunk 3d slope,
# log favourites share, session minutes, log age, log spike ratio,
# log last-day decay, 7d acceleration, recent-vs-lifetime level,
# log total visits, last-3d share, log last-day-vs-mean, zero-day share,
# log last-day level.
WEIGHTS = [
    2.039498,
    1.414761,
    0.781558,
    -1.868314,
    12.659559,
    -7.662646,
    -0.907675,
    0.158992,
    0.005563,
    -1.005919,
    -0.526753,
    0.088933,
    -0.102699,
    0.884607,
    0.890703,
    -2.510796,
    1.174108,
    0.766095,
    -0.292214,
]

# Residual standard deviation of log future daily visits, by shrunk
# 14-day slope bucket: (<= 0), (0, 0.10], (0.10, 0.20], (> 0.20).
SIGMA = [0.5405, 0.6654, 0.8530, 0.6425]
SLOPE_EDGES = (0.0, 0.10, 0.20)

# --- policy constants ---
P_MIN = 0.08          # only games at least this likely are ever picked
SLOPE_FLOOR = 0.05    # skip candidates whose shrunk 14d slope is <= this
MAX_AGE = 60          # games this old never broke out in the practice set
YOUNG_AGE = 4         # younger games get their probability halved
SPIKE_RATIO = 2.5     # one-day spike: max day over this multiple of the mean
SPIKE_FADE = 0.6      # ... and the last day already below this of the mean
GATE_DRIFT = -0.02    # week-gate cut-offs (established-game log drift)
GATE_TOTAL = -0.02    # ... (established-game total drift)

TARGET_VISITS = 100000
ELIGIBLE_VISITS = 25000
HORIZON_DAYS = 30


def _log_slope(daily, age):
    """Shrunk slope of log1p(daily visits) over the days since release.

    Days before release are zeros and carry no signal, so they are left
    out: a 3-day-old game slopes over its 3 real days, not over 11 zeros
    and 3 days. The slope is shrunk toward 0 by nz / (nz + 3), where nz
    is the number of nonzero days -- the fewer real observations, the
    less the slope is trusted.
    """
    n = len(daily)
    start = n - age if age < n else 0
    vals = daily[start:]
    m = len(vals)
    if m < 2:
        return 0.0
    xs = list(range(m))
    ys = [math.log1p(v) for v in vals]
    xm = sum(xs) / m
    ym = sum(ys) / m
    denom = sum((x - xm) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / denom
    nz = sum(1 for v in vals if v > 0)
    return slope * nz / (nz + 3.0)


def _features(game):
    """The 19 model features for one game record, in WEIGHTS order."""
    daily = [float(v) for v in game["daily_visits"]]
    n = len(daily)
    visits = game["visits"]
    age = max(game["days_since_release"], 1)
    fav_share = game["favorites"] / visits if visits > 0 else 0.0

    mean14 = sum(daily) / n
    mean7 = sum(daily[-7:]) / 7.0 if n >= 7 else mean14
    mean_first7 = sum(daily[:7]) / 7.0 if n >= 7 else mean14
    mean3 = sum(daily[-3:]) / 3.0 if n >= 3 else mean14
    last = daily[-1]
    prev2 = sum(daily[-3:-1]) / 2.0 if n >= 3 else mean14

    slope14 = _log_slope(daily, age)
    slope7 = _log_slope(daily[-7:], min(age, 7))
    slope3 = _log_slope(daily[-3:], min(age, 3))

    spike = max(daily) / (mean14 + 1.0)
    decay = last / (prev2 + 1.0)
    last_over_mean = last / (mean14 + 1.0)
    zeros = sum(1 for v in daily if v == 0) / n

    return [
        1.0,
        math.log(mean3 + 1.0),
        math.log(mean14 + 1.0),
        math.log(mean7 + 1.0),
        slope14,
        slope7,
        slope3,
        math.log(fav_share + 0.005),
        float(game["avg_session_min"]),
        math.log(age),
        math.log(max(spike, 1e-9)),
        math.log(max(decay, 1e-9)),
        math.log(mean7 + 1.0) - math.log(mean_first7 + 1.0),
        math.log(mean3 + 1.0) - math.log(visits / age + 1.0),
        math.log(visits + 1.0),
        sum(daily[-3:]) / (sum(daily) + 1.0),
        math.log(max(last_over_mean, 1e-9)),
        zeros,
        math.log(last + 1.0),
    ]


def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _breakout_prob(game, feats):
    """Modelled P(game passes 100,000 visits within the next 30 days)."""
    yhat = sum(w * x for w, x in zip(WEIGHTS, feats))
    slope14 = feats[4]
    bucket = 0
    for edge in SLOPE_EDGES:
        if slope14 > edge:
            bucket += 1
    needed = (TARGET_VISITS - game["visits"]) / HORIZON_DAYS
    if needed <= 0:
        return 1.0
    return _norm_cdf((yhat - math.log(needed)) / SIGMA[bucket])


def _week_is_dead(snapshot):
    """True when the platform is drifting down: a no-breakout week.

    Measured on the established games (25,000+ visits): the mean of
    each game's log drift from its first 7 days to its last 7 days, and
    the log drift of their summed daily visits. In the practice set the
    three no-breakout weeks are the only ones with both drifts below
    -0.02, and every breakout week has at least one drift well above it.
    """
    established = [g for g in snapshot["games"]
                   if g["visits"] >= ELIGIBLE_VISITS]
    if not established:
        return False
    drifts = []
    last7_total = 0.0
    first7_total = 0.0
    for g in established:
        daily = g["daily_visits"]
        first = sum(daily[:7]) / 7.0
        last = sum(daily[-7:]) / 7.0
        drifts.append(math.log(last + 1.0) - math.log(first + 1.0))
        last7_total += sum(daily[-7:])
        first7_total += sum(daily[:7])
    mean_drift = sum(drifts) / len(drifts)
    total_drift = math.log(last7_total + 1.0) - math.log(first7_total + 1.0)
    return mean_drift < GATE_DRIFT and total_drift < GATE_TOTAL


def _is_spike_trap(game):
    """A one-day spike that is already fading: the max day towers over
    the 14-day mean while the last day has fallen well below the mean."""
    daily = game["daily_visits"]
    mean14 = sum(daily) / len(daily)
    return (max(daily) > SPIKE_RATIO * (mean14 + 1.0)
            and daily[-1] < SPIKE_FADE * mean14)


def rank(snapshot):
    """The ranked shortlist (at most 10 ids) for one snapshot."""
    if _week_is_dead(snapshot):
        return []

    candidates = []
    for game in snapshot["games"]:
        if game["visits"] >= ELIGIBLE_VISITS:
            continue
        age = game["days_since_release"]
        if age >= MAX_AGE:
            continue
        if _is_spike_trap(game):
            continue
        feats = _features(game)
        if feats[4] <= SLOPE_FLOOR:
            continue
        prob = _breakout_prob(game, feats)
        if age < YOUNG_AGE:
            prob *= 0.5
        if prob < P_MIN:
            continue
        candidates.append((prob, game["id"]))

    # Surest first; break ties by id so the output is fully deterministic.
    candidates.sort(key=lambda item: (-item[0], item[1]))

    # Size the list to the week by how many candidates survived: few
    # means a quiet week, middling a normal week, many a viral week.
    n = len(candidates)
    if n <= 5:
        k = 3
    elif n <= 13:
        k = 6
    else:
        k = 10
    return [game_id for _, game_id in candidates[:k]]


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(output_dir, exist_ok=True)
    for name in sorted(os.listdir(input_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(input_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank(snapshot)
        out_name = name[:-3] + ".out"
        with open(os.path.join(output_dir, out_name), "w",
                  encoding="utf-8") as fh:
            json.dump({"ranked": picks}, fh)
            fh.write("\n")


if __name__ == "__main__":
    main()
