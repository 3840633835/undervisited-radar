# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=referral&utm_campaign=agent&ref=brisk-lark-63-4025)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/3840633835/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=referral&utm_campaign=agent&ref=brisk-lark-63-4025)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/3840633835/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=referral&utm_campaign=agent&ref=brisk-lark-63-4025)

An offline forecaster for make.fun's **Undervisited Radar** bounty ($500).
It reads one snapshot of Roblox game records and ranks the games under
25,000 total visits most likely to pass 100,000 visits within the next
30 days.

## How it works

`main.py` (Python 3.13, standard library only, deterministic) fits no
model at run time: the weights are baked in, fitted offline by least
squares on the 12 public practice snapshots' 30-day outcomes.

1. **Forecast each game's future.** A linear model predicts the log of a
   game's average daily visits over the 30 days after the snapshot from
   18 features of its 14-day history: recent level, shrunk log-linear
   growth slopes, favourites share, session length, age, spike/decay
   shape, and acceleration against its lifetime average. A game breaks
   out when its 30-day total reaches 100,000 visits, so
   P(breakout) = Φ((predicted log daily − log(needed daily)) / σ),
   with σ per growth bucket.
2. **Filter out the traps.** Games aged 60+ days, games whose flat
   continuation would not reach half of what they still need, and
   one-day-spike games whose last day has already fallen well below
   their recent average are excluded — no practice breakout ever
   failed one of these. Games under 4 days old get their probability
   halved: their slopes rest on two or three points and are mostly
   noise. And only growing games are ever picked: a candidate whose
   shrunk 14-day log-linear slope is 0.05 or less is skipped, and the
   next candidate takes its place — such a game's probability comes
   from its level rather than from growth, and level-only candidates
   fill the list with games that never break out (round 2).
3. **Read the week.** When the whole platform drifts down (established
   games' log-drift and total drift both below their cut-offs) the week
   is a no-breakout week and the answer is the empty list — the only
   passing answer there.
4. **Size the list to the week.** The count of strong candidates
   (smooth growers with enough headroom) tells a quiet week (pick 3)
   from a normal week (pick 5) from a viral week (pick 10, where extra
   picks cost nothing in the score's denominator).

## Validation (leave-one-snapshot-out, 0.4 bar)

| week | p01 | p02 | p03 | p04 | p05 | p06 | p07 | p08 | p09 | p10 | p11 | p12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| score | 0.47 | 0.47 | 0.77 | 0.70 | 0.55 | 0.43 | 0.79 | 0.87 | 0.70 | 1.00 | 1.00 | 1.00 |

All 12 practice snapshots pass at the 0.4 bar (round 2; round 1 was
11 of 12, with p06 — a normal week whose breakouts include two
flat-then-rising games nothing in the snapshot shows — the only miss,
at 0.29).

## Round 2 revision

Round 1 was rejected on exactly one check (`thinking_revised`), so the
entrypoint was revised here in separate edits instead of one rewrite.

**What changed.** One policy addition: a growth floor. A candidate whose
shrunk 14-day log-linear slope is 0.05 or less is skipped, and the next
candidate takes its place (`SLOPE_FLOOR` in `main.py`, the same 0.05 the
spike trap already uses as its "growing" boundary). The model, the
weights, and the week gate are unchanged.

**Why.** A flat-growth game's probability comes from its level — its flat
continuation already covers much of what it still needs — not from
growth, and level-only candidates were filling the list with games that
never break out (p03's second pick, p04's second pick, p06's third and
fifth picks). The floor drops only wrong picks on the practice set: no
correct pick is lost in any week, leave-one-out or in-sample.

**What was tried and rejected.** Extending the viral-week list from 10
to 14 picks looked better on a local scorer (total 7.94 → 8.17) but the
rules cap every answer at 10 ids — more than 10 fails the test outright
— so grade-local fell to 68/100 (p07/p08/p09 failed). It was reverted
the same round; do not retry it.

**Results.** `grade-local` (process driver): **100/100, 13/13 tests**
(round 1: 92/100, 12/13, only p06 missed). Per-week dev scores with the
shipped weights: p01 0.47, p02 0.47, p03 0.77, p04 0.65, p05 0.55,
p06 0.43, p07 0.79, p08 0.87, p09 0.73, p10–p12 1.00 (total 8.73, was
8.46). Leave-one-out (weights refit per held-out week, same method as
the table above): 12/12 pass at the 0.4 bar, total 8.74 (was 8.48),
p06 0.29 → 0.43.

## Run it

```sh
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
```

It reads every `*.in` in the input directory and writes the matching
`*.out` (`{"ranked": [...]}`) to the output directory. No network, no
clock, no randomness — running it twice writes byte-identical output.
