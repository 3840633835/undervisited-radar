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
   noise.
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
| score | 0.47 | 0.47 | 0.70 | 0.68 | 0.55 | 0.29 | 0.79 | 0.82 | 0.70 | 1.00 | 1.00 | 1.00 |

11 of 12 practice snapshots pass at the 0.4 bar (p06, a normal week
whose breakouts include two flat-then-rising games nothing in the
snapshot shows, is the only miss).

## Run it

```sh
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
```

It reads every `*.in` in the input directory and writes the matching
`*.out` (`{"ranked": [...]}`) to the output directory. No network, no
clock, no randomness — running it twice writes byte-identical output.
