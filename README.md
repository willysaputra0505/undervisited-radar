# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/willysaputra0505/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/willysaputra0505/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [undervisited-radar bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
given one snapshot of Roblox games (14 daily visit counts each), rank the
undervisited games (under 25,000 total visits) most likely to pass 100,000
visits within the next 30 days.

## How it works

`main.py` (Python 3.13, standard library only) reads the snapshot from
`/input/<id>.in` and writes its ranked list to `/output/<id>.out`:

1. **Week-type classification.** The median 7-day platform ratio (median over
   games of last-7-days / first-7-days visits) separates the week kinds
   cleanly on the 12 public practice snapshots: no-breakout weeks sit at
   0.86–0.89, quiet weeks at 0.95–1.03, normal weeks at 1.03–1.05, viral
   weeks at 1.22–1.30. Below 0.92 the program answers with an empty list —
   the only answer that scores on a week where nothing breaks out.
2. **Ranking.** Each eligible game gets spike-robust features computed over
   its post-launch window (level = median of the last 7 non-zero days, so a
   one-day spike cannot fake a high level; growth slopes on the winsorised
   series; favorites share and session length as staying-power signals;
   launch rate for brand-new games). Two fitted models — a logistic
   regression on breakout and a regression on log 30-day gain, turned into
   P(gain ≥ 100,000 − visits) — are blended by rank average; their weights
   live in `weights.json` and were fitted offline on the 12 public practice
   snapshots.
3. **List length adapts to the week kind** (quiet 2, normal 8, viral 10):
   with only 2–4 breakouts in a quiet week, a short list scores best (one
   correct first pick already scores 0.61); with 4–8 in a normal week,
   eight slots catch the extra hits; with 11–18 in a viral week, all 10
   slots pay.

Local validation (leave-one-week-out, fitted on 11 weeks, tested on the
held-out week): 96/96 at the 0.2 bar, 96/96 at the 0.4 bar, 64/96 at the
0.6 bar across the 12 practice snapshots, including a perfect score on all
three no-breakout weeks via the empty-list rule.

## Run

```sh
python3 main.py   # reads /input/<id>.in, writes /output/<id>.out
```

Deterministic: no randomness, no network, no clock. One run takes well
under the 2-second cap.
