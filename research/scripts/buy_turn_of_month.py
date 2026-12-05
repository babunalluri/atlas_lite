#!/usr/bin/env python3
"""Study 8 — TURN-OF-MONTH drift (multi-day direction, where the expected move can beat fixed costs).

FROZEN before running. NIFTY daily closes 2016-2026 (data/kite_history/nifty_daily.json). L = a month's last trading
day. Long from the close of L-k (k in {0, 1, 2}: L, L-1, L-2) to the close of the m-th trading day of the next month
(m in {1, 2, 3}). Compare with the average return of every other window of the same length (the 'normal' drift).
Points at today's 25,700. Cost of a futures round trip ≈ 15 pts + carry ≈ 4.5 pts a day held (≈ 6.5% a year).
SEARCH 2016-2021, TEST 2022-2026 (one look). PASS: TEST mean - cost > 0 with the excess over normal days t >= 2, and
the SEARCH excess t >= 2.
Also pre-holiday: long from the close two days before an NSE holiday (a weekday gap in trading days) to the close
before it (1 day), same comparison.
"""
import datetime as dt
import json
import math
from statistics import mean, pstdev

ROOT = "/Users/babunalluri/MyWork/atlas_lite"
LEVEL, COST_FIX, CARRY_DAY = 25_700, 15.0, 4.5


def tstat(xs):
    if len(xs) < 3 or pstdev(xs) == 0:
        return 0.0
    return mean(xs) / (pstdev(xs) / math.sqrt(len(xs)))


def main():
    px = json.load(open(f"{ROOT}/data/kite_history/nifty_daily.json"))
    ds = sorted(px)
    c = [float(px[d]) if not isinstance(px[d], dict) else float(px[d]["close"]) for d in ds]
    print(f"days {len(ds)} {ds[0]} .. {ds[-1]}")
    last_of_month = [i for i in range(len(ds) - 1) if ds[i][:7] != ds[i + 1][:7]]
    for k in (0, 1, 2):
        for m in (1, 2, 3):
            n_hold = k + m
            ev, used = {}, set()
            for i in last_of_month:
                a, b = i - k, i + m
                if a < 0 or b >= len(ds):
                    continue
                ev[ds[b]] = (c[b] / c[a] - 1) * 100
                used.update(range(a + 1, b + 1))
            normal = [(c[j + n_hold] / c[j] - 1) * 100 for j in range(len(ds) - n_hold)
                      if not (set(range(j + 1, j + n_hold + 1)) & used)]
            norm_mu = mean(normal)
            cost_pct = (COST_FIX + CARRY_DAY * n_hold) / LEVEL * 100
            out = []
            for lab, lo, hi in (("SEARCH 2016-21", "2016", "2021-12-31"), ("TEST 2022-26", "2022", "2026-12-31")):
                xs = [v for d, v in ev.items() if lo <= d <= hi]
                ex = [x - norm_mu for x in xs]
                out.append((lab, len(xs), mean(xs), tstat(ex), sum(1 for x in xs if x > 0) / len(xs)))
            ok = out[0][3] >= 2 and out[1][3] >= 2 and out[1][2] - cost_pct > 0
            print(f" {'PASS' if ok else '    '} L-{k} close -> day {m} close ({n_hold} days): normal {norm_mu:+.3f}%  cost {cost_pct:.3f}% | " +
                  " | ".join(f"{lab} n {n} avg {mu:+.3f}% ({mu * LEVEL / 100:+.0f} pts) excess t {t:+.1f} up {w:.0%}"
                             for lab, n, mu, t, w in out))
    # pre-holiday
    pre = {}
    for i in range(1, len(ds) - 1):
        d0 = dt.date.fromisoformat(ds[i])
        d1 = dt.date.fromisoformat(ds[i + 1])
        gap_wd = sum(1 for x in range(1, (d1 - d0).days) if (d0 + dt.timedelta(days=x)).weekday() < 5)
        if gap_wd >= 1:
            pre[ds[i]] = (c[i] / c[i - 1] - 1) * 100
    normal = [(c[j + 1] / c[j] - 1) * 100 for j in range(len(ds) - 1) if ds[j + 1] not in pre]
    nm = mean(normal)
    for lab, lo, hi in (("SEARCH 2016-21", "2016", "2021-12-31"), ("TEST 2022-26", "2022", "2026-12-31")):
        xs = [v for d, v in pre.items() if lo <= d <= hi]
        print(f"  pre-holiday day {lab}: n {len(xs)} avg {mean(xs):+.3f}% vs normal {nm:+.3f}%, excess t {tstat([x - nm for x in xs]):+.1f}, up {sum(1 for x in xs if x > 0) / len(xs):.0%}")


if __name__ == "__main__":
    main()
