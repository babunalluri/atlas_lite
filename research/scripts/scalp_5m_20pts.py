#!/usr/bin/env python3
"""Operator 5 Dec 2026: "Scalping .. take position on open .. exit 20 points up or down based on the direction on each
5 min candle .. works?"

FROZEN before running. Real 1-min NIFTY option prices (Aug 2023 - Jul 2026), buy_research_kit fills and Kite charges.
At each 5-min candle open 09:20 .. 15:00 (when flat): side from the PREVIOUS 5-min candle — green -> buy ATM CE, red ->
buy ATM PE ("follow"); also "fade" (opposite) and "random" (coin flip, seed 0) as baselines. ATM = strike nearest the
spot at the previous minute's close. Buy at the entry minute's option open + 0.5.
Exit when NIFTY moves 20 pts from the entry-minute open, either way (target in the bet's direction, stop against it;
1-min index high / low, stop first if both in one minute), or at 15:10. Sell at that minute's option close - 0.5.
One position at a time; the next entry is the next 5-min open after the exit.
Also reported: the index points won / lost (gross, before option costs). Variants: 10 / 20 / 30 pts.
PASS: positive in SEARCH and TEST, TEST t >= 3.
"""
import random
import sys
from statistics import mean

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HALF, HM, LOT, SEARCH, TEST, fmt, kite_nfo_charges, load, mins, stats  # noqa: E402

import os  # noqa: E402
BAR = int(os.environ.get("BAR", "5"))  # 5 Dec follow-up: BAR=1 = the same rule on 1-min candles
OPENS = [HM[m] for m in range(mins("09:20"), mins("15:00") + 1, BAR)]


def run_day(day, mode, pts, rng):
    idx, out = day["idx"], []
    free = mins("09:20")
    for T in OPENS:
        m0 = mins(T)
        if m0 < free:
            continue
        c5 = [idx.get(HM[m]) for m in range(m0 - BAR, m0)]
        if any(x is None for x in c5) or idx.get(T) is None:
            continue
        green = c5[-1][3] > c5[0][0]
        if c5[-1][3] == c5[0][0]:
            continue
        up = green if mode == "follow" else (not green if mode == "fade" else rng.random() < 0.5)
        side = "CE" if up else "PE"
        K = round(c5[-1][3] / 50) * 50
        leg = day["opt"].get((K, side))
        if not leg or not leg.get(T):
            continue
        buy = float(leg[T][0]) + HALF
        if buy <= 1:
            continue
        s0 = idx[T][0]
        ex, gross = None, None
        for m in range(m0, mins("15:10") + 1):
            x = idx.get(HM[m])
            if not x:
                continue
            fav = (x[1] - s0) if up else (s0 - x[2])
            adv = (s0 - x[2]) if up else (x[1] - s0)
            if adv >= pts:
                ex, gross = m, -pts
                break
            if fav >= pts:
                ex, gross = m, pts
                break
            if m == mins("15:10"):
                ex, gross = m, (x[3] - s0) if up else (s0 - x[3])
        if ex is None:
            continue
        sell = None
        for k in range(6):
            y = leg.get(HM[ex - k])
            if y:
                sell = float(y[3]) - HALF
                break
        if sell is None:
            continue
        sell = max(0.05, sell)
        ch = kite_nfo_charges([(buy, LOT, "buy"), (sell, LOT, "sell")])["total"]
        out.append((day_key := None, (sell - buy) * LOT - ch, gross, ch, (sell - buy) * LOT))
        free = ex + 1
    return out


def main():
    days = load()
    for pts in [int(x) for x in os.environ.get("PTS", "10,20,30").split(",")]:
        print(f"\n=== exit at ±{pts} NIFTY pts")
        for mode in ("follow", "fade", "random"):
            rng = random.Random(0)
            res = {"S": [], "T": []}
            per_day = {"S": [], "T": []}
            for d in sorted(days):
                p = "S" if SEARCH[0] <= d <= SEARCH[1] else ("T" if TEST[0] <= d <= TEST[1] else None)
                if not p:
                    continue
                tr = run_day(days[d], mode, pts, rng)
                res[p] += tr
                per_day[p].append(sum(t[1] for t in tr))
            for p, lab in (("S", "SEARCH 2023-24"), ("T", "TEST 2025-26")):
                xs = [t[1] for t in res[p]]
                if not xs:
                    continue
                print(f" {mode:6} {lab}: {fmt(stats(xs), len(xs))} | index pts {mean(t[2] for t in res[p]):+.1f} "
                      f"(hit target {sum(1 for t in res[p] if t[2] >= pts) / len(xs):.0%}) | option move ₹{mean(t[4] for t in res[p]):+,.0f} "
                      f"charges ₹{mean(t[3] for t in res[p]):,.0f} | per day ₹{mean(per_day[p]):+,.0f} ({len(xs) / len(per_day[p]):.1f} trades)")


if __name__ == "__main__":
    main()
