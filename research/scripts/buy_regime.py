#!/usr/bin/env python3
"""Study 6 — REGIME TIMING for option buying (real 1-min option prices). Does a measure known before the day's open say
when buying pays?

FROZEN before running. Two buying series, one trade a day at most:
  S (vol):   ATM straddle 10:30 -> 15:14 every day.
  D (direction): afternoon stretch, 14:00 |move from open| >= 0.5% -> ITM100 in that direction, 14:00 -> 15:14.
Regime measures from the PREVIOUS 20 trading days only (NIFTY 1-min history from 2021):
  R1 trend: mean |close - open| / open of the day (intraday trend size).
  R2 efficiency: mean |close - open| / (high - low) (how much of the range was trend).
  R3 own momentum: the series' own mean P&L over its previous 20 trades (> 0 = on).
Rule: trade only when R1 / R2 are above their SEARCH-period median (cut-off from SEARCH days), or R3 > 0.
PASS: filtered TEST avg > 0 with t >= 2 AND filtered beats unfiltered in TEST; SEARCH shown for reference.
"""
import json
import sys
from collections import defaultdict

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HM, SEARCH, TEST, fmt, load, mins, stats, strike_for, trade  # noqa: E402

ROOT = "/Users/babunalluri/MyWork/atlas_lite"


def daily_index():
    bars = json.load(open(f"{ROOT}/data/kite_history/nifty_1m_long.json"))["bars"]
    d = defaultdict(list)
    for b in bars:
        d[b["t"][:10]].append(b)
    out = {}
    for day, bs in d.items():
        bs = [b for b in bs if "09:15" <= b["t"][11:16] <= "15:29"]
        if len(bs) < 300:
            continue
        o, c = bs[0]["o"], bs[-1]["c"]
        hi, lo = max(b["h"] for b in bs), min(b["l"] for b in bs)
        out[day] = (abs(c - o) / o * 100, abs(c - o) / (hi - lo) if hi > lo else 0)
    return out


def main():
    days = load()
    di = daily_index()
    alld = sorted(di)
    pos = {d: i for i, d in enumerate(alld)}
    series = {"S": {}, "D": {}}
    for d, day in days.items():
        idx = day["idx"]
        if "10:29" in idx:
            K = round(idx["10:29"][3] / 50) * 50
            a, b = trade(day, "CE", K, "10:30", "15:14"), trade(day, "PE", K, "10:30", "15:14")
            if a is not None and b is not None:
                series["S"][d] = a + b
        if "13:59" in idx:
            mv = (idx["13:59"][3] / idx["09:15"][0] - 1) * 100
            if abs(mv) >= 0.5:
                side = "CE" if mv > 0 else "PE"
                r = trade(day, side, strike_for(day, idx["13:59"][3], side, 100), "14:00", "15:14")
                if r is not None:
                    series["D"][d] = r

    def regime(d, k):
        i = pos.get(d)
        if i is None or i < 20:
            return None
        win = alld[i - 20:i]
        return sum(di[x][k] for x in win) / 20

    for name, ser in series.items():
        print(f"\n== series {name}: {len(ser)} trades")
        base1 = [v for d, v in ser.items() if SEARCH[0] <= d <= SEARCH[1]]
        base2 = [v for d, v in ser.items() if TEST[0] <= d <= TEST[1]]
        print(f"  unfiltered        SEARCH {fmt(stats(base1), len(base1))} | TEST {fmt(stats(base2), len(base2))}")
        for lab, k in (("R1 trend", 0), ("R2 efficiency", 1)):
            vals = sorted(regime(d, k) for d in ser if SEARCH[0] <= d <= SEARCH[1] and regime(d, k) is not None)
            cut = vals[len(vals) // 2]
            for side in ("above", "below"):
                f = {d: v for d, v in ser.items() if regime(d, k) is not None and
                     ((regime(d, k) >= cut) if side == "above" else (regime(d, k) < cut))}
                s1 = [v for d, v in f.items() if SEARCH[0] <= d <= SEARCH[1]]
                s2 = [v for d, v in f.items() if TEST[0] <= d <= TEST[1]]
                b = stats(s2)
                ok = b[0] > 0 and b[1] >= 2 and b[0] > stats(base2)[0]
                print(f"  {'PASS' if ok else '    '} {lab} {side} {cut:.3f}  SEARCH {fmt(stats(s1), len(s1))} | TEST {fmt(b, len(s2))}")
        ds = sorted(ser)
        f = {}
        for i, d in enumerate(ds):
            if i >= 20 and sum(ser[x] for x in ds[i - 20:i]) > 0:
                f[d] = ser[d]
        s1 = [v for d, v in f.items() if SEARCH[0] <= d <= SEARCH[1]]
        s2 = [v for d, v in f.items() if TEST[0] <= d <= TEST[1]]
        b = stats(s2)
        ok = b[0] > 0 and b[1] >= 2 and b[0] > stats(base2)[0]
        print(f"  {'PASS' if ok else '    '} R3 own momentum   SEARCH {fmt(stats(s1), len(s1))} | TEST {fmt(b, len(s2))}")
        by = defaultdict(list)
        for d, v in ser.items():
            by[d[:4]].append(v)
        print("  by year:", "  ".join(f"{y} ₹{sum(v) / len(v):+,.0f} (n {len(v)})" for y, v in sorted(by.items())))


if __name__ == "__main__":
    main()
