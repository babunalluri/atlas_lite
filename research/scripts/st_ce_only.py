#!/usr/bin/env python3
"""Supertrend CE-ONLY (operator 4 Dec 2026: "if buy signal buy CE .. that's it .. no PE"). Real 1-min option prices.

FROZEN before running. Supertrend on NIFTY candles of the day (1-min (10,3), 1-min (7,3), 5-min (10,3), 15-min (10,3)).
CE only: flip UP on a closed candle -> buy the ATM CE (strike nearest NIFTY) at the next minute's open + 0.5; flip DOWN
-> sell it at the next minute's close - 0.5, then flat. Entries until 15:00, square-off 15:10. Kite charges, 1 lot.
Shown alongside: PE only (the mirror) and both sides (stop-and-reverse, the live book's rule).
SEARCH Aug 2023 - Dec 2024, TEST Jan 2025 - Jul 2026. PASS: SEARCH t >= 2.5 and TEST avg > 0 with t >= 2 (per day).
"""
import sys

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HM, SEARCH, TEST, fmt, load, mins, stats, strike_for, trade  # noqa: E402

from atlas_lite.paper_darvas_st import supertrend_up  # noqa: E402


def candles(idx, tf):
    hms = sorted(idx)
    out, cur = [], None
    for hm in hms:
        k = (mins(hm) - mins("09:15")) // tf
        o, h, lo, c = idx[hm]
        if cur is None or cur["k"] != k:
            if cur:
                out.append(cur)
            cur = {"k": k, "o": o, "h": h, "l": lo, "c": c, "end": HM[mins("09:15") + (k + 1) * tf - 1]}
        else:
            cur["h"], cur["l"], cur["c"] = max(cur["h"], h), min(cur["l"], lo), c
    if cur:
        out.append(cur)
    return out


def day_pnl(day, tf, period, mult, mode):
    """mode: 'ce', 'pe' or 'both'. Returns (rupees, trades)."""
    bars = candles(day["idx"], tf)
    up = supertrend_up([{"h": b["h"], "l": b["l"], "c": b["c"]} for b in bars], period, mult)
    total, n, pos = 0.0, 0, None  # pos = (side, strike, entry_hm)
    for i in range(1, len(bars)):
        if up[i] is None or up[i - 1] is None or up[i] == up[i - 1]:
            continue
        act_m = mins(bars[i]["end"]) + 1  # the minute after the candle that flipped
        if act_m > mins("15:10"):
            break
        act = HM[act_m]
        if pos is not None:
            r = trade(day, pos[0], pos[1], pos[2], act)
            if r is not None:
                total += r; n += 1
            pos = None
        want = "CE" if up[i] else "PE"
        if act_m <= mins("15:00") and (mode == "both" or mode == want.lower()):
            pos = (want, strike_for(day, bars[i]["c"], want, 0), act)
    if pos is not None:
        r = trade(day, pos[0], pos[1], pos[2], "15:10")
        if r is not None:
            total += r; n += 1
    return total, n


def main():
    days = load()
    for tf, period, mult in ((1, 10, 3.0), (1, 7, 3.0), (5, 10, 3.0), (15, 10, 3.0)):
        print(f"\n== Supertrend({period}, {mult:g}) on {tf}-min candles (per day, 1 lot)")
        for mode in ("ce", "pe", "both"):
            res = {d: day_pnl(days[d], tf, period, mult, mode) for d in sorted(days)}
            s1 = [v[0] for d, v in res.items() if SEARCH[0] <= d <= SEARCH[1]]
            s2 = [v[0] for d, v in res.items() if TEST[0] <= d <= TEST[1]]
            tr = sum(v[1] for v in res.values()) / len(res)
            a, b = stats(s1), stats(s2)
            ok = a[1] >= 2.5 and b[0] > 0 and b[1] >= 2
            lab = {"ce": "CE only", "pe": "PE only", "both": "both sides"}[mode]
            print(f" {'PASS' if ok else '    '} {lab:10} {tr:4.1f} trades/day | SEARCH {fmt(a, len(s1))} | TEST {fmt(b, len(s2))}")


if __name__ == "__main__":
    main()
