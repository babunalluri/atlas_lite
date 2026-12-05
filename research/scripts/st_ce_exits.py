#!/usr/bin/env python3
"""Supertrend CE-only with EXIT RULES (operator 4 Dec 2026: "apply best exit rules and test"). Real 1-min option prices.

FROZEN before running. Entries as st_ce_only.py: Supertrend(10, 3) on NIFTY 1-min, flip UP on a closed candle -> buy
the ATM CE at the next minute's open + 0.5 (entries until 15:00). One position at a time; after any exit, flat until the
next UP flip. Exit = the first of: option stop (-15% / -25% of the buy), option target (+20 / +30 / +50%), trailing stop
(armed at +15% keeping half the gain, or armed at +25% keeping 60%), time (15 / 30 / 60 min after the buy), the next DOWN
flip (next minute's close - 0.5), 15:10. Stops / targets / trail are checked on the option's 1-min high / low (stop
first; fill at the level - 0.5 - 5% of the stop distance). Grid 3 x 4 x 3 x 4 = 144 cells.
Pick on SEARCH (Aug 2023 - Dec 2024) only; PASS: SEARCH t >= 2.5 and TEST (Jan 2025 - Jul 2026) avg > 0, t >= 2 (per day).
"""
import itertools
import os
import sys

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HM, SEARCH, TEST, fmt, load, mins, stats, strike_for, trade  # noqa: E402
from st_ce_only import candles  # noqa: E402

from atlas_lite.paper_darvas_st import supertrend_up  # noqa: E402

SIDE = os.environ.get("SIDE", "CE")  # PE: run on the mirrored NIFTY series (flips swap), buy the real PE


def mirror(day):
    """NIFTY turned upside down (o, h, l, c) -> (-o, -l, -h, -c): an UP flip here is a DOWN flip in the market."""
    if SIDE == "CE":
        return day
    return {**day, "idx": {hm: (-o, -lo, -h, -c) for hm, (o, h, lo, c) in day["idx"].items()}}


def entries_and_flips(day):
    bars = candles(mirror(day)["idx"], 1)
    up = supertrend_up([{"h": b["h"], "l": b["l"], "c": b["c"]} for b in bars], 10, 3.0)
    ev = []  # (minute to act, 'UP'/'DOWN', nifty close)
    for i in range(1, len(bars)):
        if up[i] is not None and up[i - 1] is not None and up[i] != up[i - 1]:
            m = mins(bars[i]["end"]) + 1
            if m <= mins("15:10"):
                ev.append((m, "UP" if up[i] else "DOWN", bars[i]["c"]))
    return ev


def day_pnl(day, ev, stop, target, trail, tmax):
    total, n, busy_until = 0.0, 0, -1
    for k, (m, kind, c) in enumerate(ev):
        if kind != "UP" or m > mins("15:00") or m < busy_until:
            continue
        nxt_down = next((x[0] for x in ev[k + 1:] if x[1] == "DOWN"), mins("15:10"))
        x_m = min(nxt_down, mins("15:10"), m + tmax if tmax else 10 ** 9)
        K = strike_for(day, c if SIDE == "CE" else -c, SIDE, 0)
        st = stop if stop is not None else (1.0 if trail else None)
        r = trade(day, SIDE, K, HM[m], HM[x_m], stop_pct=st, target_pct=target, trail=trail)
        if r is not None:
            total += r; n += 1
        busy_until = nxt_down  # wait for a fresh UP flip after the next DOWN
    return total, n


def main():
    days = load()
    evs = {d: entries_and_flips(days[d]) for d in days}
    rows = []
    for stop, target, trail, tmax in itertools.product((None, 0.15, 0.25), (None, 0.2, 0.3, 0.5),
                                                       (None, (0.15, 0.5), (0.25, 0.6)), (None, 15, 30, 60)):
        res = {d: day_pnl(days[d], evs[d], stop, target, trail, tmax) for d in days}
        s1 = [v[0] for d, v in res.items() if SEARCH[0] <= d <= SEARCH[1]]
        s2 = [v[0] for d, v in res.items() if TEST[0] <= d <= TEST[1]]
        tr = sum(v[1] for v in res.values()) / len(res)
        rows.append(((stop, target, trail, tmax), stats(s1), stats(s2), len(s1), len(s2), tr))
    rows.sort(key=lambda r: -r[1][0])
    lab = lambda c: (f"stop {('-' + format(c[0], '.0%')) if c[0] else 'none':5} target {('+' + format(c[1], '.0%')) if c[1] else 'none':5} "  # noqa: E731
                     f"trail {('+' + format(c[2][0], '.0%') + ' keep ' + format(c[2][1], '.0%')) if c[2] else 'none':14} "
                     f"time {str(c[3]) + 'm' if c[3] else 'flip':4}")
    base = next(r for r in rows if r[0] == (None, None, None, None))
    print(f"SIDE {SIDE}")
    print(f"baseline (exit on the DOWN flip): {base[5]:.1f} trades/day | SEARCH {fmt(base[1], base[3])} | TEST {fmt(base[2], base[4])}")
    print("\nTop 12 of 144 by SEARCH avg per day (TEST shown, judged once):")
    for c, a, b, n1, n2, tr in rows[:12]:
        ok = a[1] >= 2.5 and b[0] > 0 and b[1] >= 2
        print(f" {'PASS' if ok else '    '} {lab(c)} {tr:.1f}/day | SEARCH {fmt(a, n1)} | TEST {fmt(b, n2)}")
    print(f"\ncells positive in SEARCH: {sum(1 for r in rows if r[1][0] > 0)}; in TEST: {sum(1 for r in rows if r[2][0] > 0)}; "
          f"in both: {sum(1 for r in rows if r[1][0] > 0 and r[2][0] > 0)}; passing: {sum(1 for r in rows if r[1][1] >= 2.5 and r[2][0] > 0 and r[2][1] >= 2)}")
    best_test = max(rows, key=lambda r: r[2][0])
    print(f"best TEST cell (hindsight, not a pick): {lab(best_test[0])} | SEARCH {fmt(best_test[1], best_test[3])} | TEST {fmt(best_test[2], best_test[4])}")


if __name__ == "__main__":
    main()
