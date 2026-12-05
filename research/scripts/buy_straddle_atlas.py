#!/usr/bin/env python3
"""Study 2 — LONG ATM straddle atlas on real 1-min option prices: where (time of day x holding time x day type) do
buyers get paid? Direction-free, so it measures whether options are under-priced for the move that follows.

FROZEN before running. Strike nearest NIFTY at the minute before T. Buy CE and PE at T's 1-min open + 0.5 each, sell at
the exit minute's close - 0.5 each, Kite charges, 1 lot. T = 09:16, 09:30, then every 15 min to 14:45; hold h = 15, 30,
60 min or to 15:14 (exit capped at 15:14). Day types: expiry day (E0), day before expiry (E1), other days (E2+).
PASS: SEARCH (Aug 2023 - Dec 2024) t >= 3 (many cells) and TEST (Jan 2025 - Jul 2026) avg > 0 with t >= 2.
"""
import sys
from collections import defaultdict

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HM, SEARCH, TEST, fmt, load, mins, stats, trade  # noqa: E402


def main():
    days = load()
    ds = sorted(days)
    exp = [d for d in ds if days[d]["expiry_day"]]
    dtype = {}
    for d in ds:
        if days[d]["expiry_day"]:
            dtype[d] = "E0"
        else:
            nxt = next((e for e in exp if e > d), None)
            between = [x for x in ds if d < x < nxt] if nxt else [1]
            dtype[d] = "E1" if nxt and not between else "E2+"
    Ts = ["09:16", "09:30"] + [HM[m] for m in range(mins("09:45"), mins("14:45") + 1, 15)]
    cells = defaultdict(dict)
    for d in ds:
        day, idx = days[d], days[d]["idx"]
        for T in Ts:
            prev = HM[mins(T) - 1]
            if prev not in idx:
                continue
            K = round(idx[prev][3] / 50) * 50
            for h in (15, 30, 60, None):
                X = "15:14" if h is None else HM[min(mins(T) + h, mins("15:14"))]
                if X <= T:
                    continue
                a = trade(day, "CE", K, T, X)
                b = trade(day, "PE", K, T, X)
                if a is None or b is None:
                    continue
                cells[(dtype[d], T, h)][d] = a + b
    rows = []
    for key, res in cells.items():
        s1 = [v for d, v in res.items() if SEARCH[0] <= d <= SEARCH[1]]
        s2 = [v for d, v in res.items() if TEST[0] <= d <= TEST[1]]
        if len(s1) < 20 or len(s2) < 20:
            continue
        rows.append((key, stats(s1), stats(s2), len(s1), len(s2)))
    print(f"cells {len(rows)}")
    for lab, keyf in (("best SEARCH t", lambda r: -r[1][1]), ("best TEST t", lambda r: -r[2][1])):
        print(f"\n{lab}:")
        for (dt, T, h), a, b, n1, n2 in sorted(rows, key=keyf)[:15]:
            ok = a[1] >= 3 and b[0] > 0 and b[1] >= 2
            print(f" {'PASS' if ok else '    '} {dt:3} {T} hold {str(h or 'to 15:14'):8} | SEARCH {fmt(a, n1)} | TEST {fmt(b, n2)}")
    print(f"\ncells passing: {sum(1 for r in rows if r[1][1] >= 3 and r[2][0] > 0 and r[2][1] >= 2)}")
    print("\naverage by day type (all T, h) SEARCH / TEST avg ₹ per straddle:")
    for dt in ("E0", "E1", "E2+"):
        a = [r[1][0] for r in rows if r[0][0] == dt]
        b = [r[2][0] for r in rows if r[0][0] == dt]
        print(f"  {dt}: {sum(a) / len(a):+,.0f} / {sum(b) / len(b):+,.0f}  (share of cells > 0: {sum(1 for x in a if x > 0)}/{len(a)}, {sum(1 for x in b if x > 0)}/{len(b)})")


if __name__ == "__main__":
    main()
