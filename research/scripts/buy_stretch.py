#!/usr/bin/env python3
"""Study 1 — afternoon STRETCH follow on real option prices (the old 'LEAD': NIFTY >= +-0.75% from the open at 14:00,
follow it; +13.9 / +14.6 NIFTY pts gross 2019-26, but judged on only 20 real-price days).

FROZEN before running. At E, if NIFTY's last closed 1-min close is >= X% above the 09:15 open buy the CE, <= -X% buy the
PE (strike: ATM / 100 pts in the money / 100 pts out, by the spot at E-1), bought at E's open + 0.5, sold at the exit
minute's close - 0.5. No stop. Grid E {13:30, 14:00, 14:30} x X {0.5, 0.75, 1.0}% x strike {ATM, ITM100, OTM100} x
exit {15:00, 15:14} = 54 cells. PASS: SEARCH t >= 2.5 and TEST avg > 0 with t >= 2.
"""
import itertools
import sys

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HM, SEARCH, TEST, fmt, load, mins, stats, strike_for, trade  # noqa: E402


def main():
    days = load()
    print(f"days {len(days)} ({min(days)} .. {max(days)}), expiry days {sum(1 for d in days.values() if d['expiry_day'])}")
    rows = []
    for E, X, (sname, off), XT in itertools.product(("13:30", "14:00", "14:30"), (0.5, 0.75, 1.0),
                                                     (("ATM", 0), ("ITM100", 100), ("OTM100", -100)), ("15:00", "15:14")):
        res = {}
        for d, day in days.items():
            idx = day["idx"]
            o = idx["09:15"][0]
            prev = HM[mins(E) - 1]
            if prev not in idx:
                continue
            c = idx[prev][3]
            mv = (c / o - 1) * 100
            if abs(mv) < X:
                continue
            side = "CE" if mv > 0 else "PE"
            r = trade(day, side, strike_for(day, c, side, off), E, XT)
            if r is not None:
                res[d] = (r, day["expiry_day"])
        s1 = [v for d, (v, _) in res.items() if SEARCH[0] <= d <= SEARCH[1]]
        s2 = [v for d, (v, _) in res.items() if TEST[0] <= d <= TEST[1]]
        rows.append(((E, X, sname, XT), stats(s1), stats(s2), len(s1), len(s2), res))
    rows.sort(key=lambda r: -r[1][1])
    print("ranked by SEARCH t (per trade, 1 lot):")
    for (E, X, sname, XT), a, b, n1, n2, _ in rows[:25]:
        ok = a[1] >= 2.5 and b[0] > 0 and b[1] >= 2
        print(f" {'PASS' if ok else '    '} {E} >= {X:.2f}% {sname:6} -> {XT} | SEARCH {fmt(a, n1)} | TEST {fmt(b, n2)}")
    print(f"cells passing: {sum(1 for r in rows if r[1][1] >= 2.5 and r[2][0] > 0 and r[2][1] >= 2)} of {len(rows)}")
    best = rows[0]
    res = best[5]
    for lab, sel in (("expiry days", True), ("non-expiry", False)):
        for per, (a, b) in (("SEARCH", SEARCH), ("TEST", TEST)):
            xs = [v for d, (v, e) in res.items() if e == sel and a <= d <= b]
            print(f"   best cell {lab:11} {per:6} {fmt(stats(xs), len(xs))}")


if __name__ == "__main__":
    main()
