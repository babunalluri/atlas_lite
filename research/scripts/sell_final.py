#!/usr/bin/env python3
"""FINAL test, 2025-01 .. 2026-11, run once (candidates fixed 2 Dec 2026 night before this run, from the search and
validation of families A-D, F; doc/research/selling-search.md). Every period shown for each candidate."""
import sellkit as K
import sell_C as C
import sell_D as DD

D = C.D
CANDS = [
    ("1 PRIMARY k3 ±1.5% leg stop +100%", 0.015, None),
    ("2 k3 ±1.0% leg stop +100%", 0.01, None),
    ("3 k3 ±1.5% only when VIX >= 15", 0.015, DD.FILTERS["VIX>=15"]),
]
for worse, rich, lab in ((0.05, 0.01, "realistic fills (stops 5% worse, sales 1% cheaper)"),
                         (0.2, 0.03, "harsh fills (stops 20% worse, sales 3% cheaper)")):
    C.WORSE, C.RICH = worse, rich
    print(f"=== {lab}")
    for name, dist, filt in CANDS:
        print(f"  {name}")
        for per, pl in ((K.SEARCH, "search 2019-22"), (K.VALID, "valid  2023-24"), (K.FINAL, "FINAL  2025-26")):
            rs = []
            for e in D.expiries:
                if not (per[0] <= e <= per[1]):
                    continue
                d = D.session_before(e, 3)
                if d is None or (filt and not filt(d)):
                    continue
                r = C.trade(e, 3, dist, dist, 1.0)
                if r:
                    rs.append(r)
            s = K.stats(rs)
            yrs = " ".join(f"{y} ₹{v:,.0f}" for y, v in sorted(s.get("years", {}).items()))
            print(f"     {pl}: {K.fmt(s)} | {yrs}")
