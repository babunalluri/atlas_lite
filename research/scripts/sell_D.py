#!/usr/bin/env python3
"""Family D: the lead (k3 strangle, stop +100%, close entry, realistic fills) traded only when options look rich.
Filters known at the entry close: VIX >= 13 / 15; VIX / RV10 >= 1.0 / 1.2 / 1.4 (RV10 = annualised stdev of the last
10 daily NIFTY log returns, %); VIX in the top half of its past 250 sessions. Distances ±1% and ±1.5%. SEARCH first,
then the same table on VALID (cells fixed before the validation run: every cell is shown in both)."""
import math
import sys
from statistics import pstdev

import sellkit as K
import sell_C as C

D = C.D
sess = D.sessions


def rv10(d):
    i = sess.index(d)
    if i < 11:
        return None
    cl = [D.spot[x]["c"] for x in sess[i - 10: i + 1]]
    rets = [math.log(cl[j + 1] / cl[j]) for j in range(10)]
    return pstdev(rets) * math.sqrt(252) * 100


def vix_rank(d):
    i = sess.index(d)
    past = [D.vix.get(x) for x in sess[max(0, i - 250): i] if D.vix.get(x)]
    v = D.vix.get(d)
    if v is None or len(past) < 100:
        return None
    return sum(1 for p in past if p < v) / len(past)


def ratio(d):
    r = rv10(d)
    return (D.vix.get(d) or 0) / r if r else 0.0


FILTERS = {
    "none": lambda d: True,
    "VIX>=13": lambda d: (D.vix.get(d) or 0) >= 13,
    "VIX>=15": lambda d: (D.vix.get(d) or 0) >= 15,
    "VIX/RV>=1.0": lambda d: ratio(d) >= 1.0,
    "VIX/RV>=1.2": lambda d: ratio(d) >= 1.2,
    "VIX/RV>=1.4": lambda d: ratio(d) >= 1.4,
    "VIX rank>=50%": lambda d: (vix_rank(d) or 0) >= 0.5,
}

if __name__ == "__main__":
    for dist in (0.01, 0.015):
        print(f"== strangle ±{dist:.1%}, k3, stop +100%")
        for name, f in FILTERS.items():
            line = f"  {name:14}"
            for per, lab in ((K.SEARCH, "search"), (K.VALID, "valid")):
                rs = []
                for e in D.expiries:
                    if not (per[0] <= e <= per[1]):
                        continue
                    d = D.session_before(e, 3)
                    if d is None or not f(d):
                        continue
                    r = C.trade(e, 3, dist, dist, 1.0)
                    if r:
                        rs.append(r)
                s = K.stats(rs)
                line += f" | {lab} " + (f"n {s['n']:3d} avg ₹{s['avg']:5,.0f} t {s['t']:4.1f} worst ₹{s['worst']:7,.0f} dd ₹{s['dd']:8,.0f}"
                                        if s.get("n", 0) >= 5 else f"n {s.get('n', 0)}")
            print(line)
