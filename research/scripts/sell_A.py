#!/usr/bin/env python3
"""Family A: expiry-week short strangles / straddles, entered at a close k sessions before expiry, held to expiry.
SEARCH period only (2019-22). Grid (192): k 1-4 x distance 0 / 0.5 / 1 / 1.5 / 2 / 3% x leg stop none / +50% / +100% /
+200% x wings none / 2% further out. Margin: naked ₹1.5L a lot; with wings (2% beyond the shorts) one side's width x 65
+ ₹15k. Prints all cells sorted by t, then the top cells' neighbours.
"""

from __future__ import annotations

import itertools
import sys

import sellkit as K

D = K.Data()


def strangle(exp: str, k: int, dist: float, stop: float | None, wing: float | None):
    d = D.session_before(exp, k)
    if d is None:
        return None
    F = D.spot[d]["c"]
    kc = D.nearest(d, exp, "CE", F * (1 + dist))
    kp = D.nearest(d, exp, "PE", F * (1 - dist))
    if kc is None or kp is None:
        return None
    legs = [K.Leg(exp, kc, "CE", -1, stop), K.Leg(exp, kp, "PE", -1, stop)]
    margin = 150_000.0
    if wing:
        wc = D.nearest(d, exp, "CE", kc * (1 + wing))
        wp = D.nearest(d, exp, "PE", kp * (1 - wing))
        if wc is None or wp is None or wc <= kc or wp >= kp:
            return None
        legs += [K.Leg(exp, wc, "CE", +1), K.Leg(exp, wp, "PE", +1)]
        margin = max(wc - kc, kp - wp) * K.QTY + 15_000
    return K.run_trade(D, d, legs, margin)


def main() -> None:
    period = K.SEARCH if "--all" not in sys.argv else None
    exps = [e for e in D.expiries if period is None or period[0] <= e <= period[1]]
    rows = []
    for k, dist, stop, wing in itertools.product((1, 2, 3, 4), (0.0, 0.005, 0.01, 0.015, 0.02, 0.03),
                                                 (None, 0.5, 1.0, 2.0), (None, 0.02)):
        res = [r for r in (strangle(e, k, dist, stop, wing) for e in exps) if r]
        s = K.stats(res)
        if s.get("n", 0) >= 5:
            rows.append(((k, dist, stop, wing), s))
    rows.sort(key=lambda x: -x[1]["t"])
    print(f"Family A, search 2019-22, {len(rows)} cells (expiries {len(exps)})")
    for (k, dist, stop, wing), s in rows:
        print(f"  k{k} dist {dist:5.1%} stop {str(stop):4} wing {str(wing):4} | {K.fmt(s)}")


if __name__ == "__main__":
    main()
