#!/usr/bin/env python3
"""Family B: iron condors / iron flies (defined risk), entered at a close k sessions before expiry, held to expiry.
SEARCH 2019-22 only. Grid (k 1-4 x short distance 0 / 0.5 / 1 / 1.5 / 2% x wing distance beyond the shorts 1 / 2 /
3.5% x short-leg stop none / +100%) = 120 cells. Fills: realistic stress already on (stops 5% worse, sales 1% cheaper;
the measured paper stop slippage was +2-3% of the distance, 2 Dec). Margin from Kite's basket calculator on 2 Dec
(NIFTY ~25,670): about Rs 64k + Rs 60 x the wing width in points (79k at 250 pts, 91k at 450, 118k at 900); naked
strangle Rs 2.1L. Score: Rs per week per lot and per Rs 1 lakh of margin."""
import itertools
import sys

import sellkit as K

D = K.Data()
WORSE, RICH = 0.05, 0.01


def condor(exp, k, dist, wing, stop, worse=WORSE, rich=RICH):
    d = D.session_before(exp, k)
    if d is None:
        return None
    F = D.spot[d]["c"]
    kc, kp = D.nearest(d, exp, "CE", F * (1 + dist)), D.nearest(d, exp, "PE", F * (1 - dist))
    if kc is None or kp is None:
        return None
    legs = [K.Leg(exp, kc, "CE", -1, stop), K.Leg(exp, kp, "PE", -1, stop)]
    if wing is None:
        margin = 210_000.0
    else:
        wc, wp = D.nearest(d, exp, "CE", kc + F * wing), D.nearest(d, exp, "PE", kp - F * wing)
        if wc is None or wp is None or wc <= kc or wp >= kp:
            return None
        legs += [K.Leg(exp, wc, "CE", +1), K.Leg(exp, wp, "PE", +1)]
        margin = 64_000 + 60 * max(wc - kc, kp - wp)
    return K.run_trade(D, d, legs, margin, worse, rich)


def grid(period):
    exps = [e for e in D.expiries if period[0] <= e <= period[1]]
    rows = []
    for k, dist, wing, stop in itertools.product((1, 2, 3, 4), (0.0, 0.005, 0.01, 0.015, 0.02),
                                                 (None, 0.01, 0.02, 0.035), (None, 1.0)):
        res = [r for r in (condor(e, k, dist, wing, stop) for e in exps) if r]
        s = K.stats(res)
        if s.get("n", 0) >= 5:
            rows.append(((k, dist, wing, stop), s))
    return rows


if __name__ == "__main__":
    rows = grid(K.SEARCH)
    rows.sort(key=lambda x: -x[1]["per_lakh"] if x[1]["t"] >= 2.5 else 1e9 - x[1]["t"])
    print(f"Family B (+ naked reference), search 2019-22, realistic fills, {len(rows)} cells; sorted by Rs per Rs 1L "
          f"among cells with t >= 2.5, then the rest by t")
    for (k, dist, wing, stop), s in rows:
        print(f"  k{k} short ±{dist:4.1%} wing {('+' + format(wing, '.1%')) if wing else 'none':6} stop {str(stop):4} | "
              f"{K.fmt(s)} margin ₹{s['margin']/1000:4.0f}k")
