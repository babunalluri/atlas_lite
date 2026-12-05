#!/usr/bin/env python3
"""Family G: variations of the live eve book (the one rule that held in 2025-26 once real 09:16 prices are used).
Protocol (new, fixed before running): pick on 2019-24 (each of 2019-22 and 2023-24 must be positive, ranking by t on
2019-24); the 2025-26 numbers are printed too but are NOT used to pick (the current rule's 2025-26 was already seen in
the re-score, so 2025-26 is a weaker check for this family). Realistic fills: open entries sell 6% below the open
print (measured), close entries 1% below the close; stops 5% worse. Grid: entry {open / close} x sessions before
expiry {1, 2} x distance {0.75, 1, 1.25, 1.5, 2}% x leg stop {+75, +100, +150%} = 60 cells."""
import itertools

import sellkit as K

D = K.Data()


def eve(exp, k, at_open, dist, stop):
    d = D.session_before(exp, k)
    if d is None:
        return None
    F = D.spot[d]["o"] if at_open else D.spot[d]["c"]
    kc, kp = D.nearest(d, exp, "CE", F * (1 + dist)), D.nearest(d, exp, "PE", F * (1 - dist))
    if kc is None or kp is None:
        return None
    return K.run_trade(D, d, [K.Leg(exp, kc, "CE", -1, stop), K.Leg(exp, kp, "PE", -1, stop)], 210_000.0,
                       0.05, 0.06 if at_open else 0.01, at_open=at_open)


if __name__ == "__main__":
    PICK = ("2019-01-01", "2024-12-31")
    rows = []
    for at_open, k, dist, stop in itertools.product((True, False), (1, 2), (0.0075, 0.01, 0.0125, 0.015, 0.02),
                                                    (0.75, 1.0, 1.5)):
        res = {e: eve(e, k, at_open, dist, stop) for e in D.expiries}
        res = [r for r in res.values() if r]
        sp, s1, s2, s3 = (K.stats(res, PICK), K.stats(res, K.SEARCH), K.stats(res, K.VALID), K.stats(res, K.FINAL))
        rows.append(((at_open, k, dist, stop), sp, s1, s2, s3))
    rows.sort(key=lambda x: -x[1]["t"])
    print("Family G (eve variants), ranked by t on 2019-24; 2025-26 shown, not used to pick")
    for (at_open, k, dist, stop), sp, s1, s2, s3 in rows:
        ok = s1["avg"] > 0 and s2["avg"] > 0
        print(f"  {'open ' if at_open else 'close'} k{k} ±{dist:5.2%} stop +{stop:.0%} {'OK ' if ok else '   '}| 2019-24 avg ₹{sp['avg']:5,.0f} "
              f"t {sp['t']:4.1f} | 19-22 ₹{s1['avg']:5,.0f} | 23-24 ₹{s2['avg']:5,.0f} t {s2['t']:4.1f} | 25-26 ₹{s3['avg']:6,.0f} "
              f"t {s3['t']:4.1f} worst ₹{s3['worst']:7,.0f} dd ₹{s3['dd']:8,.0f}")
