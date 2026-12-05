#!/usr/bin/env python3
"""Family C on the lead (k3 naked strangle, close entry): asymmetric distances, one side only, stop multiple.
SEARCH 2019-22, realistic fills (stops 5% worse, sales 1% cheaper). Margin Rs 2.1L for two legs, Rs 1.45L for one
(Kite, 2 Dec). Grid: call distance {none, 0.5, 1, 1.5, 2}% x put distance {none, 1, 1.5, 2, 2.5}% x stop {+75, +100,
+150%} = 72 cells (both-none dropped)."""
import itertools

import sellkit as K

D = K.Data()
WORSE, RICH = 0.05, 0.01


def trade(exp, k, cd, pd, stop, period_ok=True):
    d = D.session_before(exp, k)
    if d is None:
        return None
    F = D.spot[d]["c"]
    legs = []
    if cd is not None:
        kc = D.nearest(d, exp, "CE", F * (1 + cd))
        if kc is None:
            return None
        legs.append(K.Leg(exp, kc, "CE", -1, stop))
    if pd is not None:
        kp = D.nearest(d, exp, "PE", F * (1 - pd))
        if kp is None:
            return None
        legs.append(K.Leg(exp, kp, "PE", -1, stop))
    return K.run_trade(D, d, legs, 210_000.0 if len(legs) == 2 else 145_000.0, WORSE, RICH)


if __name__ == "__main__":
    exps = [e for e in D.expiries if K.SEARCH[0] <= e <= K.SEARCH[1]]
    rows = []
    for cd, pd, stop in itertools.product((None, 0.005, 0.01, 0.015, 0.02), (None, 0.01, 0.015, 0.02, 0.025),
                                          (0.75, 1.0, 1.5)):
        if cd is None and pd is None:
            continue
        s = K.stats([r for r in (trade(e, 3, cd, pd, stop) for e in exps) if r])
        rows.append(((cd, pd, stop), s))
    rows.sort(key=lambda x: -x[1]["t"])
    for (cd, pd, stop), s in rows:
        f = lambda v: "  -  " if v is None else f"{v:4.1%}"
        print(f"  call {f(cd)} put {f(pd)} stop +{stop:.0%} | {K.fmt(s)}")
