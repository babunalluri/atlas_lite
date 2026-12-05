#!/usr/bin/env python3
"""Family F: management of the lead (k3 strangle ±1 / ±1.5%, close entry, realistic fills). Exits checked on closes:
profit take at 50 / 70% of the credit; exit at the close the session BEFORE expiry (skip expiry-day gamma); whole-
position stop at -100% / -150% of the credit on a close (in addition to or instead of the +100% leg stops)."""
import sellkit as K
import sell_C as C

D = C.D


def run(exp, dist, leg_stop, take=None, pos_stop=None, exit_before=False):
    d = D.session_before(exp, 3)
    if d is None:
        return None
    F = D.spot[d]["c"]
    kc, kp = D.nearest(d, exp, "CE", F * (1 + dist)), D.nearest(d, exp, "PE", F * (1 - dist))
    if kc is None or kp is None:
        return None
    end = D.session_before(exp, 1) if exit_before else None
    return K.run_trade(D, d, [K.Leg(exp, kc, "CE", -1, leg_stop), K.Leg(exp, kp, "PE", -1, leg_stop)], 210_000.0,
                       C.WORSE, C.RICH, exit_day=end, pos_stop=pos_stop, take=take)


VARIANTS = [
    ("lead: leg stop +100%, hold to expiry", dict(leg_stop=1.0)),
    ("+ take profit 50% of credit", dict(leg_stop=1.0, take=0.5)),
    ("+ take profit 70% of credit", dict(leg_stop=1.0, take=0.7)),
    ("+ exit the session before expiry", dict(leg_stop=1.0, exit_before=True)),
    ("leg stop + position stop -100% (close)", dict(leg_stop=1.0, pos_stop=1.0)),
    ("position stop -100% only (close)", dict(leg_stop=None, pos_stop=1.0)),
    ("position stop -150% only (close)", dict(leg_stop=None, pos_stop=1.5)),
]

if __name__ == "__main__":
    for dist in (0.01, 0.015):
        print(f"== strangle ±{dist:.1%}, k3")
        for name, kw in VARIANTS:
            out = []
            for per, lab in ((K.SEARCH, "search"), (K.VALID, "valid")):
                s = K.stats([r for r in (run(e, dist, **kw) for e in D.expiries if per[0] <= e <= per[1]) if r])
                out.append(f"{lab} avg ₹{s['avg']:5,.0f} t {s['t']:4.1f} worst ₹{s['worst']:7,.0f} dd ₹{s['dd']:8,.0f}")
            print(f"  {name:40} | " + " | ".join(out))
