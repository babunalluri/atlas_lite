"""Family A validation: the search's top neighbourhood (chosen on 2019-22 before this run) on 2023-24, normal and
stressed fills (stops 20% worse, sales 3% cheaper). The current eve book (k1, 1%, +100%) is the reference."""
import sellkit as K
import sell_A as A

CELLS = [(3, 0.01, 1.0), (3, 0.005, 1.0), (2, 0.005, 1.0), (3, 0.015, 1.0), (2, 0.0, 1.0), (3, 0.0, 1.0),
         (1, 0.01, 1.0)]  # last = current eve book


def run(k, dist, stop, worse, rich, period):
    out = []
    for e in A.D.expiries:
        if not (period[0] <= e <= period[1]):
            continue
        d = A.D.session_before(e, k)
        if d is None:
            continue
        F = A.D.spot[d]["c"]
        kc, kp = A.D.nearest(d, e, "CE", F * (1 + dist)), A.D.nearest(d, e, "PE", F * (1 - dist))
        if kc is None or kp is None:
            continue
        r = K.run_trade(A.D, d, [K.Leg(e, kc, "CE", -1, stop), K.Leg(e, kp, "PE", -1, stop)], 150_000.0, worse, rich)
        if r:
            out.append(r)
    return out


for worse, rich, label in ((0.0, 0.0, "normal fills"), (0.2, 0.03, "STRESSED fills")):
    print(f"== {label}")
    for k, dist, stop in CELLS:
        s1 = K.stats(run(k, dist, stop, worse, rich, K.SEARCH))
        s2 = K.stats(run(k, dist, stop, worse, rich, K.VALID))
        tag = " (current eve book)" if k == 1 else ""
        print(f"  k{k} {dist:4.1%} stop {stop}{tag}\n     search {K.fmt(s1)}\n     VALID  {K.fmt(s2)} years "
              + " ".join(f"{y} ₹{v:,.0f}" for y, v in sorted(s2.get('years', {}).items())))
