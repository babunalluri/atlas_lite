#!/usr/bin/env python3
"""SENSEX weekly selling on real BSE prices (data/bse_fo_bhav, Jan 2024 - Nov 2026), same kit and fills as NIFTY.
Only strikes that TRADED that day are used (untraded rows carry a theoretical close). Lot 20; margin ~Rs 2.1L (similar
notional to a NIFTY lot). Protocol fixed before running: SEARCH Jan 2024 - Jun 2025, TEST Jul 2025 - Nov 2026 (one
look). Grid: entry at the close k = 1, 2, 3 sessions before expiry, and at expiry-day open (open print - 6%, as
measured on NIFTY) x distance ATM / 0.5 / 1 / 1.5 / 2% x leg stop none / +50% / +100%."""
import glob
import itertools
import pickle
from pathlib import Path

import sellkit as K

K.QTY = 20


class SData:
    def __init__(self):
        self.close, self.ohlc, self.spot = {}, {}, {}
        for f in sorted(glob.glob("/Users/babunalluri/MyWork/atlas_lite/data/bse_fo_bhav/*.pkl")):
            d = Path(f).stem
            d = f"{d[:4]}-{d[4:6]}-{d[6:]}"
            rows = pickle.loads(Path(f).read_bytes())
            tr = [r for r in rows if r[3] and r[3] > 0 and r[6] and r[6] > 0]
            if not tr:
                continue
            # on an expiry day the close column holds the settlement (SENSEX) value: use the last traded price
            cl = lambda r: float(r[7]) if r[0] == d else float(r[6])  # noqa: E731
            self.close[d] = {(r[0], int(r[1]), r[2]): cl(r) for r in tr}
            self.ohlc[d] = {(r[0], int(r[1]), r[2]): (float(r[3]), float(r[4]), float(r[5]), cl(r)) for r in tr}
            s = float(tr[0][8])
            self.spot[d] = {"o": s, "h": s, "l": s, "c": s}
        self.sessions = sorted(self.close)
        exps = set()
        for d in self.sessions:
            exps |= {k[0] for k in self.close[d]}
        self.expiries = sorted(e for e in exps if e in self.close)
        self.vix = {}

    strikes = K.Data.strikes
    nearest = K.Data.nearest
    session_before = K.Data.session_before


D = SData()
SEARCH, TEST = ("2024-01-01", "2025-06-30"), ("2025-07-01", "2026-12-31")


def trade(exp, k, dist, stop, at_open=False):
    d = D.session_before(exp, k)
    if d is None:
        return None
    F = D.spot[d]["c"]
    if dist == 0:
        kc = kp = D.nearest(d, exp, "CE", F)
    else:
        kc, kp = D.nearest(d, exp, "CE", F * (1 + dist)), D.nearest(d, exp, "PE", F * (1 - dist))
    if kc is None or kp is None:
        return None
    return K.run_trade(D, d, [K.Leg(exp, kc, "CE", -1, stop), K.Leg(exp, kp, "PE", -1, stop)], 210_000.0,
                       0.05, 0.06 if at_open else 0.01, at_open=at_open)


if __name__ == "__main__":
    print(f"SENSEX sessions {len(D.sessions)} ({D.sessions[0]} .. {D.sessions[-1]}), expiries {len(D.expiries)}")
    rows = []
    for (k, at_open), dist, stop in itertools.product(((0, True), (1, False), (2, False), (3, False)),
                                                      (0.0, 0.005, 0.01, 0.015, 0.02), (None, 0.5, 1.0)):
        res = [r for r in (trade(e, k, dist, stop, at_open) for e in D.expiries) if r]
        s1, s2 = K.stats(res, SEARCH), K.stats(res, TEST)
        if s1.get("n", 0) >= 5:
            rows.append(((k, at_open, dist, stop), s1, s2))
    rows.sort(key=lambda x: -x[1]["t"])
    for (k, at_open, dist, stop), s1, s2 in rows:
        lab = "expiry open" if at_open else f"close k{k}"
        t2 = (f"TEST n {s2['n']:3d} avg ₹{s2['avg']:6,.0f} t {s2['t']:4.1f} worst ₹{s2['worst']:7,.0f} dd ₹{s2['dd']:8,.0f}"
              if s2.get("n", 0) >= 5 else "TEST -")
        print(f"  {lab:11} ±{dist:4.1%} stop {str(stop):4} | SEARCH n {s1['n']:3d} avg ₹{s1['avg']:6,.0f} t {s1['t']:4.1f} "
              f"worst ₹{s1['worst']:7,.0f} | {t2}")
