#!/usr/bin/env python3
"""Check of the SENSEX eve-close strangle with expiry-day option prices MODELLED from the index's own minute path
(Kite 1-min index history), instead of BSE's unreliable expiry-day open / high prints. Same model on NIFTY, where NSE's
daily data is good, to see whether the model reproduces the real-data result.

Rule: at the eve close sell the CE / PE nearest S*(1 +- 0.5%) at the real closing price (minus `rich`, minus 1 pt).
Each leg's volatility is implied from that price (Black-Scholes, r = 0) with time to the expiry close = one session
plus an overnight worth OVERNIGHT_SHARE of a session's variance. Expiry day: each minute the leg is priced at the index
bar's adverse extreme (CE at the high, PE at the low) with the time left to 15:30; the first price >= 1.5x the entry
price triggers the stop, filled at that price if it came at the 09:15 open (a gap), else at the stop level, + 1 pt.
Unstopped legs are bought back at the 15:14 price + 1 pt. Kite charges. 2024-01 .. 2026-11."""
import io
import contextlib
import json
import math
import sys
from collections import defaultdict
from statistics import mean, pstdev

import sellkit as K

with contextlib.redirect_stdout(io.StringIO()):
    import sell_sensex as SX

OVERNIGHT_SHARE = float(sys.argv[1]) if len(sys.argv) > 1 else 0.4
SESSION_MIN = 375.0
YEAR_MIN = SESSION_MIN * 252


def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(S, Kx, T, v, typ):
    if T <= 0 or v <= 0:
        return max(0.0, S - Kx) if typ == "CE" else max(0.0, Kx - S)
    d1 = (math.log(S / Kx) + 0.5 * v * v * T) / (v * math.sqrt(T))
    d2 = d1 - v * math.sqrt(T)
    return S * ncdf(d1) - Kx * ncdf(d2) if typ == "CE" else Kx * ncdf(-d2) - S * ncdf(-d1)


def implied(price, S, Kx, T, typ):
    lo, hi = 0.005, 3.0
    if bs(S, Kx, T, hi, typ) < price:
        return hi
    for _ in range(60):
        mid = (lo + hi) / 2
        if bs(S, Kx, T, mid, typ) < price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def minute_bars(path):
    days = defaultdict(list)
    for b in json.load(open(path))["bars"]:
        days[b["t"][:10]].append((b["t"][11:16], b["o"], b["h"], b["l"], b["c"]))
    return days


def mins_left(hm):
    return 15 * 60 + 30 - (int(hm[:2]) * 60 + int(hm[3:]))


def trade(D, M, qty, e, dist, stop, rich):
    d = D.session_before(e, 1)
    if d is None or e not in M or d not in M:
        return None
    S0 = M[d][-1][4]
    legs = []
    for typ, tgt in (("CE", S0 * (1 + dist)), ("PE", S0 * (1 - dist))):
        k = D.nearest(d, e, typ, tgt)
        p = D.close.get(d, {}).get((e, k, typ)) if k else None
        if not p:
            return None
        legs.append([typ, k, p])
    T0 = (1 + OVERNIGHT_SHARE) / 252
    fills, pnl = [], 0.0
    for typ, k, p in legs:
        v = implied(p, S0, k, T0, typ)
        sale = max(0.05, p * (1 - rich) - 1)
        lvl = p * (1 + stop)
        out = None
        for i, (hm, o, h, l, c) in enumerate(M[e]):
            if hm > "15:14":
                break
            T = mins_left(hm) / YEAR_MIN
            if i == 0:
                po = bs(o, k, T, v, typ)
                if po >= lvl:
                    out = po + 1
                    break
            px = bs(h if typ == "CE" else l, k, T, v, typ)
            if px >= lvl:
                out = lvl * 1.05 + 1  # measured paper stop slippage ~5% of the level distance, kept generous
                break
            if hm == "15:14":
                out = bs(c, k, T, v, typ) + 1
        if out is None:
            hm, o, h, l, c = M[e][-1]
            out = bs(c, k, mins_left(hm) / YEAR_MIN, v, typ) + 1
        pnl += (sale - out) * qty
        fills += [(sale, qty, "sell"), (out, qty, "buy")]
    return pnl - K.kite_nfo_charges(fills)["total"]


def t_of(xs):
    return mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 1 and pstdev(xs) else 0.0


def main():
    N = K.Data()
    nifty_m = minute_bars("/Users/babunalluri/MyWork/atlas_lite/data/kite_history/nifty_1m_long.json")
    sensex_m = minute_bars("/Users/babunalluri/MyWork/atlas_lite/data/kite_history/sensex_1m_long.json")
    P = ("2024-01-01", "2026-12-31")
    print(f"overnight share of a session's variance: {OVERNIGHT_SHARE}")
    for name, D, M, qty, rich in (("NIFTY", N, nifty_m, 65, 0.01), ("SENSEX", SX.D, sensex_m, 20, 0.03)):
        for dist, stop in ((0.005, 0.5), (0.005, None), (0.0, 0.5), (0.01, 0.5)):
            st = stop if stop is not None else 1e9
            mod = {e: trade(D, M, qty, e, dist, st, rich) for e in D.expiries if P[0] <= e <= P[1]}
            mod = {e: v for e, v in mod.items() if v is not None}
            K.QTY = qty
            real = {}
            for e in mod:
                d = D.session_before(e, 1)
                F = D.spot[d]["c"]
                kc, kp = D.nearest(d, e, "CE", F * (1 + dist)), D.nearest(d, e, "PE", F * (1 - dist))
                r = K.run_trade(D, d, [K.Leg(e, kc, "CE", -1, stop), K.Leg(e, kp, "PE", -1, stop)], 1.0, 0.05, rich)
                if r:
                    real[e] = r.pnl
            common = [e for e in mod if e in real]
            xm, xr = [mod[e] for e in common], [real[e] for e in common]
            corr = (sum((a - mean(xm)) * (b - mean(xr)) for a, b in zip(xm, xr)) /
                    (len(xm) * pstdev(xm) * pstdev(xr))) if pstdev(xm) and pstdev(xr) else 0
            print(f"  {name:6} ±{dist:.1%} stop {('+' + format(stop, '.0%')) if stop else 'none':5} | MODEL avg ₹{mean(xm):6,.0f} "
                  f"t {t_of(xm):4.1f} won {sum(1 for x in xm if x > 0) / len(xm):.0%} | DAILY-DATA avg ₹{mean(xr):6,.0f} "
                  f"t {t_of(xr):4.1f} | weeks {len(common)} corr {corr:.2f}")


if __name__ == "__main__":
    main()
