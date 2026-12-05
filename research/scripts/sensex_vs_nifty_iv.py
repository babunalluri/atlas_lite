#!/usr/bin/env python3
"""Why does the eve-close strangle work on SENSEX and not on NIFTY? Implied vs realised move, eve close -> expiry close.
For each index's own expiries (2024-01 .. 2026-11): implied = ATM straddle (CE + PE at the eve close, strike nearest
the index) / index; realised = |index at expiry close - index at eve close| / index at eve. A seller of the ATM straddle
earns roughly implied - realised. Also, on each SENSEX eve date, NIFTY's ATM straddle on the same date, annualised
by its own sessions to expiry (vol = straddle / S / 0.798 / sqrt(sessions / 252)) next to SENSEX's (1 session)."""
import io
import contextlib
import math
from collections import defaultdict
from statistics import mean, median

import sellkit as K

with contextlib.redirect_stdout(io.StringIO()):
    import sell_sensex as SX

N = K.Data()
S = SX.D


def eve_rows(D, close_spot, start="2024-01-01"):
    out = []
    for e in D.expiries:
        if e < start:
            continue
        d = D.session_before(e, 1)
        if d is None or e not in close_spot or d not in close_spot:
            continue
        s0, s1 = close_spot[d], close_spot[e]
        k = D.nearest(d, e, "CE", s0)
        ce, pe = D.close.get(d, {}).get((e, k, "CE")), D.close.get(d, {}).get((e, k, "PE"))
        if not ce or not pe or abs(k - s0) / s0 > 0.003:
            continue
        out.append({"exp": e, "eve": d, "implied": (ce + pe) / s0 * 100, "realised": abs(s1 - s0) / s0 * 100,
                    "seller_pts_pct": ((ce + pe) - abs(s1 - k)) / s0 * 100})
    return out


nifty_spot = {d: v["c"] for d, v in N.spot.items()}
sensex_spot = {d: v["c"] for d, v in S.spot.items()}
rows = {"SENSEX": eve_rows(S, sensex_spot), "NIFTY": eve_rows(N, nifty_spot)}
print("Eve close -> expiry close, ATM straddle (moves in % of the index)")
for name, rs in rows.items():
    by_y = defaultdict(list)
    for r in rs:
        by_y[r["exp"][:4]].append(r)
    print(f"\n{name}: {len(rs)} expiries")
    for y, v in sorted(by_y.items()) + [("all", rs)]:
        imp, rea = mean(r["implied"] for r in v), mean(r["realised"] for r in v)
        print(f"   {y}: n {len(v):3d} | implied move {imp:.2f}% | realised {rea:.2f}% (median {median(r['realised'] for r in v):.2f}%) | "
              f"implied / realised {imp / rea:.2f} | seller keeps {mean(r['seller_pts_pct'] for r in v):+.2f}% of the index "
              f"per expiry, won {sum(1 for r in v if r['seller_pts_pct'] > 0) / len(v):.0%}")

# same-date comparison on SENSEX eves: annualised implied vol of each index's nearest straddle
pairs = []
for r in rows["SENSEX"]:
    d = r["eve"]
    if d not in N.close or d not in nifty_spot:
        continue
    exps = sorted({k[0] for k in N.close[d] if k[0] > d})
    if not exps:
        continue
    ne = exps[0]
    i0, i1 = N.sessions.index(d) if d in N.sessions else None, N.sessions.index(ne) if ne in N.sessions else None
    if i0 is None or i1 is None:
        continue
    n_sess = i1 - i0
    s0 = nifty_spot[d]
    k = N.nearest(d, ne, "CE", s0)
    ce, pe = N.close[d].get((ne, k, "CE")), N.close[d].get((ne, k, "PE"))
    if not ce or not pe:
        continue
    nv = (ce + pe) / s0 / 0.798 / math.sqrt(n_sess / 252) * 100
    sv = r["implied"] / 100 / 0.798 / math.sqrt(1 / 252) * 100
    pairs.append((d, sv, nv, n_sess, N.vix.get(d)))
print(f"\nSame date (SENSEX eve), annualised implied vol of the nearest ATM straddle: {len(pairs)} dates")
by_y = defaultdict(list)
for p in pairs:
    by_y[p[0][:4]].append(p)
for y, v in sorted(by_y.items()) + [("all", pairs)]:
    print(f"   {y}: SENSEX (1 session left) {mean(p[1] for p in v):5.1f}% | NIFTY ({mean(p[3] for p in v):.1f} sessions left) "
          f"{mean(p[2] for p in v):5.1f}% | India VIX {mean(p[4] for p in v if p[4]):5.1f} | SENSEX / NIFTY {mean(p[1] / p[2] for p in v):.2f}")
