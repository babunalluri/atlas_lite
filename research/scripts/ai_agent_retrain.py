#!/usr/bin/env python3
"""Retrain the retired ai_agent design on 712 days of real 1-min NIFTY option prices (operator 4 Dec 2026: "shall we
train that now again and back test"). Original: atlas_lite/ai_agent_model.py (ridge per action, retired 2 Nov after
~7 days of data: side choice never beat random).

FROZEN before running.
Rows: every 5 min 09:30..14:30 (decision at T from candles before T). Features (the original's minus PCR, which needs OI
the 2025-26 data lacks): bias, spot vs 09:15 open %, ADX(14, 1-min), ATR(14, 1-min) / spot %, minute of session (0-1),
NIFTY 15-min change %, strike gap (spot - ATM strike) / spot %, trading days to expiry, ATM CE and PE 15-min premium
change %, skew (CE - PE) / (CE + PE).
Actions (as the original): long_ce, long_pe, short_ce, short_pe on the ATM strike, entered at T's 1-min open (buy +0.5,
sell -0.5), closed 30 min later at the close (-0.5 / +0.5), Kite charges, 1 lot (65). Targets clipped at +-Rs 1,300
(TARGET_CLIP). Ridge lambda 1 on standardised features, one model per action.
Policy: at each slot take the action with the highest predicted net if >= Rs 150 (MIN_PREDICTED_NET); one position at a
time (next slot after the exit).
(1) Fit on SEARCH (Aug 2023 - Dec 2024), apply to TEST (Jan 2025 - Jul 2026) once.
(2) Walk-forward: refit at the start of each TEST month on all earlier days.
Random-side check (the original's promotion rule): same minutes, same long/short choice, CE or PE by coin flip (100
draws); the model must beat the random side's average.
PASS (promote): TEST net > 0 with t >= 2 (per trade) AND beats random side. Buying-only results shown separately.
"""
import math
import random
import sys
from collections import defaultdict
from statistics import mean, pstdev

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HALF, HM, LOT, SEARCH, TEST, fmt, load, mins, stats  # noqa: E402

from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

ACTIONS = ("long_ce", "long_pe", "short_ce", "short_pe")
CLIP, MIN_NET, LAM, HOLD = 1300.0, 150.0, 1.0, 30


def adx_atr(h, lo, c, n=14):
    tr, pdm, ndm = [0.0], [0.0], [0.0]
    for i in range(1, len(c)):
        tr.append(max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1])))
        up, dn = h[i] - h[i - 1], lo[i - 1] - lo[i]
        pdm.append(up if up > dn and up > 0 else 0.0); ndm.append(dn if dn > up and dn > 0 else 0.0)
    atr, ap, an, adx, out_adx, out_atr = None, None, None, None, [], []
    for i in range(len(c)):
        if i < n:
            out_adx.append(None); out_atr.append(sum(tr[1:i + 1]) / max(i, 1)); continue
        if atr is None:
            atr, ap, an = sum(tr[1:n + 1]), sum(pdm[1:n + 1]), sum(ndm[1:n + 1])
        else:
            atr, ap, an = atr - atr / n + tr[i], ap - ap / n + pdm[i], an - an / n + ndm[i]
        pdi, ndi = 100 * ap / atr if atr else 0, 100 * an / atr if atr else 0
        dx = 100 * abs(pdi - ndi) / (pdi + ndi) if pdi + ndi else 0
        adx = dx if adx is None else (adx * (n - 1) + dx) / n
        out_adx.append(adx); out_atr.append(atr / n)
    return out_adx, out_atr


def leg_px(leg, m, f, back=3):
    for k in range(back + 1):
        x = leg.get(HM[m - k])
        if x:
            return float(x[f])
    return None


def build_rows(days):
    exps = sorted(d for d, v in days.items() if v["expiry_day"])
    rows = []
    for d in sorted(days):
        day = days[d]
        idx = day["idx"]
        hms = sorted(idx)
        if len(hms) < 300:
            continue
        o = [idx[x][0] for x in hms]; h = [idx[x][1] for x in hms]; lo = [idx[x][2] for x in hms]; c = [idx[x][3] for x in hms]
        adx, atr = adx_atr(h, lo, c)
        pos = {x: i for i, x in enumerate(hms)}
        nxt = next((e for e in exps if e >= d), None)
        dleft = sum(1 for x in days if d < x <= nxt) if nxt else 0
        for m in range(mins("09:30"), mins("14:30") + 1, 5):
            T, prev = HM[m], HM[m - 1]
            if prev not in pos or HM[m - 16] not in pos:
                continue
            i = pos[prev]
            if adx[i] is None:
                continue
            spot = c[i]
            K = round(spot / 50) * 50
            ce, pe = day["opt"].get((K, "CE")), day["opt"].get((K, "PE"))
            if not ce or not pe:
                continue
            ce0, pe0 = leg_px(ce, m - 1, 3), leg_px(pe, m - 1, 3)
            ce15, pe15 = leg_px(ce, m - 16, 3), leg_px(pe, m - 16, 3)
            ceo, peo = leg_px(ce, m, 0, 0) or ce0, leg_px(pe, m, 0, 0) or pe0
            cex, pex = leg_px(ce, m + HOLD, 3, 5), leg_px(pe, m + HOLD, 3, 5)
            if None in (ce0, pe0, ce15, pe15, ceo, peo, cex, pex) or min(ce0, pe0, ce15, pe15) <= 1:
                continue
            x = [1.0, (spot / o[0] - 1) * 100, adx[i], atr[i] / spot * 100, (m - 555) / 375, (spot / c[pos[HM[m - 16]]] - 1) * 100,
                 (spot - K) / spot * 100, float(dleft), (ce0 / ce15 - 1) * 100, (pe0 / pe15 - 1) * 100, (ce0 - pe0) / (ce0 + pe0)]
            pnl = {}
            for a, ent, ex in (("ce", ceo, cex), ("pe", peo, pex)):
                b, s = ent + HALF, max(0.05, ex - HALF)
                pnl[f"long_{a}"] = (s - b) * LOT - kite_nfo_charges([(b, LOT, "buy"), (s, LOT, "sell")])["total"]
                s2, b2 = max(0.05, ent - HALF), ex + HALF
                pnl[f"short_{a}"] = (s2 - b2) * LOT - kite_nfo_charges([(s2, LOT, "sell"), (b2, LOT, "buy")])["total"]
            rows.append({"d": d, "m": m, "x": x, "pnl": pnl})
    return rows


def fit(rows):
    n = len(rows[0]["x"])
    mu = [mean(r["x"][j] for r in rows) for j in range(n)]
    sd = [pstdev(r["x"][j] for r in rows) or 1.0 for j in range(n)]
    mu[0], sd[0] = 0.0, 1.0
    Z = [[(r["x"][j] - mu[j]) / sd[j] for j in range(n)] for r in rows]
    models = {}
    for a in ACTIONS:
        y = [max(-CLIP, min(CLIP, r["pnl"][a])) for r in rows]
        A = [[sum(z[i] * z[j] for z in Z) + (LAM if i == j and i else 0) for j in range(n)] for i in range(n)]
        bvec = [sum(z[i] * yy for z, yy in zip(Z, y)) for i in range(n)]
        models[a] = solve(A, bvec)
    return mu, sd, models


def solve(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col and M[col][col]:
                f = M[r][col] / M[col][col]
                M[r] = [a - f * c for a, c in zip(M[r], M[col])]
    return [M[i][n] / M[i][i] if M[i][i] else 0.0 for i in range(n)]


def predict(model, x):
    mu, sd, ws = model
    z = [(x[j] - mu[j]) / sd[j] for j in range(len(x))]
    return {a: sum(w * v for w, v in zip(ws[a], z)) for a in ACTIONS}


def run_policy(rows, model_for):
    trades, busy = [], {}
    for r in rows:
        if r["m"] < busy.get(r["d"], -1):
            continue
        p = predict(model_for(r["d"]), r["x"])
        a = max(p, key=p.get)
        if p[a] >= MIN_NET:
            trades.append((r, a))
            busy[r["d"]] = r["m"] + HOLD
    return trades


def report(name, trades):
    xs = [r["pnl"][a] for r, a in trades]
    buys = [r["pnl"][a] for r, a in trades if a.startswith("long")]
    sells = [r["pnl"][a] for r, a in trades if a.startswith("short")]
    rnd = []
    rng = random.Random(0)
    for _ in range(100):
        rnd.append(mean(r["pnl"][a.split("_")[0] + "_" + rng.choice(("ce", "pe"))] for r, a in trades) if trades else 0)
    ok = xs and mean(xs) > 0 and stats(xs)[1] >= 2 and mean(xs) > mean(rnd)
    print(f"  {'PROMOTE' if ok else 'reject '} {name}: {fmt(stats(xs), len(xs))} | random side ₹{mean(rnd):+,.0f}/trade")
    print(f"           buys {fmt(stats(buys), len(buys))}")
    print(f"           sells {fmt(stats(sells), len(sells))}")


def main():
    days = load()
    rows = build_rows(days)
    print(f"rows {len(rows):,}")
    tr = [r for r in rows if SEARCH[0] <= r["d"] <= SEARCH[1]]
    te = [r for r in rows if TEST[0] <= r["d"] <= TEST[1]]
    m1 = fit(tr)
    print("\n(1) fit on Aug 2023 - Dec 2024, applied to TEST once:")
    report("SEARCH (in-sample)", run_policy(tr, lambda d: m1))
    report("TEST", run_policy(te, lambda d: m1))
    print("\n(2) walk-forward, refit each month on all earlier days:")
    months = sorted({r["d"][:7] for r in te})
    cache = {}
    def model_for(d):
        mo = d[:7]
        if mo not in cache:
            cache[mo] = fit([r for r in rows if r["d"] < f"{mo}-01"])
        return cache[mo]
    report("TEST walk-forward", run_policy(te, model_for))
    p = [predict(m1, r["x"]) for r in te]
    for a in ACTIONS:
        pr = [q[a] for q in p]; ac = [r["pnl"][a] for r in te]
        mp, ma = mean(pr), mean(ac)
        cov = sum((x - mp) * (y - ma) for x, y in zip(pr, ac)); vp = sum((x - mp) ** 2 for x in pr); va = sum((y - ma) ** 2 for y in ac)
        print(f"  {a}: TEST corr(predicted, actual) {cov / math.sqrt(vp * va):+.3f}, mean actual ₹{ma:+.0f}")


if __name__ == "__main__":
    main()
