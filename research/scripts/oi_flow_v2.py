#!/usr/bin/env python3
"""Study 12b / 12c — the OI writing-flow signal (S2), re-scaled, then used by a SELLING book (operator 4 Dec: "run 1
then 2"). Real HF minute OI and option prices, Aug 2023 - Jul 2026.

FROZEN before running.
S2 score at T: within +-200 pts of NIFTY, (PE OI change since 09:20) - (CE OI change since 09:20), / total OI there at
09:20. NEW SCALING (12b): compare the score with the scores of the PREVIOUS 20 trading days at all slots (no look-ahead);
>= their 80th percentile -> UP, <= their 20th -> DOWN. (Caveat: S2 was picked after study 12 had seen both periods.)
12b: follow only, every 15 min 10:00 .. 14:30; NIFTY points over 30 / 60 min; ATM option buy (for reference).
     PASS (colour): TEST NIFTY 60-min pts > 0 with t >= 2 and SEARCH t >= 2.
12c: expiry-afternoon straddle (the paper book: expiry days, sell the ATM CE + PE at 13:00 at the bids, per-leg stop at
     +100% of the sale, else bought back at 15:10) vs the same book choosing its side with S2 at 13:00:
       V1 shift: UP -> sell the straddle 50 pts ABOVE ATM (bullish tilt), DOWN -> 50 BELOW, none -> ATM.
       V2 one side: UP -> sell only the ATM PE, DOWN -> only the ATM CE (1 lot), none -> the straddle.
     Also the same three on NON-expiry days 13:00 -> 15:10 (more samples; not a live book).
     PASS: better than the base in BOTH SEARCH and TEST, with the per-day difference t >= 2 over all days.
Fills: sell at the 1-min open - 0.5, buy back at close + 0.5 (stop: level + 5% of the stop distance + 0.5). Kite charges.
"""
import math
import pickle
import sys
from statistics import mean, pstdev

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HALF, HM, LOT, SEARCH, TEST, fmt, load, mins, stats, strike_for, trade  # noqa: E402

from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

H = "/Users/babunalluri/MyWork/atlas_lite/data/hf_options/"


def s2(rec, si, spot):
    near = [(k, t) for (k, t) in rec if abs(k - spot) <= 200]
    base = sum(rec[x][0] or 0 for x in near)
    if base <= 0:
        return None
    dpe = sum((rec[x][si] or 0) - (rec[x][0] or 0) for x in near if x[1] == "PE")
    dce = sum((rec[x][si] or 0) - (rec[x][0] or 0) for x in near if x[1] == "CE")
    return (dpe - dce) / base


def short_leg(day, K, typ, T, X, stop):
    leg = day["opt"].get((K, typ))
    if not leg:
        return None
    x0 = leg.get(T)
    if not x0:
        for b in range(1, 3):
            x0 = leg.get(HM[mins(T) - b])
            if x0:
                break
    if not x0:
        return None
    sale = max(0.05, float(x0[0]) - HALF)
    lvl = sale * (1 + stop)
    out = None
    for m in range(mins(T) + 1, mins(X) + 1):
        x = leg.get(HM[m])
        if x and float(x[1]) >= lvl:
            out = lvl + 0.05 * (lvl - sale) + HALF
            break
    if out is None:
        for b in range(0, 11):
            x = leg.get(HM[mins(X) - b])
            if x:
                out = float(x[3]) + HALF
                break
    if out is None:
        return None
    return (sale - out) * LOT - kite_nfo_charges([(sale, LOT, "sell"), (out, LOT, "buy")])["total"]


def tstat(xs):
    return mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 2 and pstdev(xs) else 0.0


def main():
    oi = pickle.load(open(H + "_nifty_oi_15m.pkl", "rb"))
    slots, OI = oi["slots"], oi["days"]
    days = load()
    ds = [d for d in sorted(OI) if d in days]
    Ts = [HM[m] for m in range(mins("10:00"), mins("14:30") + 1, 15)]
    score = {}
    for d in ds:
        idx = days[d]["idx"]
        for T in Ts:
            prev = HM[mins(T) - 1]
            if prev not in idx:
                continue
            si = max(i for i, s in enumerate(slots) if s < mins(T))
            v = s2(OI[d], si, idx[prev][3])
            if v is not None:
                score[(d, T)] = (v, idx[prev][3])
    by_day = {}
    for (d, T), (v, _) in score.items():
        by_day.setdefault(d, []).append(v)

    def signal(d, T):
        i = ds.index(d)
        if i < 20 or (d, T) not in score:
            return 0
        past = sorted(v for x in ds[i - 20:i] for v in by_day.get(x, []))
        if len(past) < 100:
            return 0
        v = score[(d, T)][0]
        return 1 if v >= past[int(len(past) * 0.8)] else -1 if v <= past[int(len(past) * 0.2)] else 0

    # 12b
    print("== 12b S2 re-scaled (trailing 20-day percentiles), follow")
    for h in (30, 60):
        pts, opt = {}, {}
        for (d, T), (v, sp) in score.items():
            s = signal(d, T)
            if not s:
                continue
            idx, X = days[d]["idx"], HM[mins(T) + h]
            if X not in idx or T not in idx:
                continue
            pts[(d, T)] = (idx[X][3] - idx[T][0]) * s
            side = "CE" if s > 0 else "PE"
            r = trade(days[d], side, strike_for(days[d], sp, side, 0), T, X)
            if r is not None:
                opt[(d, T)] = r
        for per, (a, b) in (("SEARCH", SEARCH), ("TEST", TEST)):
            p = [x for (d, _), x in pts.items() if a <= d <= b]
            o = [x for (d, _), x in opt.items() if a <= d <= b]
            ps = stats(p)
            print(f"  {h}m {per:6} NIFTY n {len(p):4d} avg {ps[0]:+5.1f} pts t {ps[1]:+4.1f} hit {ps[2]:.0%} | ATM option {fmt(stats(o), len(o))}")

    # 12c
    print("\n== 12c afternoon straddle 13:00 -> 15:10, per-leg stop +100%: base vs S2 side choice")
    for label, sel in (("EXPIRY days (the paper book)", True), ("NON-expiry days", False)):
        res = {"base": {}, "V1 shift": {}, "V2 one side": {}}
        for d in ds:
            day = days[d]
            if day["expiry_day"] != sel:
                continue
            idx = day["idx"]
            if "12:59" not in idx:
                continue
            spot = idx["12:59"][3]
            K = round(spot / 50) * 50
            # signal at 13:00 (slot before 13:00 = 12:45)
            si = max(i for i, s in enumerate(slots) if s < mins("13:00"))
            v = s2(OI[d], si, spot)
            s = 0
            i = ds.index(d)
            if v is not None and i >= 20:
                past = sorted(x for y in ds[i - 20:i] for x in by_day.get(y, []))
                if len(past) >= 100:
                    s = 1 if v >= past[int(len(past) * 0.8)] else -1 if v <= past[int(len(past) * 0.2)] else 0
            legs = lambda k: (short_leg(day, k, "CE", "13:00", "15:10", 1.0), short_leg(day, k, "PE", "13:00", "15:10", 1.0))  # noqa: E731
            a, b = legs(K)
            if a is None or b is None:
                continue
            res["base"][d] = a + b
            k1 = K + 50 * s
            c1, p1 = legs(k1)
            res["V1 shift"][d] = (c1 + p1) if c1 is not None and p1 is not None else a + b
            res["V2 one side"][d] = (b if s > 0 else a if s < 0 else a + b)
        print(f"  {label}: signal days UP/DOWN/none shown by V2 differing from base")
        for name, r in res.items():
            for per, (lo, hi) in (("SEARCH", SEARCH), ("TEST", TEST)):
                xs = [x for d, x in r.items() if lo <= d <= hi]
                print(f"    {name:12} {per:6} {fmt(stats(xs), len(xs))}")
            if name != "base":
                diff = [r[d] - res["base"][d] for d in r]
                d1 = sum(r[d] - res["base"][d] for d in r if d <= SEARCH[1])
                d2 = sum(r[d] - res["base"][d] for d in r if d >= TEST[0])
                ok = d1 > 0 and d2 > 0 and tstat(diff) >= 2
                print(f"    {'PASS' if ok else '    '} {name} vs base: SEARCH ₹{d1:+,.0f}, TEST ₹{d2:+,.0f}, per-day diff t {tstat(diff):+.2f}")


if __name__ == "__main__":
    main()
