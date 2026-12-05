#!/usr/bin/env python3
"""Two ideas from the GitHub repo check (PyPatel/Options-Trading-Strategies-in-Python), 4 Dec 2026.

FROZEN before running.
A. "BUY FEAR" (their VIX_Strategy: buy index futures when VIX >= 22). India VIX daily 2009-2026 (Kite), NIFTY daily.
   Signal at a day's close: S1 VIX close >= the 90th percentile of its previous 252 days; S2 VIX 5-day change >= the
   90th percentile of its previous 252 days' 5-day changes; S3 VIX >= 22 (their fixed level).
   Long NIFTY from that close to the close h = 5 / 10 / 20 trading days later; one position at a time (no new signal
   until the exit). Compared with the average h-day return of all days (the normal drift).
   Cost of a futures round trip ~0.06% + carry ~0.0175% a day (6.5% a year) -> net.
   SEARCH 2009-2016, TEST 2017-2026. PASS: excess-over-normal t >= 2 in BOTH periods and TEST net > 0.
B. TRIN (Arms index; their TRIN_strategy, Bollinger on log TRIN). NSE cash bhavcopy EQ series 2015-2026: advancers /
   decliners (close vs adjusted previous close) and their traded VALUE (volume stand-in). TRIN = (adv/dec) /
   (adv value/dec value); z = (log TRIN - 20-day mean) / 20-day sd of the previous 20 days.
   z >= +1.5 (heavy selling into decliners) -> long next day; z <= -1.5 -> short next day (their k = 1.5).
   Outcomes: NIFTY next-day open -> close and close -> close in the signal's direction (points at the day's level ->
   % ), and for Aug 2023 - Jul 2026 a real ATM option bought 09:16 -> 15:10 in that direction.
   SEARCH 2015-2020, TEST 2021-2026 (index); options as the kit. PASS: TEST t >= 2 and SEARCH t >= 2 (index), and the
   option trade TEST avg > 0.
"""
import glob
import json
import math
import os
import pickle
import sys
from statistics import mean, pstdev

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import fmt, load, stats, strike_for, trade  # noqa: E402

ROOT = "/Users/babunalluri/MyWork/atlas_lite"


def t(xs):
    return mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 2 and pstdev(xs) else 0.0


def study_a():
    nifty = json.load(open(f"{ROOT}/data/kite_history/nifty_daily_1995.json"))
    vix = json.load(open(f"{ROOT}/data/kite_history/vix_daily_long.json"))
    ds = sorted(d for d in vix if d in nifty)
    c = [nifty[d] for d in ds]; v = [vix[d] for d in ds]
    print(f"A. BUY FEAR — {len(ds)} days {ds[0]} .. {ds[-1]}")
    for h in (5, 10, 20):
        normal = {d: (c[i + h] / c[i] - 1) * 100 for i, d in enumerate(ds[:-h])}
        cost = 0.06 + 0.0175 * h
        for name in ("S1 VIX top 10% (1y)", "S2 VIX 5-day jump top 10%", "S3 VIX >= 22"):
            ev = {}
            busy = -1
            for i in range(252, len(ds) - h):
                if i < busy:
                    continue
                if name.startswith("S1"):
                    past = sorted(v[i - 252:i]); hit = v[i] >= past[int(252 * 0.9)]
                elif name.startswith("S2"):
                    ch = [v[j] - v[j - 5] for j in range(i - 252, i)]; past = sorted(ch)
                    hit = v[i] - v[i - 5] >= past[int(len(past) * 0.9)]
                else:
                    hit = v[i] >= 22
                if hit:
                    ev[ds[i]] = (c[i + h] / c[i] - 1) * 100
                    busy = i + h
            line = f"  h {h:2d}d {name:26}"
            ok = True
            for lab, lo, hi in (("SEARCH 09-16", "2009", "2016-12-31"), ("TEST 17-26", "2017", "2026-12-31")):
                xs = [x for d, x in ev.items() if lo <= d <= hi]
                nm = mean(x for d, x in normal.items() if lo <= d <= hi)
                ex = [x - nm for x in xs]
                tt = t(ex)
                ok = ok and tt >= 2
                net = mean(xs) - cost if xs else 0
                line += f" | {lab}: n {len(xs):3d} avg {mean(xs) if xs else 0:+.2f}% vs normal {nm:+.2f}% excess t {tt:+.1f} net {net:+.2f}% worst {min(xs) if xs else 0:+.1f}%"
            ok = ok and net > 0
            print(("PASS" if ok else "    ") + line)


def study_b():
    files = sorted(glob.glob(f"{ROOT}/data/nse_cm_bhav/2*.pkl"))
    trin = {}
    for f in files:
        d = os.path.basename(f)[:8]
        d = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
        rows = [r for r in pickle.load(open(f, "rb")) if r[2] == "EQ" and r[4] and r[5]]
        adv = [r for r in rows if r[3] > r[4]]; dec = [r for r in rows if r[3] < r[4]]
        av, dv = sum(r[5] for r in adv), sum(r[5] for r in dec)
        if adv and dec and av > 0 and dv > 0:
            trin[d] = math.log((len(adv) / len(dec)) / (av / dv))
    nifty = json.load(open(f"{ROOT}/data/kite_history/nifty_daily_1995.json"))
    m1 = json.load(open(f"{ROOT}/data/kite_history/nifty_1m_long.json"))["bars"]
    oc = {}
    for b in m1:
        d, hm = b["t"][:10], b["t"][11:16]
        if hm == "09:15":
            oc.setdefault(d, {})["o"] = b["o"]
        if hm == "15:10":
            oc.setdefault(d, {})["c"] = b["c"]
    ds = sorted(d for d in trin if d in nifty)
    print(f"\nB. TRIN — {len(ds)} days {ds[0]} .. {ds[-1]}")
    sig = {}
    for i in range(20, len(ds) - 1):
        past = [trin[x] for x in ds[i - 20:i]]
        sd = pstdev(past)
        if sd == 0:
            continue
        z = (trin[ds[i]] - mean(past)) / sd
        if abs(z) >= 1.5:
            sig[ds[i + 1]] = (1 if z > 0 else -1, ds[i])
    od = load()
    for flip, lab in ((1, "as theirs (high TRIN -> long)"), (-1, "reversed")):
        print(f"  {lab}:")
        for per, lo, hi in (("SEARCH 15-20", "2015", "2020-12-31"), ("TEST 21-26", "2021", "2026-12-31")):
            cc = [(nifty[d] / nifty[p] - 1) * 100 * s * flip for d, (s, p) in sig.items() if lo <= d <= hi and d in nifty]
            io = [(oc[d]["c"] / oc[d]["o"] - 1) * 100 * s * flip for d, (s, p) in sig.items()
                  if lo <= d <= hi and d in oc and "o" in oc[d] and "c" in oc[d]]
            print(f"    {per}: close->close n {len(cc)} avg {mean(cc):+.3f}% t {t(cc):+.1f} hit {sum(x > 0 for x in cc) / len(cc):.0%} | "
                  f"09:15->15:10 n {len(io)} avg {mean(io):+.3f}% t {t(io):+.1f}")
        opt = {}
        for d, (s, p) in sig.items():
            if d in od:
                day = od[d]
                side = "CE" if s * flip > 0 else "PE"
                spot = day["idx"].get("09:15", (None, None, None, None))[3]
                if spot:
                    r = trade(day, side, strike_for(day, spot, side, 0), "09:16", "15:10")
                    if r is not None:
                        opt[d] = r
        o1 = [x for d, x in opt.items() if d <= "2024-12-31"]; o2 = [x for d, x in opt.items() if d >= "2025"]
        print(f"    ATM option 09:16->15:10: 2023-24 {fmt(stats(o1), len(o1))} | 2025-26 {fmt(stats(o2), len(o2))}")


if __name__ == "__main__":
    study_a()
    study_b()
