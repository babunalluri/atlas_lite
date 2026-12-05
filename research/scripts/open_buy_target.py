#!/usr/bin/env python3
"""Operator 3 Dec 2026: 'daily morning 9:15 till closing, options buying, only target'. Real 1-min NIFTY option prices
(HF, Aug 2023 - Jul 2026, every trading day, nearest weekly expiry incl. expiry day). Buy the ATM option (strike nearest
the index at 09:15) at the 09:15 bar's open + 0.5; sell when the option's 1-min high reaches entry x (1 + TARGET) (filled
at the target - 0.5), else at the 15:20 bar's close - 0.5 (or the last trade). No stop. Kite charges, 1 lot (65).
Sides: CE only / PE only / both legs (each with its own target) / gap side (open vs previous close: up -> CE)."""
import math, pickle, sys
from collections import defaultdict
from statistics import mean, pstdev
sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402
days = pickle.load(open("/Users/babunalluri/MyWork/atlas_lite/data/hf_options/_nifty_days_full.pkl", "rb"))
D = sorted(days)
prev_close = {D[i]: days[D[i - 1]]["spot"][max(days[D[i - 1]]["spot"])][2] for i in range(1, len(D))}


def leg_trade(day, typ, target):
    sp = day["spot"]
    if "09:15" not in sp:
        return None
    S = sp["09:15"][2]
    ks = sorted({k for (k, t) in day["opt"]})
    K = min(ks, key=lambda k: abs(k - S))
    leg = day["opt"].get((K, typ))
    if not leg or "09:15" not in leg:
        return None
    buy = leg["09:15"][0] + 0.5
    out = None
    for hm in sorted(leg):
        if hm <= "09:15" or hm > "15:20":
            continue
        if leg[hm][1] >= buy * (1 + target):
            out = buy * (1 + target) - 0.5
            break
    if out is None:
        last = [hm for hm in sorted(leg) if hm <= "15:20"]
        out = max(0.05, leg[last[-1]][3] - 0.5)
    ch = kite_nfo_charges([(buy, 65, "buy"), (out, 65, "sell")])["total"]
    return (out - buy) * 65 - ch, out >= buy * (1 + target) - 0.51


def stats(xs):
    t = mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 1 and pstdev(xs) else 0
    return mean(xs), t


for side in ("CE", "PE", "both", "gap"):
    for tg in (0.1, 0.2, 0.3, 0.5, 1.0):
        per = defaultdict(list); hits = n = 0
        for d in D:
            if side in ("CE", "PE"):
                legs = [side]
            elif side == "both":
                legs = ["CE", "PE"]
            else:
                if d not in prev_close or "09:15" not in days[d]["spot"]:
                    continue
                legs = ["CE" if days[d]["spot"]["09:15"][0] >= prev_close[d] else "PE"]
            tot, ok = 0.0, True
            for typ in legs:
                r = leg_trade(days[d], typ, tg)
                if r is None:
                    ok = False; break
                tot += r[0]; hits += r[1]; n += 1
            if ok:
                per[d[:4]].append(tot)
        allx = [x for v in per.values() for x in v]
        m, t = stats(allx)
        print(f"{side:4} target +{tg:4.0%} | target hit {hits / max(1, n):.0%} | per day ₹{m:+6,.0f} t {t:+5.1f} | won {sum(1 for x in allx if x > 0) / len(allx):.0%} | "
              + " ".join(f"{y} ₹{mean(v):+,.0f}" for y, v in sorted(per.items())) + f" | total ₹{sum(allx):+,.0f}")
