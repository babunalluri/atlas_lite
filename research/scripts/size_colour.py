#!/usr/bin/env python3
"""Size + colour (operator 4 Dec: "size and color"): buy the ATM option in the OI writing-flow direction ONLY when the
size forecast expects a big next hour. Run with ../AI-trader/.venv.

FROZEN before running. Size: ordinary least squares (no extra libraries needed live) of |NIFTY close(T+60) - close(T)|
on the size_vs_implied.py inputs, fitted on 2019-05..2022-12; 'big' = forecast in the top 30% of 2019-22's forecasts.
Colour: S2 writing flow with trailing-20-day 80/20 percentiles (oi_flow_v2.py). Slots every 15 min 10:00..14:30, one
trade at a time is NOT enforced here (each slot scored independently, like the earlier studies).
Only 2023-24 has OI, so this is one period: report it, plus 'colour only' and 'size only' on the same slots.
A book is built either way (operator's call); this sets expectations.
"""
import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/scripts"))
from buy_research_kit import HM, fmt, load, mins, stats, strike_for, trade  # noqa: E402
from oi_flow_v2 import s2  # noqa: E402
from size_vs_implied import features, index_frames  # noqa: E402


def main():
    days, vx = index_frames()
    ds = sorted(days)
    prevc = {b: days[a][-1]["c"] for a, b in zip(ds, ds[1:])}
    X, Y = [], []
    for d in ds:
        if not ("2019-05-01" <= d <= "2022-12-31"):
            continue
        bs = days[d]
        for i in range(30, len(bs) - 61, 5):
            f = features(bs, i, vx, prevc.get(d))
            if f is not None:
                X.append(f); Y.append(abs(bs[i + 60]["c"] - bs[i]["c"]))
    X = np.array(X); A = np.c_[np.ones(len(X)), X]
    coef, *_ = np.linalg.lstsq(A, np.array(Y), rcond=None)
    fc_train = A @ coef
    big_cut = float(np.quantile(fc_train, 0.7))
    corr = np.corrcoef(fc_train, Y)[0, 1]
    print(f"OLS size model: train corr {corr:.3f}, big cut {big_cut:.1f} pts; coef {np.round(coef, 4).tolist()}")
    json.dump({"coef": coef.tolist(), "big_cut": big_cut}, open(ROOT / "research/scripts/size_ols.json", "w"))

    oi = pickle.load(open(ROOT / "data/hf_options/_nifty_oi_15m.pkl", "rb"))
    slots, OI = oi["slots"], oi["days"]
    od = load()
    ods = [d for d in sorted(OI) if d in od and d <= "2024-12-31"]
    by_day = defaultdict(list)
    sc = {}
    for d in ods:
        idx = od[d]["idx"]
        for m in range(mins("10:00"), mins("14:30") + 1, 15):
            T = HM[m]
            prev = HM[m - 1]
            if prev not in idx:
                continue
            si = max(i for i, s in enumerate(slots) if s < m)
            v = s2(OI[d], si, idx[prev][3])
            if v is not None:
                sc[(d, T)] = v; by_day[d].append(v)
    res = {"size+colour": [], "colour only": [], "size only (CE+PE straddle)": [], "colour, small size": []}
    pts = {"size+colour": [], "colour only": [], "colour, small size": []}
    for (d, T), v in sc.items():
        i = ods.index(d)
        if i < 20:
            continue
        past = sorted(x for y in ods[i - 20:i] for x in by_day[y])
        s = 1 if v >= past[int(len(past) * 0.8)] else -1 if v <= past[int(len(past) * 0.2)] else 0
        bs = days.get(d)
        if not bs:
            continue
        hm_i = {b["t"][11:16]: j for j, b in enumerate(bs)}
        prev = HM[mins(T) - 1]
        if prev not in hm_i:
            continue
        f = features(bs, hm_i[prev], vx, prevc.get(d))
        if f is None:
            continue
        fc = float(np.r_[1.0, f] @ coef)
        big = fc >= big_cut
        X60 = HM[mins(T) + 60]
        idx = od[d]["idx"]
        if X60 not in idx or T not in idx:
            continue
        spot = idx[prev][3]
        if big:
            K = round(spot / 50) * 50
            a, b = trade(od[d], "CE", K, T, X60), trade(od[d], "PE", K, T, X60)
            if a is not None and b is not None:
                res["size only (CE+PE straddle)"].append(a + b)
        if not s:
            continue
        side = "CE" if s > 0 else "PE"
        r = trade(od[d], side, strike_for(od[d], spot, side, 0), T, X60)
        mv = (idx[X60][3] - idx[T][0]) * s
        if r is None:
            continue
        res["colour only"].append(r)
        key = "size+colour" if big else "colour, small size"
        res[key].append(r); pts[key].append(mv)
        if key == "size+colour":
            pts["colour only"].append(mv)
    print("\n2023-24 (only period with OI), ATM option 60 min, 1 lot, Kite charges:")
    for k, xs in res.items():
        extra = f" | NIFTY pts in signal direction {mean(pts[k]):+.1f}" if k in pts and pts[k] else ""
        print(f"  {k:28} {fmt(stats(xs), len(xs))}{extra}")


if __name__ == "__main__":
    main()
