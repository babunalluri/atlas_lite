#!/usr/bin/env python3
"""Deep research 2, phase 1 — CALM-FILTERED STRADDLE SELLING to the close (4 Dec 2026, operator: "deep research again
with the models trained now"). Run with ../AI-trader/.venv (sklearn).

FROZEN before running.
Forecaster: HistGradientBoosting of |NIFTY close(15:10) - close(T)| from inputs known at T (size_vs_implied.features +
minutes left to 15:10), trained on 2019-05..2022-12 NIFTY + VIX 1-min (no option data used in training).
Implied move to 15:10: ATM straddle (strike nearest NIFTY at T-1, last 1-min closes) x sqrt(minutes to 15:10 / trading
minutes left to expiry 15:30, 375 a day). R = forecast / implied (low R = the model expects a calmer rest of day than
the option price assumes).
Trade: sell the ATM CE + PE at T (1-min open - 0.5 each), per-leg stop at +S of its sale (checked on 1-min highs, fill
at the level + 5% of the stop distance + 0.5), else buy back at 15:10's close + 0.5. Kite charges, 1 lot.
Grid: T {10:00, 11:00, 12:00, 13:00} x stop S {none, +50%, +100%} x filter {all days, R bottom 50%, R bottom 30%}
(cut-offs from SEARCH days only) x day type {non-expiry, expiry} = 72 cells.
SEARCH Aug 2023 - Dec 2024, TEST Jan 2025 - Jul 2026 (one look).
PASS: SEARCH t >= 2.5 and TEST avg > 0 with t >= 2, AND the filter must beat 'all days' in BOTH periods (else the
filter adds nothing and it is just the unfiltered sell).
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/scripts"))
from buy_research_kit import HM, SEARCH, TEST, fmt, load, mins, stats  # noqa: E402
from oi_flow_v2 import short_leg  # noqa: E402
from size_vs_implied import features, index_frames  # noqa: E402

TS = ("10:00", "11:00", "12:00", "13:00")


def main():
    days, vx = index_frames()
    ds = sorted(days)
    prevc = {b: days[a][-1]["c"] for a, b in zip(ds, ds[1:])}
    X, Y = [], []
    for d in ds:
        if not ("2019-05-01" <= d <= "2022-12-31"):
            continue
        bs = days[d]
        hm_i = {b["t"][11:16]: i for i, b in enumerate(bs)}
        if "15:10" not in hm_i:
            continue
        for T in TS:
            prev = HM[mins(T) - 1]
            if prev not in hm_i:
                continue
            i = hm_i[prev]
            f = features(bs, i, vx, prevc.get(d))
            if f is None:
                continue
            X.append(f + [mins("15:10") - mins(T)]); Y.append(abs(bs[hm_i["15:10"]]["c"] - bs[i]["c"]))
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(np.array(X), np.array(Y))
    print(f"forecaster: {len(Y):,} training rows", flush=True)
    od = load()
    exps = sorted(d for d, v in od.items() if v["expiry_day"])
    rows = []
    for d in sorted(od):
        if d not in days:
            continue
        bs = days[d]
        hm_i = {b["t"][11:16]: i for i, b in enumerate(bs)}
        nxt = next((e for e in exps if e >= d), None)
        if not nxt:
            continue
        n_left = sum(1 for x in od if d < x <= nxt)
        for T in TS:
            prev = HM[mins(T) - 1]
            if prev not in hm_i:
                continue
            f = features(bs, hm_i[prev], vx, prevc.get(d))
            if f is None:
                continue
            fc = float(model.predict(np.array([f + [mins("15:10") - mins(T)]]))[0])
            spot = bs[hm_i[prev]]["c"]
            K = round(spot / 50) * 50
            ce, pe = od[d]["opt"].get((K, "CE")), od[d]["opt"].get((K, "PE"))
            if not ce or not pe or prev not in ce or prev not in pe:
                continue
            straddle = float(ce[prev][3]) + float(pe[prev][3])
            left = (mins("15:30") - mins(T)) + 375 * n_left
            implied = straddle * math.sqrt((mins("15:10") - mins(T)) / left)
            pnl = {}
            for S in (None, 0.5, 1.0):
                a = short_leg(od[d], K, "CE", T, "15:10", S if S else 99.0)
                b = short_leg(od[d], K, "PE", T, "15:10", S if S else 99.0)
                if a is not None and b is not None:
                    pnl[S] = a + b
            if len(pnl) == 3:
                rows.append({"d": d, "T": T, "exp": od[d]["expiry_day"], "R": fc / implied, "pnl": pnl})
    print(f"slots {len(rows):,}", flush=True)
    out = []
    for T, S, filt, exp in itertools.product(TS, (None, 0.5, 1.0), ("all", "R<50%", "R<30%"), (False, True)):
        rs = [r for r in rows if r["T"] == T and r["exp"] == exp]
        srch = sorted(r["R"] for r in rs if SEARCH[0] <= r["d"] <= SEARCH[1])
        if len(srch) < 20:
            continue
        cut = {"all": 1e9, "R<50%": srch[len(srch) // 2], "R<30%": srch[int(len(srch) * 0.3)]}[filt]
        sel = [r for r in rs if r["R"] <= cut]
        s1 = [r["pnl"][S] for r in sel if SEARCH[0] <= r["d"] <= SEARCH[1]]
        s2 = [r["pnl"][S] for r in sel if TEST[0] <= r["d"] <= TEST[1]]
        a1 = [r["pnl"][S] for r in rs if SEARCH[0] <= r["d"] <= SEARCH[1]]
        a2 = [r["pnl"][S] for r in rs if TEST[0] <= r["d"] <= TEST[1]]
        out.append(((T, S, filt, exp), stats(s1), stats(s2), len(s1), len(s2), mean(a1), mean(a2)))
    for exp in (False, True):
        print(f"\n== {'EXPIRY' if exp else 'NON-expiry'} days: sell ATM straddle at T, hold to 15:10 (per trade, 1 lot)")
        for (T, S, filt, e), a, b, n1, n2, m1, m2 in sorted((r for r in out if r[0][3] == exp), key=lambda r: (r[0][0], str(r[0][1]), r[0][2])):
            beats = filt != "all" and a[0] > m1 and b[0] > m2
            ok = a[1] >= 2.5 and b[0] > 0 and b[1] >= 2 and (beats or filt == "all")
            print(f" {'PASS' if ok and filt != 'all' else ('base' if filt == 'all' else '    ')} {T} stop {('+' + format(S, '.0%')) if S else 'none':5} {filt:6} | "
                  f"SEARCH {fmt(a, n1)} | TEST {fmt(b, n2)}{' <- beats all-days in both' if beats else ''}")
    json.dump([{"d": r["d"], "T": r["T"], "exp": r["exp"], "R": r["R"], "pnl": {str(k): v for k, v in r["pnl"].items()}} for r in rows],
              open(ROOT / "research/scripts/deep_sell_calm_rows.json", "w"))


if __name__ == "__main__":
    main()
