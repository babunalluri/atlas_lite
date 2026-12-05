#!/usr/bin/env python3
"""Deep research 2 (BUYING only), phase 1 — buy volatility when the size model expects much more movement to the
close than the option price implies. Run with ../AI-trader/.venv (sklearn). 4 Dec 2026, operator: "I am asking for
buying ... deep research with the models trained now".

FROZEN before running.
Forecaster: HistGradientBoosting of |NIFTY close(15:10) - close(T)| from size_vs_implied.features + minutes to 15:10,
trained on 2019-05..2022-12 NIFTY + VIX 1-min only.
Implied move to 15:10 = ATM straddle (strike nearest NIFTY at T-1) x sqrt(minutes to 15:10 / trading minutes to expiry).
R = forecast / implied. High R = the model expects a bigger rest of day than the option price.
Trades (all BUYS, 1 lot each leg, buy at T's open + 0.5, sell at the exit's close - 0.5, Kite charges):
  STRADDLE  ATM CE + PE, T -> 15:10
  STRANGLE  CE 200 pts above + PE 200 below the spot, T -> 15:10
Grid: T {09:30, 10:00, 11:00, 12:00, 13:00, 14:00} x trade {STRADDLE, STRANGLE} x filter {all, R top 20%, R top 10%}
(cut-offs from SEARCH) x day {non-expiry, expiry}.
PASS: SEARCH t >= 2.5, TEST avg > 0 with t >= 2, and the filter beats 'all' in both periods.
Also: the R-decile table on TEST (does a higher R mean a better buy at all?).
"""
from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/scripts"))
from buy_research_kit import HM, SEARCH, TEST, fmt, load, mins, stats, trade  # noqa: E402
from size_vs_implied import features, index_frames  # noqa: E402

TS = ("09:30", "10:00", "11:00", "12:00", "13:00", "14:00")
import os  # noqa: E402
RICH = os.environ.get("RICH") == "1"  # phase 2: richer forecaster inputs (frozen list below)


def day_stats(days):
    """Per day: range %, |open->close| %, close; used for previous-day inputs."""
    out = {}
    for d, bs in days.items():
        hi, lo = max(b["h"] for b in bs), min(b["l"] for b in bs)
        out[d] = ((hi - lo) / bs[0]["o"] * 100, abs(bs[-1]["c"] - bs[0]["o"]) / bs[0]["o"] * 100, bs[-1]["c"])
    return out


def rich(d, ds_pos, ds, dstat, vx, bs, i, T):
    """Extra inputs known at T: previous 1 / 5-day range %, previous |open-close| %, |close-to-close| yesterday %,
    overnight VIX change, weekday-of-expiry distance proxy, today's range so far vs the 20-day average range so far."""
    k = ds_pos[d]
    if k < 21:
        return None
    prev = ds[k - 1]
    r1 = dstat[prev][0]; r5 = sum(dstat[x][0] for x in ds[k - 5:k]) / 5; oc1 = dstat[prev][1]
    cc1 = abs(dstat[prev][2] / dstat[ds[k - 2]][2] - 1) * 100
    v_open = vx.get(bs[0]["t"]); v_prev = vx.get(f"{prev} 15:29")
    vgap = (v_open - v_prev) if v_open is not None and v_prev is not None else 0.0
    sofar = (max(b["h"] for b in bs[: i + 1]) - min(b["l"] for b in bs[: i + 1])) / bs[0]["o"] * 100
    return [r1, r5, oc1, cc1, vgap, sofar / max(r5, 1e-6)]


def main():
    days, vx = index_frames()
    ds = sorted(days)
    prevc = {b: days[a][-1]["c"] for a, b in zip(ds, ds[1:])}
    dstat = day_stats(days)
    ds_pos = {d: k for k, d in enumerate(ds)}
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
            if f is not None and RICH:
                rr = rich(d, ds_pos, ds, dstat, vx, bs, i, T)
                f = None if rr is None else f + rr
            if f is not None:
                X.append(f + [mins("15:10") - mins(T)]); Y.append(abs(bs[hm_i["15:10"]]["c"] - bs[i]["c"]))
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(np.array(X), np.array(Y))
    print(f"forecaster: {len(Y):,} rows (2019-22)", flush=True)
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
            if f is not None and RICH:
                rr = rich(d, ds_pos, ds, dstat, vx, bs, hm_i[prev], T)
                f = None if rr is None else f + rr
            if f is None:
                continue
            fc = float(model.predict(np.array([f + [mins("15:10") - mins(T)]]))[0])
            spot = bs[hm_i[prev]]["c"]
            K = round(spot / 50) * 50
            ce, pe = od[d]["opt"].get((K, "CE")), od[d]["opt"].get((K, "PE"))
            if not ce or not pe or prev not in ce or prev not in pe:
                continue
            implied = (float(ce[prev][3]) + float(pe[prev][3])) * math.sqrt(
                (mins("15:10") - mins(T)) / ((mins("15:30") - mins(T)) + 375 * n_left))
            a, b = trade(od[d], "CE", K, T, "15:10"), trade(od[d], "PE", K, T, "15:10")
            c, e = trade(od[d], "CE", K + 200, T, "15:10"), trade(od[d], "PE", K - 200, T, "15:10")
            if None in (a, b, c, e):
                continue
            rows.append({"d": d, "T": T, "exp": od[d]["expiry_day"], "R": fc / implied, "STRADDLE": a + b, "STRANGLE": c + e,
                         "fc": fc, "implied": implied})
    print(f"slots {len(rows):,}", flush=True)
    import json
    json.dump(rows, open(ROOT / f"research/scripts/deep_buy_size_rows{'_rich' if RICH else ''}.json", "w"))
    yt = [abs(0) for _ in ()]
    n_pass = 0
    for exp in (False, True):
        print(f"\n== {'EXPIRY' if exp else 'NON-expiry'} days: BUY at T, hold to 15:10 (per trade)")
        for T, kind in itertools.product(TS, ("STRADDLE", "STRANGLE")):
            rs = [r for r in rows if r["T"] == T and r["exp"] == exp]
            srch = sorted(r["R"] for r in rs if SEARCH[0] <= r["d"] <= SEARCH[1])
            if len(srch) < 30:
                continue
            base1 = mean(r[kind] for r in rs if SEARCH[0] <= r["d"] <= SEARCH[1])
            base2 = mean(r[kind] for r in rs if TEST[0] <= r["d"] <= TEST[1])
            line = f"  {T} {kind:8} all: SEARCH ₹{base1:+6,.0f} TEST ₹{base2:+6,.0f}"
            for lab, q in (("top20", 0.8), ("top10", 0.9)):
                cut = srch[int(len(srch) * q)]
                s1 = [r[kind] for r in rs if r["R"] >= cut and SEARCH[0] <= r["d"] <= SEARCH[1]]
                s2 = [r[kind] for r in rs if r["R"] >= cut and TEST[0] <= r["d"] <= TEST[1]]
                a, b = stats(s1), stats(s2)
                ok = a[1] >= 2.5 and b[0] > 0 and b[1] >= 2 and a[0] > base1 and b[0] > base2
                n_pass += ok
                line += f" | {lab}: S ₹{a[0]:+6,.0f} (t {a[1]:+.1f}, n {len(s1)}) T ₹{b[0]:+6,.0f} (t {b[1]:+.1f}, n {len(s2)}){' PASS' if ok else ''}"
            print(line)
    print(f"\ncells passing: {n_pass}")
    print("\nTEST R deciles (low -> high), all T, average ₹ per trade:")
    for exp in (False, True):
        for kind in ("STRADDLE", "STRANGLE"):
            p = sorted((r for r in rows if TEST[0] <= r["d"] <= TEST[1] and r["exp"] == exp), key=lambda r: r["R"])
            n = len(p)
            print(f"  {'expiry' if exp else 'non-exp':7} {kind:8} " + " | ".join(
                f"{mean(r[kind] for r in p[k * n // 10:(k + 1) * n // 10]):+5,.0f}" for k in range(10)))
    fc = np.array([r["fc"] for r in rows if TEST[0] <= r["d"]]); im = np.array([r["implied"] for r in rows if TEST[0] <= r["d"]])
    print(f"\nforecast vs implied (TEST): mean forecast {fc.mean():.1f} pts, mean implied {im.mean():.1f} pts")


if __name__ == "__main__":
    main()
