#!/usr/bin/env python3
"""Size forecast vs the option price (operator 4 Dec 2026: "when you know the size of the candle there are strategies").
Run with ../AI-trader/.venv (sklearn).

FROZEN before running.
1. Forecaster (NIFTY + VIX 1-min, trained on 2019-05 .. 2022-12 only): HistGradientBoosting regression of the absolute
   NIFTY move |close(T+h) - close(T)| for h = 30 and 60 min (same day). Inputs known at T: mean 1-min range over the
   last 5 / 15 / 30 / 60 min, today's range so far, |move from open|, gap at the open, VIX level, VIX change today and
   over 15 min, minute of day, weekday.
2. Implied move over h: ATM straddle (strike nearest NIFTY at T-1, last 1-min closes) x sqrt(h / trading minutes left
   to expiry 15:30, counting 375 a day). Gap ratio R = forecast / implied.
3. Slots every 15 min 09:30 .. 14:15 on HF option days (Aug 2023 - Jul 2026). Cut-offs for R's top / bottom 10% from
   SEARCH (Aug 2023 - Dec 2024) only.
   BUY the ATM straddle when R >= top cut (buy at T's open + 0.5 a leg, sell at T+h's close - 0.5);
   SELL the ATM straddle when R <= bottom cut (sell at open - 0.5, buy back at close + 0.5). Kite charges, 1 lot.
   Benchmarks: the same trade in every slot.
PASS (TEST Jan 2025 - Jul 2026, one look): the signal trade avg > 0 with t >= 2 AND better than its every-slot benchmark
with the difference t >= 2. Expiry days reported separately too.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/scripts"))
from buy_research_kit import HALF, LOT, SEARCH, TEST, load, mins  # noqa: E402

from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

HS = (30, 60)


def index_frames():
    nb = [b for b in json.load(open(ROOT / "data/kite_history/nifty_1m_long.json"))["bars"] if "09:15" <= b["t"][11:16] <= "15:29"]
    vx = {b["t"]: b["c"] for b in json.load(open(ROOT / "data/kite_history/vix_1m_long.json"))["bars"]}
    days = defaultdict(list)
    for b in nb:
        days[b["t"][:10]].append(b)
    return days, vx


def features(bs, i, vx, prev_close):
    """Inputs at the close of candle i (T = minute after it)."""
    rngs = [b["h"] - b["l"] for b in bs[: i + 1]]
    f = [mean(rngs[-k:]) for k in (5, 15, 30, 60)]
    hi, lo = max(b["h"] for b in bs[: i + 1]), min(b["l"] for b in bs[: i + 1])
    o, c = bs[0]["o"], bs[i]["c"]
    v_now = vx.get(bs[i]["t"]); v_open = vx.get(bs[0]["t"]); v_15 = vx.get(bs[max(0, i - 15)]["t"])
    if v_now is None or v_open is None or v_15 is None:
        return None
    hm = bs[i]["t"][11:16]
    return f + [hi - lo, abs(c - o), abs(o - prev_close) if prev_close else 0.0, v_now, v_now - v_open, v_now - v_15,
                int(hm[:2]) * 60 + int(hm[3:]), date.fromisoformat(bs[i]["t"][:10]).weekday()]


def straddle_trade(day, K, T, X, short):
    ce, pe = day["opt"].get((K, "CE")), day["opt"].get((K, "PE"))
    if not ce or not pe:
        return None
    def px(leg, hm, f, back=3):
        m = mins(hm)
        for k in range(back + 1):
            x = leg.get(f"{(m - k) // 60:02d}:{(m - k) % 60:02d}")
            if x:
                return float(x[f])
        return None
    oc, op, cc, cp = px(ce, T, 0), px(pe, T, 0), px(ce, X, 3, 10), px(pe, X, 3, 10)
    if None in (oc, op, cc, cp) or min(oc, op) <= 1:
        return None
    if short:
        fills = [(oc - HALF, "sell"), (op - HALF, "sell"), (cc + HALF, "buy"), (cp + HALF, "buy")]
        gross = (oc - cc + op - cp - 4 * HALF) * LOT
    else:
        fills = [(oc + HALF, "buy"), (op + HALF, "buy"), (max(0.05, cc - HALF), "sell"), (max(0.05, cp - HALF), "sell")]
        gross = (cc - oc + cp - op - 4 * HALF) * LOT
    return gross - kite_nfo_charges([(p, LOT, s) for p, s in fills])["total"]


def tstat(xs):
    return mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 2 and pstdev(xs) else 0.0


def main():
    days, vx = index_frames()
    ds = sorted(days)
    prevc = {b: days[a][-1]["c"] for a, b in zip(ds, ds[1:])}
    # 1. train the forecaster
    X = {h: [] for h in HS}; Y = {h: [] for h in HS}
    for d in ds:
        if not ("2019-05-01" <= d <= "2022-12-31"):
            continue
        bs = days[d]
        for i in range(30, len(bs) - 61, 5):
            f = features(bs, i, vx, prevc.get(d))
            if f is None:
                continue
            for h in HS:
                X[h].append(f); Y[h].append(abs(bs[i + h]["c"] - bs[i]["c"]))
    models = {h: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0)
              .fit(np.array(X[h]), np.array(Y[h])) for h in HS}
    print(f"forecaster trained on {len(Y[30]):,} samples", flush=True)
    # 2-3. option days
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
        n_days_left = sum(1 for x in od if d < x <= nxt)
        for m in range(mins("09:30"), mins("14:15") + 1, 15):
            T = f"{m // 60:02d}:{m % 60:02d}"
            prev = f"{(m - 1) // 60:02d}:{(m - 1) % 60:02d}"
            if prev not in hm_i:
                continue
            i = hm_i[prev]
            f = features(bs, i, vx, prevc.get(d))
            if f is None:
                continue
            S = bs[i]["c"]
            K = round(S / 50) * 50
            ce, pe = od[d]["opt"].get((K, "CE")), od[d]["opt"].get((K, "PE"))
            if not ce or not pe or prev not in ce or prev not in pe:
                continue
            straddle = float(ce[prev][3]) + float(pe[prev][3])
            left = (mins("15:30") - m) + 375 * n_days_left
            for h in HS:
                Xh = f"{(m + h) // 60:02d}:{(m + h) % 60:02d}"
                fc = float(models[h].predict(np.array([f]))[0])
                implied = straddle * math.sqrt(h / left)
                lg = straddle_trade(od[d], K, T, Xh, short=False)
                sh = straddle_trade(od[d], K, T, Xh, short=True)
                if lg is None or sh is None:
                    continue
                rows.append({"d": d, "h": h, "R": fc / implied, "long": lg, "short": sh, "exp": od[d]["expiry_day"]})
    print(f"slots {len(rows):,}", flush=True)
    for h in HS:
        rs = [r for r in rows if r["h"] == h]
        srch = sorted(r["R"] for r in rs if SEARCH[0] <= r["d"] <= SEARCH[1])
        top, bot = srch[int(len(srch) * 0.9)], srch[int(len(srch) * 0.1)]
        print(f"\n== hold {h} min: R cut-offs top10% {top:.2f}, bottom10% {bot:.2f} (R = forecast / implied move)")
        for per, (a, b) in (("SEARCH", SEARCH), ("TEST", TEST)):
            p = [r for r in rs if a <= r["d"] <= b]
            for lab, sel, key in (("BUY straddle, R top 10%", lambda r: r["R"] >= top, "long"),
                                  ("SELL straddle, R bottom 10%", lambda r: r["R"] <= bot, "short")):
                xs = [r[key] for r in p if sel(r)]
                allx = [r[key] for r in p]
                diff_t = (mean(xs) - mean(allx)) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 2 else 0
                ok = per == "TEST" and mean(xs) > 0 and tstat(xs) >= 2 and diff_t >= 2
                print(f"  {'PASS' if ok else '    '} {per:6} {lab:28} n {len(xs):4d} avg ₹{mean(xs):+6,.0f} t {tstat(xs):+4.1f} "
                      f"won {sum(1 for x in xs if x > 0) / len(xs):.0%} | every slot ₹{mean(allx):+6,.0f} | edge vs every slot t {diff_t:+.1f}")
                for e in (True, False):
                    ys = [r[key] for r in p if sel(r) and r["exp"] == e]
                    if len(ys) > 5:
                        print(f"         {'expiry' if e else 'non-expiry':10} n {len(ys):4d} avg ₹{mean(ys):+6,.0f} t {tstat(ys):+4.1f}")
        # decile table on TEST
        p = sorted((r for r in rs if TEST[0] <= r["d"] <= TEST[1]), key=lambda r: r["R"])
        n = len(p)
        print("  TEST by R decile (low -> high): long straddle avg ₹ / short straddle avg ₹")
        print("   " + " | ".join(f"{mean(r['long'] for r in p[k * n // 10:(k + 1) * n // 10]):+5,.0f}/{mean(r['short'] for r in p[k * n // 10:(k + 1) * n // 10]):+5,.0f}" for k in range(10)))


if __name__ == "__main__":
    main()
