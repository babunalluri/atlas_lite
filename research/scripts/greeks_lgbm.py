#!/usr/bin/env python3
"""LightGBM + market regime + Greeks-aware option-buy profitability (operator 4 Dec 2026). Run with ../AI-trader/.venv.

FROZEN before running (see the chat for the plain-language version).
Rows every 5 min 09:30-14:30, ATM strike (nearest NIFTY at T-1), real HF 1-min option prices Aug 2023 - Jul 2026.
Features at T: Greeks of the ATM CE and PE from their last 1-min closes (Black-Scholes, r 6.5%, time = trading minutes to
the 15:30 expiry / (375 x 252)): IV each, IV skew (PE - CE), deltas, gamma, vega, theta per hour as % of premium,
gamma-theta breakeven NIFTY move per hour sqrt(2|theta_h| / gamma); realised volatility of the last 15 / 30 / 60 one-minute
returns (annualised) and its ratio to IV; regime: ADX(14), 60-min efficiency ratio, move from open %, range so far %,
gap %, previous-day and 5-day average range %, VIX level and change today, a 4-cluster daily regime (k-means on previous
-day range, 5-day range, VIX, gap; fitted on training days); minute of day, trading days to expiry, expiry-day flag.
Targets (net Rs, buy at T's open + 0.5, sell at the exit's close - 0.5, Kite charges, 1 lot): CE held 60 min, PE held
60 min, ATM straddle held to 15:10.
Train Aug 2023 - Aug 2024; VALIDATION Sep - Dec 2024 picks the cut (top 5% or 10% of predictions, whichever is better on
validation, must be > 0 there); TEST Jan 2025 - Jul 2026 once. One trade at a time per target. Baseline: the same number
of random slots (200 draws). Also walk-forward: refit monthly on all earlier days, same cut quantile.
PASS: TEST avg > 0 with t >= 2 and above the random baseline.
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

import lightgbm as lgb
import numpy as np
from scipy.stats import norm
from sklearn.cluster import KMeans

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research/scripts"))
from ai_agent_retrain import adx_atr  # noqa: E402
from buy_research_kit import HALF, HM, LOT, fmt, load, mins, stats  # noqa: E402

from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

R_RATE = 0.065
TRAIN, VAL, TEST = ("2023-08-01", "2024-08-31"), ("2024-09-01", "2024-12-31"), ("2025-01-01", "2026-07-31")
TARGETS = ("ce60", "pe60", "straddle_close")


def bs(S, K, T, sig, cp):
    if T <= 0 or sig <= 0:
        return None
    d1 = (math.log(S / K) + (R_RATE + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    if cp == "CE":
        price = S * norm.cdf(d1) - K * math.exp(-R_RATE * T) * norm.cdf(d2); delta = norm.cdf(d1)
        theta = -S * norm.pdf(d1) * sig / (2 * math.sqrt(T)) - R_RATE * K * math.exp(-R_RATE * T) * norm.cdf(d2)
    else:
        price = K * math.exp(-R_RATE * T) * norm.cdf(-d2) - S * norm.cdf(-d1); delta = norm.cdf(d1) - 1
        theta = -S * norm.pdf(d1) * sig / (2 * math.sqrt(T)) + R_RATE * K * math.exp(-R_RATE * T) * norm.cdf(-d2)
    gamma = norm.pdf(d1) / (S * sig * math.sqrt(T)); vega = S * norm.pdf(d1) * math.sqrt(T) / 100
    return price, delta, gamma, theta, vega


def implied_vol(px, S, K, T, cp):
    lo, hi = 0.01, 3.0
    for _ in range(60):
        mid = (lo + hi) / 2
        v = bs(S, K, T, mid, cp)
        if v is None:
            return None
        if v[0] > px:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def leg_px(leg, m, f, back=3):
    for k in range(back + 1):
        x = leg.get(HM[m - k])
        if x:
            return float(x[f])
    return None


def net_buy(legs, m_in, m_out):
    fills = []
    gross = 0.0
    for leg in legs:
        o = leg_px(leg, m_in, 0, 0) or leg_px(leg, m_in, 3, 2)
        c = leg_px(leg, m_out, 3, 10)
        if o is None or c is None or o <= 1:
            return None
        b, s = o + HALF, max(0.05, c - HALF)
        gross += (s - b) * LOT
        fills += [(b, LOT, "buy"), (s, LOT, "sell")]
    return gross - kite_nfo_charges(fills)["total"]


def main():
    days = load()
    vixd = json.load(open(ROOT / "data/kite_history/vix_daily_long.json"))
    vx1 = {b["t"]: b["c"] for b in json.load(open(ROOT / "data/kite_history/vix_1m_long.json"))["bars"]}
    ds = sorted(days)
    exps = sorted(d for d in ds if days[d]["expiry_day"])
    dstat = {}
    for d in ds:
        idx = days[d]["idx"]
        hs = sorted(idx)
        dstat[d] = ((max(idx[h][1] for h in hs) - min(idx[h][2] for h in hs)) / idx[hs[0]][0] * 100, idx[hs[0]][0], idx[hs[-1]][3])
    rows = []
    for k, d in enumerate(ds):
        if k < 6:
            continue
        idx = days[d]["idx"]
        hs = sorted(idx)
        if len(hs) < 300:
            continue
        o = [idx[h][0] for h in hs]; hi = [idx[h][1] for h in hs]; lo = [idx[h][2] for h in hs]; c = [idx[h][3] for h in hs]
        adx, _ = adx_atr(hi, lo, c)
        pos = {h: i for i, h in enumerate(hs)}
        nxt = next((e for e in exps if e >= d), None)
        if not nxt:
            continue
        n_left = sum(1 for x in ds if d < x <= nxt)
        prev = ds[k - 1]
        r1 = dstat[prev][0]; r5 = mean(dstat[x][0] for x in ds[k - 5:k]); gap = (o[0] / dstat[prev][2] - 1) * 100
        vprev = vixd.get(prev)
        for m in range(mins("09:30"), mins("14:30") + 1, 5):
            T, p = HM[m], HM[m - 1]
            if p not in pos or HM[m - 61] not in pos:
                continue
            i = pos[p]
            S = c[i]
            K = round(S / 50) * 50
            ce, pe = days[d]["opt"].get((K, "CE")), days[d]["opt"].get((K, "PE"))
            if not ce or not pe:
                continue
            cpx, ppx = leg_px(ce, m - 1, 3), leg_px(pe, m - 1, 3)
            if not cpx or not ppx or cpx <= 1 or ppx <= 1:
                continue
            tmin = (mins("15:30") - m) + 375 * n_left
            Ty = tmin / (375 * 252)
            ivc, ivp = implied_vol(cpx, S, K, Ty, "CE"), implied_vol(ppx, S, K, Ty, "PE")
            if not ivc or not ivp:
                continue
            gc, gp = bs(S, K, Ty, ivc, "CE"), bs(S, K, Ty, ivp, "PE")
            th_h_c, th_h_p = gc[3] / (252 * 6.25), gp[3] / (252 * 6.25)  # per trading hour
            gam = gc[2] + gp[2]
            be = math.sqrt(2 * abs(th_h_c + th_h_p) / gam) if gam > 0 else 0.0
            rets = [math.log(c[j] / c[j - 1]) for j in range(i - 60, i + 1)]
            rv = lambda n: pstdev(rets[-n:]) * math.sqrt(375 * 252)  # noqa: E731
            seg = c[i - 60:i + 1]
            eff = abs(seg[-1] - seg[0]) / max(sum(abs(seg[j] - seg[j - 1]) for j in range(1, len(seg))), 1e-9)
            vnow = vx1.get(f"{d} {p}"); vopen = vx1.get(f"{d} 09:15")
            feats = [ivc, ivp, ivp - ivc, gc[1], gp[1], gam, gc[4] + gp[4], th_h_c / cpx * 100, th_h_p / ppx * 100, be,
                     rv(15), rv(30), rv(60), rv(30) / ((ivc + ivp) / 2), adx[i] or 0.0, eff, (S / o[0] - 1) * 100,
                     (max(hi[:i + 1]) - min(lo[:i + 1])) / o[0] * 100, gap, r1, r5,
                     vnow if vnow else np.nan, (vnow - vopen) if vnow and vopen else np.nan,
                     (m - 555) / 375, float(n_left), float(days[d]["expiry_day"])]
            tg = {"ce60": net_buy([ce], m, m + 60) if m + 60 <= mins("15:10") else None,
                  "pe60": net_buy([pe], m, m + 60) if m + 60 <= mins("15:10") else None,
                  "straddle_close": net_buy([ce, pe], m, mins("15:10"))}
            rows.append({"d": d, "m": m, "x": feats, "y": tg, "daily": [r1, r5, vprev if vprev else np.nan, gap]})
    print(f"rows {len(rows):,}", flush=True)
    tr = [r for r in rows if TRAIN[0] <= r["d"] <= TRAIN[1]]
    km = KMeans(4, random_state=0, n_init=10).fit(np.nan_to_num(np.array([r["daily"] for r in tr])))
    for r in rows:
        r["x"] = r["x"] + [float(km.predict(np.nan_to_num(np.array([r["daily"]])))[0])]

    def fit(train_rows, tgt):
        tr_ = [r for r in train_rows if r["y"][tgt] is not None]
        X = np.array([r["x"] for r in tr_]); y = np.clip(np.array([r["y"][tgt] for r in tr_]), -3000, 3000)
        ds_ = lgb.Dataset(X, y, categorical_feature=[len(r["x"]) - 1], free_raw_data=False)
        return lgb.train({"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 100,
                          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1, "seed": 0},
                         ds_, num_boost_round=400)

    def policy(sel_rows, preds, cut, tgt):
        hold = 60 if tgt != "straddle_close" else 10 ** 6
        out, busy = [], {}
        for r, p in sorted(zip(sel_rows, preds), key=lambda z: (z[0]["d"], z[0]["m"])):
            if r["y"][tgt] is None or r["m"] < busy.get(r["d"], -1) or p < cut:
                continue
            out.append(r)
            busy[r["d"]] = r["m"] + hold
        return out

    for tgt in TARGETS:
        model = fit(tr, tgt)
        va = [r for r in rows if VAL[0] <= r["d"] <= VAL[1] and r["y"][tgt] is not None]
        te = [r for r in rows if TEST[0] <= r["d"] <= TEST[1] and r["y"][tgt] is not None]
        pv = model.predict(np.array([r["x"] for r in va])); pt = model.predict(np.array([r["x"] for r in te]))
        best = None
        for q in (0.95, 0.9):
            cut = float(np.quantile(pv, q))
            v = [r["y"][tgt] for r in policy(va, pv, cut, tgt)]
            if v and (best is None or mean(v) > best[2]):
                best = (q, cut, mean(v), len(v))
        print(f"\n== {tgt}: validation picks top {100 - int(best[0] * 100)}% (cut ₹{best[1]:+.0f}): validation avg ₹{best[2]:+,.0f} over {best[3]} trades")
        allte = [r["y"][tgt] for r in te]
        print(f"   every TEST slot (normal buyer): {fmt(stats(allte), len(allte))}")
        if best[2] <= 0:
            print("   validation not positive -> no TEST trades taken (FAIL)")
        taken = [r["y"][tgt] for r in policy(te, pt, best[1], tgt)]
        rnd = [mean(random.Random(s).sample(allte, len(taken))) for s in range(200)] if taken else [0]
        a = stats(taken)
        ok = taken and best[2] > 0 and a[0] > 0 and a[1] >= 2 and a[0] > mean(rnd)
        print(f" {'PASS' if ok else '    '} TEST (fit once): {fmt(a, len(taken))} | random same count ₹{mean(rnd):+,.0f}")
        by = defaultdict(list)
        for r in policy(te, pt, best[1], tgt):
            by[r["d"][:4]].append(r["y"][tgt])
        print("   by year: " + "  ".join(f"{y} ₹{mean(v):+,.0f} (n {len(v)})" for y, v in sorted(by.items())))
        # walk-forward monthly
        wf = []
        for mo in sorted({r["d"][:7] for r in te}):
            mdl = fit([r for r in rows if r["d"] < f"{mo}-01"], tgt)
            mrows = [r for r in te if r["d"].startswith(mo)]
            pm = mdl.predict(np.array([r["x"] for r in mrows]))
            hist_pred = mdl.predict(np.array([r["x"] for r in rows if r["d"] < f"{mo}-01" and r["d"] >= "2024-09-01" and r["y"][tgt] is not None]))
            cutm = float(np.quantile(hist_pred, best[0]))
            wf += [r["y"][tgt] for r in policy(mrows, pm, cutm, tgt)]
        w = stats(wf)
        print(f" {'PASS' if wf and w[0] > 0 and w[1] >= 2 else '    '} TEST walk-forward: {fmt(w, len(wf))}")
        imp = sorted(zip(model.feature_importance("gain"), range(27)), reverse=True)[:6]
        names = ["iv_ce", "iv_pe", "iv_skew", "d_ce", "d_pe", "gamma", "vega", "theta%_ce", "theta%_pe", "breakeven_move",
                 "rv15", "rv30", "rv60", "rv/iv", "adx", "efficiency", "move_open", "range_sofar", "gap", "prev_range",
                 "range5", "vix", "vix_chg", "minute", "days_left", "expiry", "regime"]
        print("   top inputs: " + ", ".join(names[j] for _, j in imp))


if __name__ == "__main__":
    main()
