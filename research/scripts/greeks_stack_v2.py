#!/usr/bin/env python3
"""v2: LightGBM + XGBoost + HMM regimes + IV forecasting + an independent risk engine (operator 4 Dec 2026).
Run with ../AI-trader/.venv. Builds on greeks_lgbm.py (same rows, splits, fills).

FROZEN before running.
1 Rows: greeks_lgbm.py rows (cached to data/hf_options/_greeks_rows.pkl) + the ATM straddle IV at the exit (60 min and
  15:10) for the IV target.
2 HMM: 3-state Gaussian HMM (diagonal, EM 100 iterations, numpy) on daily [close-to-close log return, log range %,
  VIX change], fitted on TRAIN days; each day gets the FILTERED state probabilities of the PREVIOUS day propagated one
  step (no look-ahead) -> 3 inputs.
3 IV forecast: LightGBM of the change in ATM straddle IV over the hold (60 min / to 15:10); for TRAIN rows out-of-fold
  (5 time blocks), for later rows a model fitted on all TRAIN -> 1 input per target.
4 Profitability: LightGBM and XGBoost regressors of net Rs (same targets as v1), averaged; validation (Sep-Dec 2024)
  picks top 5% or 10% (must be > 0 there); TEST Jan 2025 - Jul 2026 once; one trade at a time per target.
5 Risk engine (independent, applied to the trades the model picks, never to the model): at most 2 trades a day; stop
  for the day after a day loss of Rs 3,000 or 2 losses in a row; stop for the month after a month loss of Rs 15,000.
PASS (model): TEST avg > 0 with t >= 2 and above random. Risk engine reported as before / after (avg, worst day, max DD).
"""
from __future__ import annotations

import math
import os
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import lightgbm as lgb
import numpy as np
import xgboost as xgb

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research/scripts"))
import greeks_lgbm as g1  # noqa: E402
from buy_research_kit import HM, fmt, load, mins, stats  # noqa: E402

CACHE = ROOT / "data/hf_options/_greeks_rows.pkl"
TRAIN, VAL, TEST = g1.TRAIN, g1.VAL, g1.TEST


def build_rows():
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    days = load()
    rows = []
    orig_main_rows = []

    # reuse greeks_lgbm's row builder by running its body up to the rows (copied minimal: call its pieces)
    import json
    vixd = json.load(open(ROOT / "data/kite_history/vix_daily_long.json"))
    vx1 = {b["t"]: b["c"] for b in json.load(open(ROOT / "data/kite_history/vix_1m_long.json"))["bars"]}
    ds = sorted(days)
    exps = sorted(d for d in ds if days[d]["expiry_day"])
    dstat = {}
    for d in ds:
        idx = days[d]["idx"]; hs = sorted(idx)
        dstat[d] = ((max(idx[h][1] for h in hs) - min(idx[h][2] for h in hs)) / idx[hs[0]][0] * 100, idx[hs[0]][0], idx[hs[-1]][3])
    for k, d in enumerate(ds):
        if k < 6:
            continue
        idx = days[d]["idx"]; hs = sorted(idx)
        if len(hs) < 300:
            continue
        o = [idx[h][0] for h in hs]; hi = [idx[h][1] for h in hs]; lo = [idx[h][2] for h in hs]; c = [idx[h][3] for h in hs]
        adx, _ = g1.adx_atr(hi, lo, c)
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
            i = pos[p]; S = c[i]; K = round(S / 50) * 50
            ce, pe = days[d]["opt"].get((K, "CE")), days[d]["opt"].get((K, "PE"))
            if not ce or not pe:
                continue
            cpx, ppx = g1.leg_px(ce, m - 1, 3), g1.leg_px(pe, m - 1, 3)
            if not cpx or not ppx or cpx <= 1 or ppx <= 1:
                continue
            tmin = (mins("15:30") - m) + 375 * n_left; Ty = tmin / (375 * 252)
            ivc, ivp = g1.implied_vol(cpx, S, K, Ty, "CE"), g1.implied_vol(ppx, S, K, Ty, "PE")
            if not ivc or not ivp:
                continue
            gc, gp = g1.bs(S, K, Ty, ivc, "CE"), g1.bs(S, K, Ty, ivp, "PE")
            th_h_c, th_h_p = gc[3] / (252 * 6.25), gp[3] / (252 * 6.25)
            gam = gc[2] + gp[2]
            be = math.sqrt(2 * abs(th_h_c + th_h_p) / gam) if gam > 0 else 0.0
            rets = [math.log(c[j] / c[j - 1]) for j in range(i - 60, i + 1)]
            from statistics import pstdev
            rv = lambda n: pstdev(rets[-n:]) * math.sqrt(375 * 252)  # noqa: E731
            seg = c[i - 60:i + 1]
            eff = abs(seg[-1] - seg[0]) / max(sum(abs(seg[j] - seg[j - 1]) for j in range(1, len(seg))), 1e-9)
            vnow = vx1.get(f"{d} {p}"); vopen = vx1.get(f"{d} 09:15")
            iv0 = (ivc + ivp) / 2
            feats = [ivc, ivp, ivp - ivc, gc[1], gp[1], gam, gc[4] + gp[4], th_h_c / cpx * 100, th_h_p / ppx * 100, be,
                     rv(15), rv(30), rv(60), rv(30) / iv0, adx[i] or 0.0, eff, (S / o[0] - 1) * 100,
                     (max(hi[:i + 1]) - min(lo[:i + 1])) / o[0] * 100, gap, r1, r5,
                     vnow if vnow else np.nan, (vnow - vopen) if vnow and vopen else np.nan,
                     (m - 555) / 375, float(n_left), float(days[d]["expiry_day"])]
            def iv_at(mx):
                if mx > mins("15:10"):
                    return None
                px1, px2 = g1.leg_px(ce, mx, 3, 5), g1.leg_px(pe, mx, 3, 5)
                ix = pos.get(HM[mx]) or pos.get(HM[mx - 1])
                if not px1 or not px2 or ix is None:
                    return None
                Tx = ((mins("15:30") - mx) + 375 * n_left) / (375 * 252)
                a, b = g1.implied_vol(px1, c[ix], K, Tx, "CE"), g1.implied_vol(px2, c[ix], K, Tx, "PE")
                return (a + b) / 2 - iv0 if a and b else None
            tg = {"ce60": g1.net_buy([ce], m, m + 60) if m + 60 <= mins("15:10") else None,
                  "pe60": g1.net_buy([pe], m, m + 60) if m + 60 <= mins("15:10") else None,
                  "straddle_close": g1.net_buy([ce, pe], m, mins("15:10"))}
            rows.append({"d": d, "m": m, "x": feats, "y": tg, "daily": [r1, r5, vprev if vprev else np.nan, gap],
                         "div": {"ce60": iv_at(m + 60), "pe60": iv_at(m + 60), "straddle_close": iv_at(mins("15:10"))}})
    CACHE.write_bytes(pickle.dumps(rows))
    return rows


def hmm_fit_filter(X, n=3, iters=100, seed=0):
    """Gaussian HMM (diagonal) by EM; returns per-row one-step-ahead state probabilities (from rows before only)."""
    rng = np.random.default_rng(seed)
    T, D = X.shape
    mu = X[rng.choice(T, n, replace=False)]; var = np.tile(X.var(0), (n, 1)) + 1e-6
    A = np.full((n, n), 1 / n); pi = np.full(n, 1 / n)
    def emis(Xs):
        return np.exp(-0.5 * (((Xs[:, None, :] - mu[None]) ** 2) / var[None]).sum(-1)) / np.sqrt((2 * np.pi * var).prod(-1))[None]
    for _ in range(iters):
        B = emis(X) + 1e-300
        al = np.zeros((T, n)); c = np.zeros(T)
        al[0] = pi * B[0]; c[0] = al[0].sum(); al[0] /= c[0]
        for t in range(1, T):
            al[t] = (al[t - 1] @ A) * B[t]; c[t] = al[t].sum(); al[t] /= c[t]
        be = np.ones((T, n))
        for t in range(T - 2, -1, -1):
            be[t] = (A @ (B[t + 1] * be[t + 1])) / c[t + 1]
        ga = al * be; ga /= ga.sum(1, keepdims=True)
        xi = np.zeros((n, n))
        for t in range(T - 1):
            x = al[t][:, None] * A * (B[t + 1] * be[t + 1])[None]
            xi += x / x.sum()
        pi = ga[0]; A = xi / xi.sum(1, keepdims=True)
        mu = (ga.T @ X) / ga.sum(0)[:, None]
        var = np.stack([(ga[:, k:k + 1] * (X - mu[k]) ** 2).sum(0) / ga[:, k].sum() for k in range(n)]) + 1e-6
    return mu, var, A, pi, emis


def main():
    rows = build_rows()
    print(f"rows {len(rows):,}", flush=True)
    # ---- HMM on daily features
    days = load()
    ds = sorted(days)
    import json
    vixd = json.load(open(ROOT / "data/kite_history/vix_daily_long.json"))
    dfeat = {}
    for a, b in zip(ds, ds[1:]):
        ia, ib = days[a]["idx"], days[b]["idx"]
        ca, cb = ia[max(ia)][3], ib[max(ib)][3]
        rng = (max(v[1] for v in ib.values()) - min(v[2] for v in ib.values())) / ib[min(ib)][0] * 100
        if b in vixd and a in vixd:
            dfeat[b] = [math.log(cb / ca) * 100, math.log(max(rng, 1e-3)), vixd[b] - vixd[a]]
    dkeys = sorted(dfeat)
    Xall = np.array([dfeat[d] for d in dkeys])
    trmask = np.array([TRAIN[0] <= d <= TRAIN[1] for d in dkeys])
    mu_, sd_ = Xall[trmask].mean(0), Xall[trmask].std(0)
    Z = (Xall - mu_) / sd_
    mu, var, A, pi, emis = hmm_fit_filter(Z[trmask])
    B = emis(Z) + 1e-300
    filt = np.zeros((len(dkeys), 3)); f = pi.copy()
    prior = {}
    for t, d in enumerate(dkeys):
        prior[d] = (f @ A) if t else pi  # the day's regime known BEFORE its own data: previous filtered state, one step on
        f = (prior[d] if t else pi) * B[t]; f /= f.sum()
    order = np.argsort(mu[:, 1])  # sort states by range: calm, normal, stressed
    print("HMM states (calm / normal / stressed), mean daily range z:", np.round(mu[order, 1], 2).tolist())
    for r in rows:
        p = prior.get(r["d"])
        r["x2"] = r["x"] + (list(np.array(p)[order]) if p is not None else [np.nan] * 3)
    # ---- per target
    for tgt in g1.TARGETS:
        ok_rows = [r for r in rows if r["y"][tgt] is not None]
        tr = [r for r in ok_rows if TRAIN[0] <= r["d"] <= TRAIN[1]]
        va = [r for r in ok_rows if VAL[0] <= r["d"] <= VAL[1]]
        te = [r for r in ok_rows if TEST[0] <= r["d"] <= TEST[1]]
        # IV forecast (out-of-fold on TRAIN)
        prm = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 100, "verbose": -1, "seed": 0}
        ivtr = [r for r in tr if r["div"][tgt] is not None]
        blocks = np.array_split(np.arange(len(ivtr)), 5)
        oof = {}
        for bidx in blocks:
            hold = set(bidx.tolist())
            fit_rows = [ivtr[j] for j in range(len(ivtr)) if j not in hold]
            mdl = lgb.train(prm, lgb.Dataset(np.array([r["x2"] for r in fit_rows]), np.array([r["div"][tgt] for r in fit_rows])), 300)
            pr = mdl.predict(np.array([ivtr[j]["x2"] for j in bidx]))
            for j, v in zip(bidx, pr):
                oof[id(ivtr[j])] = v
        ivm = lgb.train(prm, lgb.Dataset(np.array([r["x2"] for r in ivtr]), np.array([r["div"][tgt] for r in ivtr])), 300)
        def xfull(rs, train=False):
            base = np.array([r["x2"] for r in rs])
            ivp = np.array([oof.get(id(r), np.nan) for r in rs]) if train else ivm.predict(base)
            return np.column_stack([base, ivp])
        Xtr, ytr = xfull(tr, True), np.clip(np.array([r["y"][tgt] for r in tr]), -3000, 3000)
        Xva, Xte = xfull(va), xfull(te)
        # IV forecast skill on TEST
        te_iv = [(p, r["div"][tgt]) for p, r in zip(Xte[:, -1], te) if r["div"][tgt] is not None]
        ivcorr = np.corrcoef([a for a, b in te_iv], [b for a, b in te_iv])[0, 1]
        lm = lgb.train({**prm, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1}, lgb.Dataset(Xtr, ytr), 400)
        xm = xgb.XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                              min_child_weight=50, random_state=0).fit(Xtr, ytr)
        pv = (lm.predict(Xva) + xm.predict(Xva)) / 2; pt = (lm.predict(Xte) + xm.predict(Xte)) / 2
        best = None
        for q in (0.95, 0.9):
            cut = float(np.quantile(pv, q))
            v = [r["y"][tgt] for r in g1_policy(va, pv, cut, tgt)]
            if v and (best is None or mean(v) > best[2]):
                best = (q, cut, mean(v), len(v))
        taken = g1_policy(te, pt, best[1], tgt) if best[2] > 0 else []
        xs = [r["y"][tgt] for r in taken]
        allte = [r["y"][tgt] for r in te]
        rnd = mean(mean(random.Random(s).sample(allte, len(xs))) for s in range(200)) if xs else 0
        a = stats(xs)
        ok = xs and a[0] > 0 and a[1] >= 2 and a[0] > rnd
        print(f"\n== {tgt}: IV-forecast corr on TEST {ivcorr:+.3f}; validation top {100 - int(best[0] * 100)}% avg ₹{best[2]:+,.0f} ({best[3]} trades)")
        print(f" {'PASS' if ok else '    '} ensemble TEST: {fmt(a, len(xs))} | random same count ₹{rnd:+,.0f} | every slot ₹{mean(allte):+,.0f}")
        # risk engine
        def risk(trs):
            out, day_pnl, day_n, streak, month_pnl, dead_month = [], defaultdict(float), defaultdict(int), defaultdict(int), defaultdict(float), set()
            for r in sorted(trs, key=lambda r: (r["d"], r["m"])):
                d, mo, v = r["d"], r["d"][:7], r["y"][tgt]
                if mo in dead_month or day_n[d] >= 2 or day_pnl[d] <= -3000 or streak[d] >= 2:
                    continue
                out.append(r); day_n[d] += 1; day_pnl[d] += v; month_pnl[mo] += v
                streak[d] = streak[d] + 1 if v < 0 else 0
                if month_pnl[mo] <= -15000:
                    dead_month.add(mo)
            return out
        def summary(trs):
            if not trs:
                return "no trades"
            byd = defaultdict(float)
            for r in trs:
                byd[r["d"]] += r["y"][tgt]
            cum = peak = dd = 0.0
            for d in sorted(byd):
                cum += byd[d]; peak = max(peak, cum); dd = min(dd, cum - peak)
            v = [r["y"][tgt] for r in trs]
            return f"n {len(v)} avg ₹{mean(v):+,.0f} total ₹{sum(v):+,.0f} worst day ₹{min(byd.values()):+,.0f} max DD ₹{dd:+,.0f}"
        print(f"   risk engine OFF: {summary(taken)}")
        print(f"   risk engine ON : {summary(risk(taken))}")


def g1_policy(sel_rows, preds, cut, tgt):
    hold = 60 if tgt != "straddle_close" else 10 ** 6
    out, busy = [], {}
    for r, p in sorted(zip(sel_rows, preds), key=lambda z: (z[0]["d"], z[0]["m"])):
        if r["m"] < busy.get(r["d"], -1) or p < cut:
            continue
        out.append(r); busy[r["d"]] = r["m"] + hold
    return out


if __name__ == "__main__":
    main()
