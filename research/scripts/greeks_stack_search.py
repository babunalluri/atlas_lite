#!/usr/bin/env python3
"""v3: search over the v2 stack's combinations, selected ONLY on 2023-24, judged once on 2025-26 (operator 4 Dec 2026:
"try different possibilities with these combinations and build a book if you find an edge").
Run with ../AI-trader/.venv after greeks_stack_v2.py has cached data/hf_options/_greeks_rows.pkl.

FROZEN before running.
Combos per target (ce60, pe60, straddle_close): inputs {base, +HMM, +IV forecast, +both} x model {LightGBM, XGBoost,
average, both-agree (each in its own top cut)} x cut {top 2%, 5%, 10% of that fold's training predictions} x risk engine
{off, on} = 96.
Selection: rolling-origin CV inside 2023-24 — fold 1 train Aug 2023 - Mar 2024 / score Apr - Jun 2024; fold 2 train to
Jun / score Jul - Sep; fold 3 train to Sep / score Oct - Dec. Score = mean of the three folds' average net per trade
(a fold with < 5 trades counts as 0). Per target the best combo is chosen (must be > 0 in all three folds, else the
target is dropped).
Final: the chosen combo trained on Aug 2023 - Dec 2024, applied once to Jan 2025 - Jul 2026; plus walk-forward (refit
monthly). PASS (-> book): TEST avg > 0 with t >= 2, positive in 2025 AND in 2026, above random timing, walk-forward > 0.
"""
from __future__ import annotations

import itertools
import math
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
import greeks_stack_v2 as v2  # noqa: E402
from buy_research_kit import fmt, load, stats  # noqa: E402

TARGETS = ("ce60", "pe60", "straddle_close")
FOLDS = (("2024-03-31", "2024-04-01", "2024-06-30"), ("2024-06-30", "2024-07-01", "2024-09-30"),
         ("2024-09-30", "2024-10-01", "2024-12-31"))
FINAL_TRAIN_END, TEST = "2024-12-31", ("2025-01-01", "2026-07-31")
PRM = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 100,
       "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1, "seed": 0}


def hmm_inputs(rows):
    """Attach the HMM prior (fitted on Aug 2023 - Aug 2024 only, as v2) to every row: r['hmm'] (3 probs)."""
    import json
    days = load(); ds = sorted(days)
    vixd = json.load(open(ROOT / "data/kite_history/vix_daily_long.json"))
    dfeat = {}
    for a, b in zip(ds, ds[1:]):
        ia, ib = days[a]["idx"], days[b]["idx"]
        ca, cb = ia[max(ia)][3], ib[max(ib)][3]
        rng = (max(v[1] for v in ib.values()) - min(v[2] for v in ib.values())) / ib[min(ib)][0] * 100
        if b in vixd and a in vixd:
            dfeat[b] = [math.log(cb / ca) * 100, math.log(max(rng, 1e-3)), vixd[b] - vixd[a]]
    dk = sorted(dfeat); X = np.array([dfeat[d] for d in dk])
    trm = np.array(["2023-08-01" <= d <= "2024-08-31" for d in dk])
    Z = (X - X[trm].mean(0)) / X[trm].std(0)
    mu, var, A, pi, emis = v2.hmm_fit_filter(Z[trm])
    B = emis(Z) + 1e-300
    f = pi.copy(); prior = {}
    for t, d in enumerate(dk):
        prior[d] = (f @ A) if t else pi
        f = prior[d] * B[t]; f /= f.sum()
    order = np.argsort(mu[:, 1])
    for r in rows:
        p = prior.get(r["d"])
        r["hmm"] = list(np.array(p)[order]) if p is not None else [np.nan] * 3


def iv_forecast(rows, tgt, train_end):
    """Out-of-fold IV-change prediction for rows up to train_end, a model on all of them for later rows."""
    tr = [r for r in rows if r["d"] <= train_end and r["div"][tgt] is not None]
    blocks = np.array_split(np.arange(len(tr)), 5)
    pred = {}
    for b in blocks:
        hold = set(b.tolist())
        fit = [tr[j] for j in range(len(tr)) if j not in hold]
        m = lgb.train(PRM, lgb.Dataset(np.array([r["x"] + r["hmm"] for r in fit]), np.array([r["div"][tgt] for r in fit])), 300)
        for j, v in zip(b, m.predict(np.array([tr[j]["x"] + r_h(tr[j]) for j in b]))):
            pred[id(tr[j])] = v
    m = lgb.train(PRM, lgb.Dataset(np.array([r["x"] + r["hmm"] for r in tr]), np.array([r["div"][tgt] for r in tr])), 300)
    later = [r for r in rows if r["d"] > train_end]
    for r, v in zip(later, m.predict(np.array([r["x"] + r["hmm"] for r in later]))):
        pred[id(r)] = v
    return pred


def r_h(r):
    return r["hmm"]


def features(r, inputs, ivp):
    x = list(r["x"])
    if inputs in ("hmm", "both"):
        x += r["hmm"]
    if inputs in ("iv", "both"):
        x += [ivp.get(id(r), np.nan)]
    return x


def fit_predict(train, apply, tgt, inputs, ivp):
    Xt = np.array([features(r, inputs, ivp) for r in train]); yt = np.clip(np.array([r["y"][tgt] for r in train]), -3000, 3000)
    Xa = np.array([features(r, inputs, ivp) for r in apply])
    lm = lgb.train(PRM, lgb.Dataset(Xt, yt), 400)
    xm = xgb.XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=50, random_state=0).fit(Xt, yt)
    return {"lgb": (lm.predict(Xt), lm.predict(Xa)), "xgb": (xm.predict(Xt), xm.predict(Xa))}


def select(preds, model, q):
    """Boolean 'take' per apply-row; cuts from the training predictions' quantile."""
    if model in ("lgb", "xgb"):
        tr_p, ap = preds[model]
        return ap >= np.quantile(tr_p, q)
    if model == "avg":
        tr_p = (preds["lgb"][0] + preds["xgb"][0]) / 2; ap = (preds["lgb"][1] + preds["xgb"][1]) / 2
        return ap >= np.quantile(tr_p, q)
    return (preds["lgb"][1] >= np.quantile(preds["lgb"][0], q)) & (preds["xgb"][1] >= np.quantile(preds["xgb"][0], q))


def policy(apply, take, tgt, risk):
    hold = 60 if tgt != "straddle_close" else 10 ** 6
    out, busy = [], {}
    day_pnl, day_n, streak, mon, dead = defaultdict(float), defaultdict(int), defaultdict(int), defaultdict(float), set()
    for r, t in sorted(zip(apply, take), key=lambda z: (z[0]["d"], z[0]["m"])):
        if not t or r["m"] < busy.get(r["d"], -1):
            continue
        d, mo, v = r["d"], r["d"][:7], r["y"][tgt]
        if risk and (mo in dead or day_n[d] >= 2 or day_pnl[d] <= -3000 or streak[d] >= 2):
            continue
        out.append(r); busy[d] = r["m"] + hold
        day_n[d] += 1; day_pnl[d] += v; mon[mo] += v; streak[d] = streak[d] + 1 if v < 0 else 0
        if mon[mo] <= -15000:
            dead.add(mo)
    return out


def main():
    rows = pickle.loads(v2.CACHE.read_bytes())
    hmm_inputs(rows)
    print(f"rows {len(rows):,}", flush=True)
    chosen = {}
    for tgt in TARGETS:
        ok = [r for r in rows if r["y"][tgt] is not None]
        scores = defaultdict(list)
        for tr_end, va_s, va_e in FOLDS:
            ivp = iv_forecast(ok, tgt, tr_end)
            train = [r for r in ok if r["d"] <= tr_end]; val = [r for r in ok if va_s <= r["d"] <= va_e]
            for inputs in ("base", "hmm", "iv", "both"):
                preds = fit_predict(train, val, tgt, inputs, ivp)
                for model, q, risk in itertools.product(("lgb", "xgb", "avg", "agree"), (0.98, 0.95, 0.9), (False, True)):
                    tr_ = policy(val, select(preds, model, q), tgt, risk)
                    v = [r["y"][tgt] for r in tr_]
                    scores[(inputs, model, q, risk)].append(mean(v) if len(v) >= 5 else 0.0)
            print(f"  {tgt}: fold to {tr_end} done", flush=True)
        ranked = sorted(scores.items(), key=lambda kv: -mean(kv[1]))
        print(f"\n== {tgt}: top 5 combos by rolling-validation score (2024 folds)")
        for k, s in ranked[:5]:
            print(f"   {k}: folds {[round(x) for x in s]} mean ₹{mean(s):+,.0f}")
        best = next(((k, s) for k, s in ranked if min(s) > 0), None)
        print(f"   positive in all 3 folds: {sum(1 for k, s in ranked if min(s) > 0)} of {len(ranked)}")
        if best is None:
            print("   -> no combo positive in every fold: target dropped")
            continue
        chosen[tgt] = best[0]
        inputs, model, q, risk = best[0]
        ivp = iv_forecast(ok, tgt, FINAL_TRAIN_END)
        train = [r for r in ok if r["d"] <= FINAL_TRAIN_END]; test = [r for r in ok if TEST[0] <= r["d"] <= TEST[1]]
        preds = fit_predict(train, test, tgt, inputs, ivp)
        taken = policy(test, select(preds, model, q), tgt, risk)
        xs = [r["y"][tgt] for r in taken]
        allv = [r["y"][tgt] for r in test]
        rnd = mean(mean(random.Random(s).sample(allv, len(xs))) for s in range(200)) if xs else 0
        y25 = [r["y"][tgt] for r in taken if r["d"] < "2026"]; y26 = [r["y"][tgt] for r in taken if r["d"] >= "2026"]
        # walk-forward: refit each test month on all earlier rows (cut quantile from its own training predictions)
        wf = []
        for mo in sorted({r["d"][:7] for r in test}):
            tr_m = [r for r in ok if r["d"] < f"{mo}-01"]; ap_m = [r for r in test if r["d"].startswith(mo)]
            ivm = iv_forecast(ok, tgt, max(r["d"] for r in tr_m)) if inputs in ("iv", "both") else {}
            pm = fit_predict(tr_m, ap_m, tgt, inputs, ivm)
            wf += [r["y"][tgt] for r in policy(ap_m, select(pm, model, q), tgt, risk)]
        a = stats(xs); w = stats(wf)
        passed = bool(xs) and a[0] > 0 and a[1] >= 2 and y25 and y26 and mean(y25) > 0 and mean(y26) > 0 and a[0] > rnd and wf and w[0] > 0
        print(f"   CHOSEN {best[0]} -> TEST {fmt(a, len(xs))} | 2025 ₹{mean(y25) if y25 else 0:+,.0f} (n {len(y25)}) "
              f"2026 ₹{mean(y26) if y26 else 0:+,.0f} (n {len(y26)}) | random ₹{rnd:+,.0f} | walk-forward {fmt(w, len(wf))}")
        print(f"   {'PASS -> build a book' if passed else 'FAIL'}")
    pickle.dump(chosen, open(ROOT / "research/scripts/greeks_stack_search_chosen.pkl", "wb"))


if __name__ == "__main__":
    main()
