#!/usr/bin/env python3
"""Operator 5 Dec 2026: "check these setups" (an outside write-up). Setup A = opening-gap exhaustion + VWAP reversal;
Setup B = volatility compression -> expansion. Staged as the write-up asks: stage 2 = the underlying edge in NIFTY points,
stage 3 = real option prices. FROZEN before running.

DATA LIMITS: no historical NIFTY futures minutes (Kite keeps ~60 days) and the index has no volume, so
  VWAP (index stage, 2019-04..2026-11) = time-weighted average price since 09:15 (TWAP);
  VWAP (option stage, 2023-08..2026-07) = index price weighted by near-ATM option volume (CE + PE within ±200) each
  minute — also run with TWAP. "Futures momentum confirms" = the retest candle closes red / green in the trade direction.

SETUP A (all from 5-min candles built from 09:15):
  gap% = (09:15 open - previous close) / previous close; ATR% = mean of the previous 20 days' (high - low) / close.
  Signal day: |gap%| >= g x ATR%, g in {0.25, 0.5, 0.75}. Gap up -> look for a short reversal (gap down mirrored):
  first-15-min high above the open (an initial push); from the 09:30 candle to the 11:25 candle, the first 5-min candle
  closing BELOW VWAP = cross. Entry: (no-retest) next minute's open; (retest) a later candle within 6 candles whose high
  reaches VWAP and that closes below VWAP and red -> next minute's open; a candle closing back above VWAP cancels.
  Stop = highest high from the cross candle to the entry (structure), R = stop - entry, min 10 pts.
  Target = 1.5 R; time exit H in {30, 45} min. Index stops / targets on 1-min high / low (stop first).
SETUP B:
  Morning range = 09:15 - 10:14 high / low. Compression: morning range / median of the previous 20 days' morning ranges
  <= q, q in {0.6, 0.8}; low-vol filter (variant): previous day's range below its 20-day average.
  Breakout: from 10:15 to 13:55 the first 5-min candle closing beyond the morning range; acceptance = the next 5-min
  candle also closes beyond -> entry next minute's open. Volume confirmation (option stage variant): breakout candle's
  option volume >= 1.5x the average of the 6 candles before it. IV / premium filter (option stage variant): skip if the
  ATM straddle at entry costs more than the ATM straddle at 10:14 (premium already inflated).
  Stop = the range midpoint, target 1.5 R; exit H in {45 min, 15:10}.
OPTION STAGE: non-expiry days (write-up step 5); buy ATM (nearest the spot) or 1 strike ITM (50 pts) CE / PE at the
  entry minute's open + 0.5; sell at the exit minute's close - 0.5; Kite charges; 1 lot.
INDEX STAGE: points in the trade direction, gross and net of 15 pts (futures round trip with STT).
Random baseline: same signal days, same side-rule-free random side and random entry minute in the same window, same
  exit mechanics with the same R.
Judging (protocol 5 Dec): pick on the first period (index: 2019-22; options: 2023-24), then later periods once;
  PASS = positive in every later period, pooled t >= 3, above random.
"""
from __future__ import annotations

import itertools
import json
import random
import sys
from collections import defaultdict
from statistics import mean, median

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HALF, HM, LOT, fmt, kite_nfo_charges, load, mins, stats  # noqa: E402

ROOT = "/Users/babunalluri/MyWork/atlas_lite"
FUT_COST = 15.0


# ---------------------------------------------------------------- data
def index_days_long():
    bars = json.load(open(f"{ROOT}/data/kite_history/nifty_1m_long.json"))["bars"]
    out = defaultdict(dict)
    for b in bars:
        out[b["t"][:10]][b["t"][11:16]] = (b["o"], b["h"], b["l"], b["c"])
    return dict(out)


def day_table(days_idx):
    """Per day: prev close, ATR% (20d), morning range, median morning range (20d), prev range vs 20d avg."""
    ds = sorted(d for d in days_idx if "09:15" in days_idx[d] and len(days_idx[d]) > 300)
    info = {}
    rng, mrn, cls = {}, {}, {}
    for d in ds:
        bs = days_idx[d]
        hi = max(v[1] for v in bs.values()); lo = min(v[2] for v in bs.values())
        cls[d] = bs[max(bs)][3]
        rng[d] = (hi - lo) / cls[d] * 100
        mb = [bs[HM[m]] for m in range(mins("09:15"), mins("10:15")) if HM[m] in bs]
        mrn[d] = max(v[1] for v in mb) - min(v[2] for v in mb) if mb else None
    for k, d in enumerate(ds):
        if k < 21:
            continue
        p = ds[k - 20:k]
        mr = [mrn[x] for x in p if mrn[x]]
        info[d] = {"pc": cls[ds[k - 1]], "atr": mean(rng[x] for x in p), "mr_med": median(mr) if mr else None,
                   "lowvol": rng[ds[k - 1]] < mean(rng[x] for x in p)}
    return info


def candles5(bs, weight):
    """5-min candles from 09:15: list of dict(start, end_minute, o, h, l, c, w, vwap_at_close)."""
    out, cum_pw, cum_w = [], 0.0, 0.0
    vw = {}
    for m in range(mins("09:15"), mins("15:30")):
        x = bs.get(HM[m])
        if not x:
            continue
        w = weight(HM[m]) if weight else 1.0
        tp = (x[1] + x[2] + x[3]) / 3
        cum_pw += tp * w; cum_w += w
        vw[m] = cum_pw / cum_w if cum_w else tp
    for s in range(mins("09:15"), mins("15:25"), 5):
        xs = [(m, bs[HM[m]]) for m in range(s, s + 5) if HM[m] in bs]
        if not xs:
            continue
        last = xs[-1][0]
        out.append({"s": s, "e": last, "o": xs[0][1][0], "h": max(v[1] for _, v in xs), "l": min(v[2] for _, v in xs),
                    "c": xs[-1][1][3], "w": sum(weight(HM[m]) for m, _ in xs) if weight else 0.0, "vwap": vw.get(last)})
    return out


# ---------------------------------------------------------------- signals -> (entry_minute, up, R, hold_max_minute)
def setup_a(bs, inf, cs, g, retest, H):
    o = bs["09:15"][0]
    gap = (o - inf["pc"]) / inf["pc"] * 100
    if abs(gap) < g * inf["atr"]:
        return None
    up_gap = gap > 0
    first = [bs[HM[m]] for m in range(mins("09:15"), mins("09:30")) if HM[m] in bs]
    if up_gap and max(v[1] for v in first) <= o:
        return None
    if not up_gap and min(v[2] for v in first) >= o:
        return None
    want_up = not up_gap  # reversal direction
    win = [c for c in cs if mins("09:30") <= c["s"] <= mins("11:25")]
    for i, c in enumerate(win):
        if c["vwap"] is None:
            continue
        crossed = c["c"] < c["vwap"] if up_gap else c["c"] > c["vwap"]
        if not crossed:
            continue
        ent_i = None
        if not retest:
            ent_i = i
        else:
            for j in range(i + 1, min(i + 7, len(win))):
                d = win[j]
                back = d["c"] > d["vwap"] if up_gap else d["c"] < d["vwap"]
                if back:
                    return None
                touch = d["h"] >= d["vwap"] if up_gap else d["l"] <= d["vwap"]
                colour = d["c"] < d["o"] if up_gap else d["c"] > d["o"]
                if touch and colour:
                    ent_i = j
                    break
            if ent_i is None:
                return None
        em = win[ent_i]["e"] + 1
        if HM[em] not in bs:
            return None
        ep = bs[HM[em]][0]
        seg = win[i:ent_i + 1]
        stop = max(x["h"] for x in seg) if up_gap else min(x["l"] for x in seg)
        R = max(10.0, (stop - ep) if up_gap else (ep - stop))
        return em, want_up, R, em + H
    return None


def setup_b(bs, inf, cs, q, lowvol, volc, H, H_close):
    if not inf["mr_med"]:
        return None
    mb = [bs[HM[m]] for m in range(mins("09:15"), mins("10:15")) if HM[m] in bs]
    hi, lo = max(v[1] for v in mb), min(v[2] for v in mb)
    if (hi - lo) / inf["mr_med"] > q or (lowvol and not inf["lowvol"]):
        return None
    mid = (hi + lo) / 2
    win = [c for c in cs if mins("10:15") <= c["s"] <= mins("13:55")]
    for i in range(len(win) - 1):
        c, n = win[i], win[i + 1]
        if c["c"] > hi:
            up = True
        elif c["c"] < lo:
            up = False
        else:
            continue
        if volc:
            prev = [x["w"] for x in cs if c["s"] - 30 <= x["s"] < c["s"]]
            if not prev or c["w"] < 1.5 * mean(prev):
                return None
        if not ((n["c"] > hi) if up else (n["c"] < lo)):
            return None
        em = n["e"] + 1
        if HM[em] not in bs:
            return None
        ep = bs[HM[em]][0]
        R = max(10.0, abs(ep - mid))
        return em, up, R, (mins("15:10") if H_close else min(em + H, mins("15:10")))
    return None


# ---------------------------------------------------------------- exits
def index_exit(bs, em, up, R, end):
    ep = bs[HM[em]][0]
    for m in range(em, min(end, mins("15:10")) + 1):
        x = bs.get(HM[m])
        if not x:
            continue
        adv = (ep - x[2]) if up else (x[1] - ep)
        fav = (x[1] - ep) if up else (ep - x[2])
        if adv >= R:
            return m, -R
        if fav >= 1.5 * R:
            return m, 1.5 * R
    m = min(end, mins("15:10"))
    while HM[m] not in bs and m > em:
        m -= 1
    return m, (bs[HM[m]][3] - ep) if up else (ep - bs[HM[m]][3])


def option_trade(day, em, up, exit_m, itm):
    idx = day["idx"]
    prev = idx.get(HM[em - 1])
    if not prev:
        return None
    k = round(prev[3] / 50) * 50
    side = "CE" if up else "PE"
    K = (k - 50 if up else k + 50) if itm else k
    leg = day["opt"].get((K, side))
    if not leg or not leg.get(HM[em]):
        return None
    buy = float(leg[HM[em]][0]) + HALF
    sell = None
    for j in range(6):
        y = leg.get(HM[exit_m - j])
        if y:
            sell = float(y[3]) - HALF
            break
    if sell is None or buy <= 1:
        return None
    sell = max(0.05, sell)
    return (sell - buy) * LOT - kite_nfo_charges([(buy, LOT, "buy"), (sell, LOT, "sell")])["total"]


def straddle(day, hm):
    x = day["idx"].get(hm)
    if not x:
        return None
    k = round(x[3] / 50) * 50
    c, p = day["opt"].get((k, "CE"), {}).get(hm), day["opt"].get((k, "PE"), {}).get(hm)
    return float(c[3]) + float(p[3]) if c and p else None


def vol_weight(day):
    def w(hm):
        x = day["idx"].get(hm)
        if not x:
            return 0.0
        k = round(x[3] / 50) * 50
        tot = 0.0
        for kk in range(k - 200, k + 201, 50):
            for s in ("CE", "PE"):
                y = day["opt"].get((kk, s), {}).get(hm)
                if y:
                    tot += y[4]
        return tot
    return w


# ---------------------------------------------------------------- runs
def summarise(label, per):
    parts = []
    for p, xs in per.items():
        parts.append(f"{p} {fmt(stats(xs), len(xs))}")
    print(f"  {label}\n      " + "\n      ".join(parts), flush=True)


def index_stage():
    print("=== STAGE 2: NIFTY points (TWAP as VWAP), 2019-22 pick / 2023-24 / 2025-26 ===", flush=True)
    days = index_days_long()
    info = day_table(days)
    per_cfg = {}
    cs_cache = {d: candles5(days[d], None) for d in info}
    def period(d):
        return "2019-22" if d < "2023" else ("2023-24" if d < "2025" else "2025-26")
    cfgs = [("A", g, rt, H) for g, rt, H in itertools.product((0.25, 0.5, 0.75), (False, True), (30, 45))] + \
           [("B", q, lv, H) for q, lv, H in itertools.product((0.6, 0.8), (False, True), (45, "close"))]
    rng = random.Random(0)
    for cfg in cfgs:
        res, rnd = defaultdict(list), defaultdict(list)
        for d, inf in info.items():
            bs = days[d]
            sig = setup_a(bs, inf, cs_cache[d], *cfg[1:]) if cfg[0] == "A" else \
                setup_b(bs, inf, cs_cache[d], cfg[1], cfg[2], False, 45, cfg[3] == "close")
            if not sig:
                continue
            em, up, R, end = sig
            _, pts = index_exit(bs, em, up, R, end)
            res[period(d)].append(pts - FUT_COST)
            lo_m, hi_m = (mins("09:30"), mins("11:30")) if cfg[0] == "A" else (mins("10:25"), mins("14:05"))
            rm = rng.randint(lo_m, hi_m)
            if HM[rm] in bs:
                _, rp = index_exit(bs, rm, rng.random() < 0.5, R, rm + (end - em))
                rnd[period(d)].append(rp - FUT_COST)
        per_cfg[cfg] = (res, rnd)
    for setup in ("A", "B"):
        print(f"\n-- Setup {setup}: net pts a trade after {FUT_COST:.0f} pts cost (gross = net + {FUT_COST:.0f})")
        rows = [(c, v) for c, v in per_cfg.items() if c[0] == setup]
        rows.sort(key=lambda cv: -(mean(cv[1][0]["2019-22"]) if cv[1][0]["2019-22"] else -1e9))
        for c, (res, rnd) in rows:
            line = " ".join(f"{p} {mean(res[p]):+6.1f} (n {len(res[p]):3d}, t {stats(res[p])[1]:+4.1f}, random {mean(rnd[p]) if rnd[p] else 0:+6.1f})"
                            for p in ("2019-22", "2023-24", "2025-26") if res[p])
            print(f"   {str(c[1:]):22} {line}")
    return per_cfg


def option_stage():
    print("\n=== STAGE 3: real option prices, non-expiry days, 2023-24 pick / 2025-26 ===", flush=True)
    od = load()
    days_idx = {d: v["idx"] for d, v in od.items()}
    info = day_table(days_idx)
    rng = random.Random(1)
    out = {}
    for vw_kind in ("optvol", "twap"):
        cs_cache = {d: candles5(od[d]["idx"], vol_weight(od[d]) if vw_kind == "optvol" else None)
                    for d in info if not od[d]["expiry_day"]}
        cs_vol = {d: candles5(od[d]["idx"], vol_weight(od[d])) for d in cs_cache} if vw_kind == "twap" else cs_cache
        cfgs = [("A", g, rt, H, itm) for g, rt, H, itm in itertools.product((0.25, 0.5, 0.75), (False, True), (30, 45), (False, True))]
        if vw_kind == "optvol":
            cfgs += [("B", q, lv, vc, ivf, H, itm) for q, lv, vc, ivf, H, itm in
                     itertools.product((0.6, 0.8), (False, True), (False, True), (False, True), (45, "close"), (False, True))]
        for cfg in cfgs:
            res, rnd = defaultdict(list), defaultdict(list)
            for d in cs_cache:
                bs = od[d]["idx"]; inf = info[d]
                if cfg[0] == "A":
                    sig = setup_a(bs, inf, cs_cache[d], cfg[1], cfg[2], cfg[3]); itm = cfg[4]
                else:
                    sig = setup_b(bs, inf, cs_vol[d], cfg[1], cfg[2], cfg[3], 45, cfg[5] == "close"); itm = cfg[6]
                    if sig and cfg[4]:
                        a, b = straddle(od[d], HM[sig[0] - 1]), straddle(od[d], "10:14")
                        if a is None or b is None or a > b:
                            sig = None
                if not sig:
                    continue
                em, up, R, end = sig
                xm, _ = index_exit(bs, em, up, R, end)
                v = option_trade(od[d], em, up, xm, itm)
                if v is None:
                    continue
                p = "2023-24" if d < "2025" else "2025-26"
                res[p].append(v)
                lo_m, hi_m = (mins("09:30"), mins("11:30")) if cfg[0] == "A" else (mins("10:25"), mins("14:05"))
                rm = rng.randint(lo_m, hi_m)
                if HM[rm] in bs:
                    rup = rng.random() < 0.5
                    rx, _ = index_exit(bs, rm, rup, R, rm + (end - em))
                    rv = option_trade(od[d], rm, rup, rx, itm)
                    if rv is not None:
                        rnd[p].append(rv)
            out[(vw_kind,) + cfg] = (res, rnd)
    for setup in ("A", "B"):
        rows = [(c, v) for c, v in out.items() if c[1] == setup]
        rows.sort(key=lambda cv: -(mean(cv[1][0]["2023-24"]) if len(cv[1][0]["2023-24"]) >= 10 else -1e9))
        npos = sum(1 for c, (r, _) in rows if r["2023-24"] and r["2025-26"] and mean(r["2023-24"]) > 0 and mean(r["2025-26"]) > 0)
        print(f"\n-- Setup {setup}: {len(rows)} cells, positive in both periods: {npos}. Top 8 by 2023-24 (n >= 10):")
        for c, (res, rnd) in rows[:8]:
            allx = res["2023-24"] + res["2025-26"]
            print(f"   {str(c):52} 2023-24 ₹{mean(res['2023-24']):+5,.0f} (n {len(res['2023-24'])}) | 2025-26 "
                  f"₹{mean(res['2025-26']) if res['2025-26'] else 0:+5,.0f} (n {len(res['2025-26'])}) | pooled t {stats(allx)[1]:+.1f} | "
                  f"random ₹{mean(rnd['2023-24'] + rnd['2025-26']) if rnd['2023-24'] + rnd['2025-26'] else 0:+,.0f}")
        best = rows[0]
        r = best[1][0]
        allx = r["2023-24"] + r["2025-26"]
        rr = best[1][1]["2023-24"] + best[1][1]["2025-26"]
        ok = r["2025-26"] and mean(r["2025-26"]) > 0 and mean(r["2023-24"]) > 0 and stats(allx)[1] >= 3 and mean(allx) > (mean(rr) if rr else 0)
        print(f"   CHOSEN {best[0]} -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    if "opt" not in sys.argv:
        index_stage()
    if "idx" not in sys.argv:
        option_stage()
