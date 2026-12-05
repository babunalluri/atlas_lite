#!/usr/bin/env python3
"""Expiry-day DECAY SCALPER on real 1-minute option prices (HF minute data, verified). Operator 3 Dec 2026: "think
around this and build a scalper".

FROZEN before running. Expiry days only. From START, sell the ATM straddle (strike nearest the index) at the last trades
- 0.5 each. Each minute value the position at the legs' closes (+0.5 each to buy back). Take profit when the cost to
buy back <= (1 - TP) x the credit; stop when it >= (1 + SL) x the credit; then sell a fresh ATM straddle on the next
minute (re-entries allowed until 14:45). Square off at 15:10. Kite charges on all four fills, 1 lot (index lot).
Grid: START {10:00, 11:00, 12:00, 13:00, 14:00} x TP {15, 25, 35, 50%} x SL {15, 25, 40%, none} = 80 cells.
SEARCH Aug 2023 - Dec 2024, TEST Jan 2025 - Jul 2026 (one look). Pass: search t >= 2.5, test avg > 0 and t >= 2.
"""
import glob
import itertools
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

H = Path("/Users/babunalluri/MyWork/atlas_lite/data/hf_options")
HALF = 0.5
SEARCH, TEST = ("2023-08-01", "2024-12-31"), ("2025-01-01", "2026-07-31")


def mins(hm):
    return int(hm[:2]) * 60 + int(hm[3:5])


def last_px(leg, hm, back=5):
    for m in range(mins(hm), mins(hm) - back - 1, -1):
        x = leg.get(f"{m // 60:02d}:{m % 60:02d}")
        if x:
            return x[3]
    return None


def day_pnl(day, start, tp, sl, lot):
    sp = day["spot"]
    hms = [h for h in sorted(sp) if start <= h <= "15:10"]
    total, pos, fills, n = 0.0, None, [], 0
    for hm in hms:
        if pos is None:
            if hm > "14:45":
                break
            S = sp[hm][2]
            ks = sorted({k for (k, t) in day["opt"]})
            if not ks:
                return None, 0
            K = min(ks, key=lambda k: abs(k - S))
            ce, pe = day["opt"].get((K, "CE"), {}), day["opt"].get((K, "PE"), {})
            pc_, pp_ = last_px(ce, hm), last_px(pe, hm)
            if not pc_ or not pp_:
                continue
            sc, spp = max(0.05, pc_ - HALF), max(0.05, pp_ - HALF)
            pos = (ce, pe, sc + spp, sc, spp)
            continue
        ce, pe, credit, sc, spp = pos
        bc, bp = last_px(ce, hm), last_px(pe, hm)
        if bc is None or bp is None:
            continue
        cost = bc + bp + 2 * HALF
        if cost <= (1 - tp) * credit or (sl and cost >= (1 + sl) * credit) or hm >= "15:10":
            ch = kite_nfo_charges([(sc, lot, "sell"), (spp, lot, "sell"), (bc + HALF, lot, "buy"), (bp + HALF, lot, "buy")])
            total += (credit - cost) * lot - ch["total"]
            n += 1
            pos = None
            if hm >= "15:10":
                break
    if pos is not None:  # data ended before 15:10: close at the last prices seen
        ce, pe, credit, sc, spp = pos
        bc, bp = last_px(ce, "15:10", 60), last_px(pe, "15:10", 60)
        if bc is None or bp is None:
            return None, n
        cost = bc + bp + 2 * HALF
        ch = kite_nfo_charges([(sc, lot, "sell"), (spp, lot, "sell"), (bc + HALF, lot, "buy"), (bp + HALF, lot, "buy")])
        total += (credit - cost) * lot - ch["total"]
        n += 1
    return total, n


def stats(xs):
    t = mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 1 and pstdev(xs) else 0
    peak = cur = dd = 0.0
    for x in xs:
        cur += x
        peak = max(peak, cur)
        dd = min(dd, cur - peak)
    return mean(xs), t, sum(1 for x in xs if x > 0) / len(xs), min(xs), dd


def main(index="NIFTY", lot=65, cache="_nifty_days_full.pkl"):
    days = pickle.loads((H / cache).read_bytes())
    exps = {Path(f).name.rsplit("_", 1)[1][:10] for f in glob.glob(str(H / f"options_{index}_*.parquet"))}
    eds = sorted(d for d in days if d in exps)
    print(f"{index} expiry days with data: {len(eds)} ({eds[0]} .. {eds[-1]})")
    rows = []
    for start, tp, sl in itertools.product(("10:00", "11:00", "12:00", "13:00", "14:00"), (0.15, 0.25, 0.35, 0.5),
                                           (0.15, 0.25, 0.4, None)):
        res = {d: day_pnl(days[d], start, tp, sl, lot) for d in eds}
        ok = {d: v for d, v in res.items() if v[0] is not None}
        s1 = [v[0] for d, v in ok.items() if SEARCH[0] <= d <= SEARCH[1]]
        s2 = [v[0] for d, v in ok.items() if TEST[0] <= d <= TEST[1]]
        trades = mean(v[1] for v in ok.values())
        rows.append(((start, tp, sl), stats(s1), stats(s2), len(s1), len(s2), trades))
    rows.sort(key=lambda r: -r[1][1])
    print("ranked by SEARCH t; per expiry day, 1 lot:")
    for (start, tp, sl), a, b, n1, n2, tr in rows[:20]:
        ok = a[1] >= 2.5 and b[0] > 0 and b[1] >= 2
        print(f"  {'PASS' if ok else '    '} start {start} TP {tp:.0%} SL {('+' + format(sl, '.0%')) if sl else 'none':5} ({tr:.1f} trades/day) | "
              f"SEARCH n {n1:3d} ₹{a[0]:+6,.0f} t {a[1]:+4.1f} won {a[2]:.0%} worst ₹{a[3]:+8,.0f} | "
              f"TEST n {n2:3d} ₹{b[0]:+6,.0f} t {b[1]:+4.1f} won {b[2]:.0%} worst ₹{b[3]:+8,.0f} dd ₹{b[4]:+8,.0f}")
    print(f"cells passing: {sum(1 for r in rows if r[1][1] >= 2.5 and r[2][0] > 0 and r[2][1] >= 2)} of {len(rows)}")


if __name__ == "__main__":
    main()
