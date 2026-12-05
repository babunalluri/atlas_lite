#!/usr/bin/env python3
"""Intraday SELLING scalper on real 1-minute NIFTY option prices (HF thetrademarkk/india-index-options-1m, verified).

FROZEN before any run (3 Dec 2026 night, operator: "test the selling scalper").
Days: NON-expiry trading days Aug 2023 - Jul 2026, nearest weekly expiry. Entry at time E: K = strike nearest the
NIFTY index at E; sell the K CE and K PE at their last trade in [E-5 min, E] - 0.5 pt. Per-leg stop: the leg's
1-minute high >= (1 + STOP) x its entry price -> bought back at the level + 5% of the stop distance + 0.5 pt. Else bought
back at the last trade at or before the exit time + 0.5 pt (exit = E + HOLD, at most 15:10). Kite charges, 1 lot (65).
A day is skipped if either leg has no trade near E (counted).
Grid: E {09:45, 10:15, 11:00, 12:00} x HOLD {60, 120 min, to 15:10} x STOP {+25%, +50%, none} = 36 cells.
SEARCH Aug 2023 - Dec 2024; TEST Jan 2025 - Jul 2026, one look. Pass: search t >= 2.5 and test avg > 0 with t >= 2."""
import glob
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

import pyarrow.parquet as pq

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

H = Path("/Users/babunalluri/MyWork/atlas_lite/data/hf_options")
CACHE = Path("/Users/babunalluri/MyWork/atlas_lite/data/hf_options/_nifty_days.pkl")
LOT, HALF = 65, 0.5
SEARCH, TEST = ("2023-08-01", "2024-12-31"), ("2025-01-01", "2026-07-31")


HM = [f"{m // 60:02d}:{m % 60:02d}" for m in range(1440)]


def mins(hm):
    return int(hm[:2]) * 60 + int(hm[3:5])


def hm_of(m):
    return f"{m // 60:02d}:{m % 60:02d}"


def build():
    """{day: {"spot": {hm: close}, "opt": {(K, typ): [(hm, h, c), ...]}}} for non-expiry days, nearest expiry only."""
    idx = defaultdict(dict)
    for r in pq.read_table(H / "index_NIFTY.parquet", columns=["timestamp", "close"]).to_pylist():
        ts = str(r["timestamp"])
        idx[ts[:10]][ts[11:16]] = r["close"]
    files = sorted(glob.glob(str(H / "options_NIFTY_*.parquet")))
    exps = [f.rsplit("_", 1)[1][:10] for f in files]
    days = {}
    for f, e in zip(files, exps):
        prev = max([x for x in exps if x < e], default="0000")
        import pyarrow.compute as pc
        t = pq.read_table(f, columns=["timestamp", "high", "close", "strike", "option_type", "trading_day"])
        td = t.column("trading_day")
        t = t.filter(pc.and_(pc.greater(td, prev), pc.less(td, e)))  # only the days this expiry is the nearest
        wk = [v for d, m in idx.items() if prev < d < e for v in m.values()]
        if wk:  # strikes within 600 pts of the week's NIFTY range
            t = t.filter(pc.and_(pc.greater_equal(t.column("strike"), min(wk) - 600),
                                 pc.less_equal(t.column("strike"), max(wk) + 600)))
        import pyarrow as pa
        ns = pc.cast(pc.cast(t.column("timestamp"), pa.timestamp("ns", tz="UTC")), pa.int64())
        mod = pc.add(pc.divide(ns, 60_000_000_000), 330).to_pylist()  # IST minute of the day (UTC + 5:30)
        cols = t.to_pydict()
        by = defaultdict(lambda: defaultdict(list))
        for d, mm, k, ot, hi, cl in zip(cols["trading_day"], mod, cols["strike"], cols["option_type"],
                                       cols["high"], cols["close"]):
            by[d][(int(k), ot)].append((HM[mm % 1440], hi, cl))
        for d, legs in by.items():
            if d in idx:
                for v in legs.values():
                    v.sort()
                days[d] = {"spot": idx[d], "opt": dict(legs)}
        print(f"  {e}: {len(by)} days", flush=True)
    CACHE.write_bytes(pickle.dumps(days))
    return days


def trade(day, E, hold, stop):
    sp = [day["spot"][h] for h in sorted(day["spot"]) if h <= E]
    if not sp:
        return None
    S = sp[-1]
    ks = sorted({k for (k, t) in day["opt"]})
    if not ks:
        return None
    K = min(ks, key=lambda k: abs(k - S))
    x_hm = hm_of(min(mins(E) + hold, mins("15:10"))) if hold else "15:10"
    pnl, fills = 0.0, []
    for typ in ("CE", "PE"):
        b = day["opt"].get((K, typ))
        if not b:
            return None
        ent = [x for x in b if hm_of(mins(E) - 5) <= x[0] <= E]
        if not ent:
            return None
        ref = ent[-1][2]
        sale = max(0.05, ref - HALF)
        lvl = ref * (1 + stop) if stop else None
        out = None
        for hm, h, c in b:
            if hm <= E or hm > x_hm:
                continue
            if lvl is not None and h >= lvl:
                out = lvl + 0.05 * (lvl - ref) + HALF
                break
        if out is None:
            ex = [x for x in b if x[0] <= x_hm]
            out = ex[-1][2] + HALF
        pnl += (sale - out) * LOT
        fills += [(sale, LOT, "sell"), (out, LOT, "buy")]
    return pnl - kite_nfo_charges(fills)["total"]


def st(xs):
    t = mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 1 and pstdev(xs) else 0
    peak = cur = dd = 0.0
    for x in xs:
        cur += x
        peak = max(peak, cur)
        dd = min(dd, cur - peak)
    return mean(xs), t, sum(1 for x in xs if x > 0) / len(xs), min(xs), dd


def main():
    days = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else build()
    print(f"non-expiry days with data: {len(days)} ({min(days)} .. {max(days)})\n")
    rows = []
    for E in ("09:45", "10:15", "11:00", "12:00"):
        for hold in (60, 120, None):
            for stop in (0.25, 0.5, None):
                res = {d: trade(days[d], E, hold, stop) for d in sorted(days)}
                ok = {d: v for d, v in res.items() if v is not None}
                s1 = [v for d, v in ok.items() if SEARCH[0] <= d <= SEARCH[1]]
                s2 = [v for d, v in ok.items() if TEST[0] <= d <= TEST[1]]
                rows.append(((E, hold, stop), st(s1), st(s2), len(s1), len(s2), len(res) - len(ok)))
    rows.sort(key=lambda r: -r[1][1])
    print("Ranked by SEARCH t (Aug 2023 - Dec 2024); TEST Jan 2025 - Jul 2026 shown once. Per day, 1 lot (65):")
    for (E, hold, stop), a, b, n1, n2, sk in rows:
        ok = a[1] >= 2.5 and b[0] > 0 and b[1] >= 2
        print(f"  {'PASS' if ok else '    '} sell {E} hold {str(hold or 'to 15:10'):9} stop {('+' + format(stop, '.0%')) if stop else 'none':5} | "
              f"SEARCH n {n1:3d} avg ₹{a[0]:+5,.0f} t {a[1]:+4.1f} won {a[2]:.0%} worst ₹{a[3]:+7,.0f} | "
              f"TEST n {n2:3d} avg ₹{b[0]:+5,.0f} t {b[1]:+4.1f} won {b[2]:.0%} worst ₹{b[3]:+7,.0f} dd ₹{b[4]:+8,.0f} | skipped {sk}")


if __name__ == "__main__":
    main()
