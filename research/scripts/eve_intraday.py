#!/usr/bin/env python3
"""Eve-close strangle on REAL 1-minute option prices (HF thetrademarkk/india-index-options-1m, verified against
exchange daily highs / lows 3 Dec 2026). SENSEX Aug 2023 - Jul 2026, NIFTY Aug 2023 - Jul 2026.

Rule (the live paper book): at 15:25 on the session before expiry, sell the CE / PE nearest S*(1 +- DIST) (S = index at
15:25) at the last traded price at or before 15:25 (15:00 earliest) - 1 pt. Stop: a leg's 1-minute high >= (1 + STOP) x
its sale reference price -> bought back at the stop level + 5% of the stop distance + 1 pt; if the first bar of the
expiry day OPENS above the level (an overnight gap), at that open + 1 pt. Else bought back at the last trade at or
before 15:14 on expiry day + 1 pt. Kite charges. Weeks with a leg that has no trade at the entry or no price at the
exit are counted and left out."""
import glob
import math
import sys
from collections import defaultdict
from statistics import mean, pstdev

import pyarrow.parquet as pq

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

H = "/Users/babunalluri/MyWork/atlas_lite/data/hf_options"


def load_index(sym):
    t = pq.read_table(f"{H}/index_{sym}.parquet", columns=["timestamp", "close", "open"]).to_pylist()
    by = defaultdict(dict)
    for r in t:
        ts = str(r["timestamp"])
        by[ts[:10]][ts[11:16]] = r["close"]
    return by


_CACHE = {}


def load_two_days(path):
    """Only the last two trading days of an expiry file (eve + expiry day), read once."""
    if path in _CACHE:
        return _CACHE[path]
    tb = pq.read_table(path, columns=["timestamp", "open", "high", "low", "close", "strike", "option_type", "trading_day"])
    tdays = sorted({str(x)[:10] for x in tb.column("trading_day").to_pylist()})
    keep = set(tdays[-2:])
    import pyarrow as pa
    import pyarrow.compute as pc
    mask = pc.is_in(tb.column("trading_day"), value_set=pa.array(sorted(keep)))  # trading_day is a YYYY-MM-DD string
    t = tb.filter(mask).to_pylist()
    _CACHE[path] = (t, tdays)
    return _CACHE[path]


def trade(path, idx, dist, stop, lot):
    exp = path.rsplit("_", 1)[1][:10]
    t, days = load_two_days(path)
    if exp not in days:
        return None, "no expiry-day bars"
    i = days.index(exp)
    if i == 0:
        return None, "no eve"
    eve = days[i - 1]
    ix = idx.get(eve, {})
    sp = [ix[h] for h in sorted(ix) if "15:00" <= h <= "15:25"]
    if not sp:
        return None, "no index at 15:25"
    S = sp[-1]
    bars = defaultdict(list)
    for r in t:
        d = str(r["trading_day"])[:10]
        if d in (eve, exp):
            bars[(int(r["strike"]), r["option_type"])].append((d, str(r["timestamp"])[11:16], r["open"], r["high"],
                                                                r["close"]))
    pnl, fills = 0.0, []
    for typ, tgt in (("CE", S * (1 + dist)), ("PE", S * (1 - dist))):
        ks = sorted({k for (k, ot) in bars if ot == typ})
        if not ks:
            return None, "no strikes"
        k = min(ks, key=lambda x: abs(x - tgt))
        b = sorted(bars[(k, typ)])
        ent = [x for x in b if x[0] == eve and "15:00" <= x[1] <= "15:25"]
        if not ent:
            return None, "no entry trade"
        ref = ent[-1][4]
        sale = max(0.05, ref - 1)
        lvl = ref * (1 + stop) if stop else None
        out = None
        later = [x for x in b if (x[0] == eve and x[1] > ent[-1][1]) or (x[0] == exp and x[1] <= "15:14")]
        first_exp = True
        for d, hm, o, h, c in later:
            if lvl is not None:
                if d == exp and first_exp and o >= lvl:
                    out = o + 1
                    break
                if h >= lvl:
                    out = lvl + 0.05 * (lvl - ref) + 1
                    break
            if d == exp:
                first_exp = False
        if out is None:
            ex = [x for x in b if x[0] == exp and x[1] <= "15:14"]
            if not ex:
                # no expiry-day trade: price at intrinsic from the index at 15:14
                ie = idx.get(exp, {})
                s1 = [ie[h] for h in sorted(ie) if h <= "15:14"]
                if not s1:
                    return None, "no exit price"
                px = max(0.05, (s1[-1] - k) if typ == "CE" else (k - s1[-1]))
            else:
                px = ex[-1][4]
            out = px + 1
        pnl += (sale - out) * lot
        fills += [(sale, lot, "sell"), (out, lot, "buy")]
    return pnl - kite_nfo_charges(fills)["total"], "ok"


def run(sym, lot, dist, stop):
    idx = load_index(sym)
    res, why = {}, defaultdict(int)
    for p in sorted(glob.glob(f"{H}/options_{sym}_*.parquet")):
        v, w = trade(p, idx, dist, stop, lot)
        why[w] += 1
        if v is not None:
            res[p.rsplit("_", 1)[1][:10]] = v
    return res, dict(why)


def summ(res):
    xs = list(res.values())
    t = mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 1 and pstdev(xs) else 0
    peak = cur = dd = 0.0
    for e in sorted(res):
        cur += res[e]
        peak = max(peak, cur)
        dd = min(dd, cur - peak)
    by = defaultdict(float)
    for e, v in res.items():
        by[e[:4]] += v
    return (f"weeks {len(xs):3d} avg ₹{mean(xs):6,.0f} t {t:4.1f} won {sum(1 for x in xs if x > 0) / len(xs):.0%} "
            f"worst ₹{min(xs):8,.0f} dd ₹{dd:8,.0f} | " + " ".join(f"{y} ₹{v:,.0f}" for y, v in sorted(by.items())))


if __name__ == "__main__":
    for sym, lot in (("SENSEX", 20), ("NIFTY", 65)):
        print(f"== {sym} (real 1-min option prices)")
        for dist, stop in ((0.005, 0.5), (0.005, None), (0.0, 0.5), (0.01, 0.5), (0.005, 1.0)):
            res, why = run(sym, lot, dist, stop)
            print(f"  ±{dist:.1%} stop {('+' + format(stop, '.0%')) if stop else 'none':5} | {summ(res)} | skipped {sum(v for k, v in why.items() if k != 'ok')} {({k: v for k, v in why.items() if k != 'ok'})}")
