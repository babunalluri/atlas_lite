#!/usr/bin/env python3
"""Operator's 'buying scalper setup' (3 Dec 2026 screenshots) on REAL 1-minute NIFTY option prices (HF minute data,
Aug 2023 - Jul 2026), signals from NIFTY 1-minute index bars.

Rules as given, with three data limits that all FAVOUR the setup:
- VWAP is not available (the index has no volume): location = pullback to EMA9 only.
- Volume confirm uses the ATM option's own 1-min volume (>= 1.2x its prior 10-bar average).
- No bid / ask history: the 'spread <= Rs 1.5' check is assumed passed; buy at last + 0.5, sell at last - 0.5.
Entry (09:20-14:45, no daily cap (operator 3 Dec), one at a time): CE when EMA9 > EMA21 and bar i's low <= EMA9 and close > EMA9
  (rejection); bar i+1 closes above bar i's close with option volume confirm; skip if bar i+1's close is > 10 pts above
  bar i's low (no chase). PE mirrors it. Buy the ATM option (strike nearest NIFTY) at the open of bar i+2.
Exit per minute on the option's 1-min bars: stop -7 (after a +5 high, stop at +1), target +10, time stop 3 minutes
  (sold at the 3rd minute's close). If stop and target fall in the same minute, the stop is assumed. Kite charges, 65.
"""
import glob
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

H = Path("/Users/babunalluri/MyWork/atlas_lite/data/hf_options")
CACHE = H / "_nifty_days_full.pkl"
HM = [f"{m // 60:02d}:{m % 60:02d}" for m in range(1440)]
LOT, HALF = 65, 0.5
TARGET, STOP, TRAIL_AT, TRAIL_TO, TIME_STOP = 10.0, 7.0, 5.0, 1.0, 3


def build():
    idx = defaultdict(dict)
    t = pq.read_table(H / "index_NIFTY.parquet", columns=["timestamp", "high", "low", "close"])
    ns = pc.cast(pc.cast(t.column("timestamp"), pa.timestamp("ns", tz="UTC")), pa.int64())
    mm = pc.add(pc.divide(ns, 60_000_000_000), 330).to_pylist()
    dd = pc.divide(pc.add(ns, 19_800_000_000_000), 86_400_000_000_000).to_pylist()
    cols = t.to_pydict()
    import datetime as _dt
    for m, d, h, lo, c in zip(mm, dd, cols["high"], cols["low"], cols["close"]):
        day = (_dt.date(1970, 1, 1) + _dt.timedelta(days=d)).isoformat()
        idx[day][HM[m % 1440]] = (h, lo, c)
    files = sorted(glob.glob(str(H / "options_NIFTY_*.parquet")))
    exps = [f.rsplit("_", 1)[1][:10] for f in files]
    days = {}
    for f, e in zip(files, exps):
        prev = max([x for x in exps if x < e], default="0000")
        t = pq.read_table(f, columns=["timestamp", "open", "high", "low", "close", "volume", "strike", "option_type",
                                      "trading_day"])
        td = t.column("trading_day")
        t = t.filter(pc.and_(pc.greater(td, prev), pc.less_equal(td, e)))
        wk = [v[2] for d, m in idx.items() if prev < d <= e for v in m.values()]
        if wk:
            t = t.filter(pc.and_(pc.greater_equal(t.column("strike"), min(wk) - 300),
                                 pc.less_equal(t.column("strike"), max(wk) + 300)))
        ns = pc.cast(pc.cast(t.column("timestamp"), pa.timestamp("ns", tz="UTC")), pa.int64())
        mm = pc.add(pc.divide(ns, 60_000_000_000), 330).to_pylist()
        c = t.to_pydict()
        by = defaultdict(lambda: defaultdict(dict))
        for d, m, k, ot, o, h, lo, cl, v in zip(c["trading_day"], mm, c["strike"], c["option_type"], c["open"],
                                                c["high"], c["low"], c["close"], c["volume"]):
            by[d][(int(k), ot)][HM[m % 1440]] = (o, h, lo, cl, v or 0)
        for d, legs in by.items():
            if d in idx:
                days[d] = {"spot": idx[d], "opt": dict(legs)}
        print(f"  {e}: {len(by)} days", flush=True)
    CACHE.write_bytes(pickle.dumps(days))
    return days


def ema(vals, n):
    k, out, e = 2 / (n + 1), [], None
    for v in vals:
        e = v if e is None else e + k * (v - e)
        out.append(e)
    return out


def day_trades(day):
    sp = day["spot"]
    hms = sorted(sp)
    closes = [sp[h][2] for h in hms]
    e9, e21 = ema(closes, 9), ema(closes, 21)
    trades, busy_until, n = [], "", 0
    for i in range(21, len(hms) - 2):
        hm = hms[i]
        if not ("09:20" <= hm <= "14:45") or hm < busy_until:  # no daily cap (operator, 3 Dec)
            continue
        h, lo, c = sp[hm]
        side = None
        if e9[i] > e21[i] and lo <= e9[i] < c:
            side = 1
        elif e9[i] < e21[i] and h >= e9[i] > c:
            side = -1
        if side is None:
            continue
        h1, l1, c1 = sp[hms[i + 1]]
        if (c1 - c) * side <= 0:
            continue
        if (side > 0 and c1 - lo > 10) or (side < 0 and h - c1 > 10):
            continue  # no chase
        K = round(c1 / 50) * 50
        typ = "CE" if side > 0 else "PE"
        leg = day["opt"].get((K, typ))
        if not leg:
            continue
        prior = [leg[x][4] for x in hms[max(0, i - 9): i + 1] if x in leg]
        v1 = leg.get(hms[i + 1], (0, 0, 0, 0, 0))[4]
        if len(prior) < 5 or v1 < 1.2 * (sum(prior) / len(prior)):
            continue
        ent_hm = hms[i + 2]
        if ent_hm not in leg:
            continue
        buy = leg[ent_hm][0] + HALF
        stop, out, out_hm = buy - STOP, None, None
        mins = [x for x in hms[i + 2: i + 2 + TIME_STOP] if x in leg]
        for j, x in enumerate(mins):
            o, hh, ll, cc, _ = leg[x]
            if ll <= stop:
                out, out_hm = stop - HALF, x
                break
            if hh >= buy + TARGET:
                out, out_hm = buy + TARGET - HALF, x
                break
            if hh >= buy + TRAIL_AT:
                stop = max(stop, buy + TRAIL_TO)
            if j == len(mins) - 1:
                out, out_hm = cc - HALF, x
        if out is None:
            continue
        ch = kite_nfo_charges([(buy, LOT, "buy"), (max(0.05, out), LOT, "sell")])["total"]
        trades.append((out - buy) * LOT - ch)
        n += 1
        busy_until = out_hm
    return trades


def main():
    days = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else build()
    print(f"days {len(days)} ({min(days)} .. {max(days)})")
    per = defaultdict(list)
    daily = defaultdict(list)
    for d in sorted(days):
        tr = day_trades(days[d])
        per[d[:4]] += tr
        daily[d[:4]].append(sum(tr))
    allt = [x for v in per.values() for x in v]
    for y in sorted(per):
        xs = per[y]
        if xs:
            print(f"  {y}: trades {len(xs):4d} ({len(xs) / len(daily[y]):.1f}/day) won {sum(1 for x in xs if x > 0) / len(xs):.0%} "
                  f"avg ₹{mean(xs):+5,.0f}/trade | ₹{mean(daily[y]):+5,.0f}/day | total ₹{sum(xs):+9,.0f}")
    t = mean(allt) / (pstdev(allt) / math.sqrt(len(allt)))
    print(f"ALL: trades {len(allt)} won {sum(1 for x in allt if x > 0) / len(allt):.0%} avg ₹{mean(allt):+,.0f}/trade t {t:+.1f} "
          f"total ₹{sum(allt):+,.0f}")


if __name__ == "__main__":
    main()
