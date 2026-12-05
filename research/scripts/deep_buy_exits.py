#!/usr/bin/env python3
"""Deep research 2, phase 3 — exits for the size-model straddle buy (NIFTY, non-expiry, one trade a day: the first slot
whose R is in the SEARCH top 10%, rows from deep_buy_size.py RICH=1).

FROZEN before running. Buy the ATM CE + PE at T's open + 0.5 each. Each minute value the straddle at both legs' closes
(sale value = closes - 0.5 each). Exit at the first of:
  target: value >= (1 + X) x cost, X {+30%, +50%, +100%, none}
  stop:   value <= (1 - Y) x cost, Y {25%, 40%, none}
  trail:  after value reached +30%, sell when it falls to cost + half the best gain {on, off}
  time:   15:10, or 120 min after the buy
  (fills at that minute's closes - 0.5; the 1-min high / low are not used for the straddle, it has two legs)
Kite charges on all four fills, 1 lot. Grid 4 x 3 x 2 x 2 = 48. Pick on SEARCH (Aug 2023 - Dec 2024);
PASS: SEARCH and TEST both above 'hold to 15:10' and TEST t >= 2.
"""
import itertools
import json
import sys

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HALF, HM, LOT, fmt, load, mins, stats  # noqa: E402

from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402


def px(leg, m, f=3, back=5):
    for k in range(back + 1):
        x = leg.get(HM[m - k])
        if x:
            return float(x[f])
    return None


def run(day, K, T, tgt, stop, trail, tmax):
    ce, pe = day["opt"].get((K, "CE")), day["opt"].get((K, "PE"))
    if not ce or not pe:
        return None
    m0 = mins(T)
    oc, op = px(ce, m0, 0, 0) or px(ce, m0, 3, 2), px(pe, m0, 0, 0) or px(pe, m0, 3, 2)
    if not oc or not op:
        return None
    bc, bp = oc + HALF, op + HALF
    cost = bc + bp
    end = min(mins("15:10"), m0 + tmax) if tmax else mins("15:10")
    best, out = 0.0, None
    for m in range(m0 + 1, end + 1):
        c, p = px(ce, m), px(pe, m)
        if c is None or p is None:
            continue
        val = (c - HALF) + (p - HALF)
        gain = val - cost
        best = max(best, gain)
        if (tgt and val >= cost * (1 + tgt)) or (stop and val <= cost * (1 - stop)) or \
                (trail and best >= 0.3 * cost and gain <= best * 0.5) or m == end:
            out = (max(0.05, c - HALF), max(0.05, p - HALF))
            break
    if out is None:
        return None
    ch = kite_nfo_charges([(bc, LOT, "buy"), (bp, LOT, "buy"), (out[0], LOT, "sell"), (out[1], LOT, "sell")])["total"]
    return (out[0] + out[1] - cost) * LOT - ch


def main():
    rows = [r for r in json.load(open("/Users/babunalluri/MyWork/atlas_lite/research/scripts/deep_buy_size_rows_rich.json")) if not r["exp"]]
    srch = sorted(r["R"] for r in rows if r["d"] <= "2024-12-31")
    cut = srch[int(len(srch) * 0.9)]
    first = {}
    for r in sorted(rows, key=lambda r: (r["d"], r["T"])):
        if r["R"] >= cut and r["d"] not in first:
            first[r["d"]] = r
    days = load()
    res = []
    for tgt, stop, trail, tmax in itertools.product((0.3, 0.5, 1.0, None), (0.25, 0.4, None), (True, False), (None, 120)):
        out = {}
        for d, r in first.items():
            K = None
            idx = days[d]["idx"]
            prev = HM[mins(r["T"]) - 1]
            if prev in idx:
                K = round(idx[prev][3] / 50) * 50
            v = run(days[d], K, r["T"], tgt, stop, trail, tmax) if K else None
            if v is not None:
                out[d] = v
        s1 = [v for d, v in out.items() if d <= "2024-12-31"]
        s2 = [v for d, v in out.items() if d >= "2025"]
        allv = sorted(out.values())
        res.append(((tgt, stop, trail, tmax), stats(s1), stats(s2), len(s1), len(s2), sum(allv), sum(allv[:-3])))
    base = next(x for x in res if x[0] == (None, None, False, None))
    print(f"hold to 15:10: SEARCH {fmt(base[1], base[3])} | TEST {fmt(base[2], base[4])} | total ₹{base[5]:+,.0f}, without best 3 ₹{base[6]:+,.0f}")
    res.sort(key=lambda x: -x[1][0])
    print("\nTop 15 by SEARCH avg (TEST shown once):")
    for (tgt, stop, trail, tmax), a, b, n1, n2, tot, wo in res[:15]:
        ok = a[0] > base[1][0] and b[0] > base[2][0] and b[1] >= 2
        print(f" {'PASS' if ok else '    '} target {('+' + format(tgt, '.0%')) if tgt else 'none':5} stop {('-' + format(stop, '.0%')) if stop else 'none':5} "
              f"trail {'on ' if trail else 'off'} time {str(tmax) + 'm' if tmax else '15:10':5} | SEARCH {fmt(a, n1)} | TEST {fmt(b, n2)} | "
              f"total ₹{tot:+,.0f} w/o best 3 ₹{wo:+,.0f}")
    print(f"\nbeat hold-to-close in BOTH periods: {sum(1 for x in res if x[1][0] > base[1][0] and x[2][0] > base[2][0])} of {len(res)}")


if __name__ == "__main__":
    main()
