#!/usr/bin/env python3
"""Supertrend CE-only, round 2 of exits (operator 4 Dec 2026: "change exit rules and test"). Real 1-min option prices.

FROZEN before running. Same entries as st_ce_exits.py (Supertrend(10, 3) 1-min UP flip -> ATM CE at the next minute's
open + 0.5, entries until 15:00, one at a time, after an exit wait for a fresh UP flip). Exits now from NIFTY's chart,
checked on each closed 1-min NIFTY candle; the CE is sold at that minute's close - 0.5 (option stops on 1-min lows).
Unless a rule says otherwise the DOWN flip and 15:10 still close the trade.
 A NIFTY points: stop 10 / 15 / 20 below the entry candle's close x target +20 / +30 / +40 / none        (12)
 B ATR(14, 1-min) at entry: stop 1.0 / 1.5 ATR x target 2 / 3 ATR / none                                 (6)
 C structure: close below the entry candle's low; below EMA 9; below EMA 21; below the day's average close
   (VWAP stand-in); two red candles in a row                                                               (5)
 D breakeven: option +10% -> stop at the buy price; same + trail from +20% keeping half                    (2)
 E hold to 15:10 ignoring the DOWN flip: no stop; option stop -15%                                         (2)
PASS: SEARCH (Aug 2023 - Dec 2024) t >= 2.5 and TEST (Jan 2025 - Jul 2026) avg > 0, t >= 2 (per day). Ranked on SEARCH.
"""
import sys

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HALF, HM, LOT, SEARCH, TEST, fmt, load, mins, stats, strike_for  # noqa: E402
from st_ce_exits import SIDE, entries_and_flips, mirror  # noqa: E402

from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402


def ema(vals, n):
    k, out, e = 2 / (n + 1), [], None
    for v in vals:
        e = v if e is None else e + k * (v - e)
        out.append(e)
    return out


def prep(day):
    day = mirror(day)  # PE: rules run on the upside-down series, so 'stop below' = NIFTY rising, etc.
    hms = sorted(day["idx"])
    o = [day["idx"][h][0] for h in hms]; hi = [day["idx"][h][1] for h in hms]
    lo = [day["idx"][h][2] for h in hms]; c = [day["idx"][h][3] for h in hms]
    tr = [hi[0] - lo[0]] + [max(hi[i] - lo[i], abs(hi[i] - c[i - 1]), abs(lo[i] - c[i - 1])) for i in range(1, len(c))]
    atr = [sum(tr[max(0, i - 13): i + 1]) / len(tr[max(0, i - 13): i + 1]) for i in range(len(tr))]
    avg = [sum(c[: i + 1]) / (i + 1) for i in range(len(c))]
    return {"hms": hms, "pos": {h: i for i, h in enumerate(hms)}, "o": o, "h": hi, "l": lo, "c": c, "atr": atr,
            "e9": ema(c, 9), "e21": ema(c, 21), "avg": avg}


def opt(leg, hm, f, back=3):
    m = mins(hm)
    for k in range(back + 1):
        x = leg.get(HM[m - k])
        if x:
            return float(x[f])
    return None


def one_trade(day, P, m_in, flip_out, rule):
    """Buy ATM CE at minute m_in's open; walk closed NIFTY candles; return rupees or None."""
    ci = P["pos"].get(HM[m_in - 1])
    if ci is None:
        return None
    c0 = P["c"][ci]
    K = strike_for(day, c0 if SIDE == "CE" else -c0, SIDE, 0)
    leg = day["opt"].get((K, SIDE))
    if not leg:
        return None
    o = opt(leg, HM[m_in], 0, 0) or opt(leg, HM[m_in], 3, 2)
    if not o or o <= 1:
        return None
    buy = o + HALF
    kind = rule[0]
    end = mins("15:10") if kind == "E" else min(flip_out, mins("15:10"))
    out = None
    peak = buy
    reds = 0
    for m in range(m_in, end + 1):
        x = leg.get(HM[m])
        if x:
            ohi, olo = float(x[1]), float(x[2])
            stop_px = None
            if kind == "E" and rule[1]:
                stop_px = buy * (1 - rule[1])
            if kind == "D" and peak >= buy * 1.10:
                stop_px = buy
                if rule[1] and peak >= buy * 1.20:
                    stop_px = max(stop_px, buy + (peak - buy) * 0.5)
            if stop_px is not None and m > m_in and olo <= stop_px:
                out = stop_px - HALF - 0.05 * max(0.0, buy - stop_px)
                break
            peak = max(peak, ohi)
        i = P["pos"].get(HM[m])
        if i is None or m == m_in:
            continue
        c = P["c"][i]
        hit = False
        if kind == "A":
            s, t = rule[1], rule[2]
            hit = c <= c0 - s or (t is not None and c >= c0 + t)
        elif kind == "B":
            a = P["atr"][ci]
            hit = c <= c0 - rule[1] * a or (rule[2] is not None and c >= c0 + rule[2] * a)
        elif kind == "C":
            r = rule[1]
            if r == "entry_low":
                hit = c < P["l"][ci]
            elif r == "ema9":
                hit = c < P["e9"][i]
            elif r == "ema21":
                hit = c < P["e21"][i]
            elif r == "avg":
                hit = c < P["avg"][i]
            elif r == "2red":
                reds = reds + 1 if c < P["o"][i] else 0
                hit = reds >= 2
        if hit:
            px = opt(leg, HM[m], 3)
            if px is not None:
                out = px - HALF
                break
    if out is None:
        px = opt(leg, HM[end], 3, 10)
        if px is None:
            return None
        out = px - HALF
    out = max(0.05, out)
    return (out - buy) * LOT - kite_nfo_charges([(buy, LOT, "buy"), (out, LOT, "sell")])["total"]


RULES = ([("A", s, t) for s in (10, 15, 20) for t in (20, 30, 40, None)]
         + [("B", s, t) for s in (1.0, 1.5) for t in (2, 3, None)]
         + [("C", r) for r in ("entry_low", "ema9", "ema21", "avg", "2red")]
         + [("D", False), ("D", True), ("E", None), ("E", 0.15)])


def label(r):
    k = r[0]
    if k == "A":
        return f"NIFTY stop -{r[1]} pts, target {('+' + str(r[2])) if r[2] else 'none'}"
    if k == "B":
        return f"ATR stop {r[1]}x, target {(str(r[2]) + 'x') if r[2] else 'none'}"
    if k == "C":
        return {"entry_low": "close below entry candle low", "ema9": "close below EMA 9", "ema21": "close below EMA 21",
                "avg": "close below day's average", "2red": "two red candles"}[r[1]]
    if k == "D":
        return "breakeven at +10%" + (" + trail from +20%" if r[1] else "")
    return "hold to 15:10" + (", option stop -15%" if r[1] else ", no stop")


def main():
    days = load()
    P = {d: prep(days[d]) for d in days}
    EV = {d: entries_and_flips(days[d]) for d in days}
    rows = []
    for rule in RULES:
        res = {}
        for d, day in days.items():
            total, busy = 0.0, -1
            ev = EV[d]
            for k, (m, kind, _) in enumerate(ev):
                if kind != "UP" or m > mins("15:00") or m < busy:
                    continue
                nd = next((x[0] for x in ev[k + 1:] if x[1] == "DOWN"), mins("15:10"))
                r = one_trade(day, P[d], m, nd, rule)
                if r is not None:
                    total += r
                busy = nd if rule[0] != "E" else mins("15:11")
            res[d] = total
        s1 = [v for d, v in res.items() if SEARCH[0] <= d <= SEARCH[1]]
        s2 = [v for d, v in res.items() if TEST[0] <= d <= TEST[1]]
        rows.append((rule, stats(s1), stats(s2), len(s1), len(s2)))
    rows.sort(key=lambda r: -r[1][0])
    print(f"SIDE {SIDE}")
    for rule, a, b, n1, n2 in rows:
        ok = a[1] >= 2.5 and b[0] > 0 and b[1] >= 2
        print(f" {'PASS' if ok else '    '} {label(rule):38} | SEARCH avg ₹{a[0]:+5,.0f}/day t {a[1]:+4.1f} | TEST avg ₹{b[0]:+5,.0f}/day t {b[1]:+4.1f} won {b[2]:.0%} worst ₹{b[4]:+7,.0f}")
    print(f"positive SEARCH {sum(1 for r in rows if r[1][0] > 0)}, TEST {sum(1 for r in rows if r[2][0] > 0)}, both "
          f"{sum(1 for r in rows if r[1][0] > 0 and r[2][0] > 0)}, PASS {sum(1 for r in rows if r[1][1] >= 2.5 and r[2][0] > 0 and r[2][1] >= 2)} of {len(rows)}")


if __name__ == "__main__":
    main()
