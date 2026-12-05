#!/usr/bin/env python3
"""Darvas box breakout + Supertrend(10, 3) exit on NIFTY (scratchpad only, no book, no deploy).

FROZEN before any run (3 Dec 2026, operator's screenshot). NIFTY 1-min Apr 2019 - Nov 2026, resampled to 5 / 15 min
(bars anchored 09:15), boxes built within each day.
BOX: a bar's high not exceeded by the next 3 bars = box top; then, from the bar after the top, the lowest low not
  undercut by the next 3 bars = box bottom; box complete when both exist. A new higher high before completion restarts.
ENTRY (bar closes 09:30-14:30, one position at a time): close > top -> long (CE / long future); close < bottom -> short
  (PE / short future); in at the next 1-min open. After a trade (or a break), a new box is built from scratch.
EXIT: the first bar close on the wrong side of Supertrend(10, 3) (Wilder ATR, hl2 bands, standard final-band rules),
  out at the next 1-min open; or 15:10.
SCORE: (a) NIFTY futures, 1 lot, today's Kite futures costs + 1 pt slip a side (scratchpad/williams_fut.py net());
  (b) ATM option rough: 0.5 x pts x 65 - Rs 130 - Rs 1.5 a minute held (as squeeze_momentum.py / ut_bot.py).
PASS: futures net > 0 and t >= 2 in BOTH 2019-22 and 2023-26.
"""
import importlib.util
import math
from statistics import mean, pstdev
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


sm = _load("squeeze_momentum")
wf = _load("williams_fut")


def supertrend(bars, period=10, mult=3.0):
    n = len(bars)
    tr = [bars[0][3] - bars[0][4]] + [max(bars[i][3], bars[i - 1][5]) - min(bars[i][4], bars[i - 1][5]) for i in range(1, n)]
    atr = [None] * n
    atr[period - 1] = sum(tr[:period]) / period
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    fu, fl, st, up = [None] * n, [None] * n, [None] * n, [True] * n
    for i in range(period - 1, n):
        hl2 = (bars[i][3] + bars[i][4]) / 2
        bu, bl = hl2 + mult * atr[i], hl2 - mult * atr[i]
        if i == period - 1:
            fu[i], fl[i], up[i] = bu, bl, True
        else:
            fu[i] = bu if (bu < fu[i - 1] or bars[i - 1][5] > fu[i - 1]) else fu[i - 1]
            fl[i] = bl if (bl > fl[i - 1] or bars[i - 1][5] < fl[i - 1]) else fl[i - 1]
            if up[i - 1]:
                up[i] = not (bars[i][5] < fl[i])
            else:
                up[i] = bars[i][5] > fu[i]
        st[i] = fl[i] if up[i] else fu[i]
    return st, up


def run(m1, tf):
    bars = sm.resample(m1, tf)
    st, up = supertrend(bars)
    trades = []
    i, n = 11, len(bars)
    top = bot = None
    top_i = None
    day = None
    while i < n:
        d, hm = bars[i][0], bars[i][1]
        if d != day:
            day, top, bot, top_i = d, None, None, None
        # build the box
        if top is None:
            if i + 3 < n and all(bars[j][0] == d for j in range(i, i + 4)) and \
                    all(bars[j][3] <= bars[i][3] for j in range(i + 1, i + 4)):
                top, top_i = bars[i][3], i
            i += 1
            continue
        if bot is None:
            if bars[i][3] > top:  # new higher high: restart
                top = None
                continue
            k = i
            if k + 3 < n and all(bars[j][0] == d for j in range(k, k + 4)) and \
                    all(bars[j][4] >= bars[k][4] for j in range(k + 1, k + 4)):
                bot = bars[k][4]
            i += 1
            continue
        # box complete: wait for a break
        c = bars[i][5]
        side = 1 if c > top else (-1 if c < bot else 0)
        if not side or not ("09:30" <= hm <= "14:30"):
            if side:
                top = bot = None
            i += 1
            continue
        j_in = bars[i][6]
        if j_in >= len(m1) or m1[j_in][0] != d:
            break
        px_in, t_in = m1[j_in][2], m1[j_in][1]
        j_out = None
        k = i + 1
        while k < n and bars[k][0] == d and bars[k][1] < "15:10":
            if st[k] is not None and ((side > 0 and not up[k]) or (side < 0 and up[k])):
                j_out = bars[k][6]
                break
            k += 1
        if j_out is None or j_out >= len(m1) or m1[j_out][0] != d or m1[j_out][1] > "15:10":
            j_out = next(x for x in range(j_in, len(m1)) if m1[x][0] != d or m1[x][1] >= "15:10")
            if m1[j_out][0] != d:
                j_out -= 1
        px_out = m1[j_out][2]
        pts = (px_out - px_in) * side
        held = sm.mins(m1[j_out][1]) - sm.mins(t_in)
        trades.append({"d": d, "pts": pts, "fut": wf.net(px_in, px_out, side), "opt": 0.5 * pts * 65 - 130 - 1.5 * held,
                       "held": held})
        top = bot = None
        while i < n and (bars[i][0] < d or (bars[i][0] == d and bars[i][6] <= j_out)):
            i += 1
    return trades


def tstat(xs):
    return mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 1 and pstdev(xs) else 0.0


def main():
    m1 = sm.load_1m()
    for tf in (5, 15):
        tr = run(m1, tf)
        out = {}
        for h, sel in (("2019-22", lambda d: d < "2023"), ("2023-26", lambda d: d >= "2023")):
            x = [t for t in tr if sel(t["d"])]
            f = [t["fut"] for t in x]
            out[h] = (len(x), mean(t["pts"] for t in x), mean(f), tstat(f), mean(t["opt"] for t in x),
                      sum(1 for t in x if t["pts"] > 0) / len(x), mean(t["held"] for t in x))
        ok = all(o[2] > 0 and o[3] >= 2 for o in out.values())
        print(f"{'PASS' if ok else 'FAIL'} {tf:2d}-min: " + " | ".join(
            f"{h}: n {o[0]:4d} gross {o[1]:+5.1f} pts won {o[5]:.0%} held {o[6]:3.0f} min | futures net ₹{o[2]:+5,.0f} t {o[3]:+4.1f}"
            f" | ATM option ~₹{o[4]:+5,.0f}" for h, o in out.items()))


if __name__ == "__main__":
    main()
