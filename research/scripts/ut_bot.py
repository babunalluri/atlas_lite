#!/usr/bin/env python3
"""UT Bot (ATR trailing stop) on NIFTY, classic and with risk management (scratchpad only, no book, no deploy).

FROZEN before any run (2 Dec 2026 night, operator's screenshot "UT Bot Strategy with Risk Management [TradeIQ]"; its
exact inputs are not visible, so the common UT Bot defaults are used and stated here).
UT BOT (the public Pine): nLoss = KEY * ATR(PERIOD) (Wilder ATR); trailing stop
  if close > stop[1] and close[1] > stop[1]: stop = max(stop[1], close - nLoss)
  elif close < stop[1] and close[1] < stop[1]: stop = min(stop[1], close + nLoss)
  elif close > stop[1]: stop = close - nLoss  else: stop = close + nLoss
  BUY when close crosses above the stop; SELL when it crosses below. One continuous bar series across days.
PRIMARY: KEY 1, PERIOD 10. Context only: KEY 2, PERIOD 10.
TRADES (bar closes 09:30-14:30 only, entry at the next 1-min open, long = CE side, short = PE side, intraday only):
  A classic: hold until the opposite signal's bar close (exit at the next 1-min open), or 15:10.
  B risk management: stop = lowest low (long) / highest high (short) of the last 10 bars incl. the signal bar;
    target = entry + 1.5 x risk; checked on every 1-min bar (stop first if both touch), filled at the level; or 15:10.
TIMEFRAMES: 5, 15, 30 min. SCORE as in squeeze_momentum.py: PASS = avg >= 10 NIFTY pts and t >= 3 in both
  2019-22 and 2023-26; rough option P&L per trade = 0.5 * pts * 65 - Rs 130 - Rs 1.5 a minute held (scale only).
"""

from __future__ import annotations

import importlib.util
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("sm", HERE / "squeeze_momentum.py")
sm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sm)  # type: ignore[union-attr]


def ut_stop(bars, key: float, period: int):
    cl = [b[5] for b in bars]
    tr = [bars[0][3] - bars[0][4]] + [max(bars[i][3], cl[i - 1]) - min(bars[i][4], cl[i - 1]) for i in range(1, len(bars))]
    atr = [None] * len(bars)
    atr[period - 1] = sum(tr[:period]) / period
    for i in range(period, len(bars)):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    stop = [None] * len(bars)
    stop[period - 1] = cl[period - 1]
    sig = [0] * len(bars)
    for i in range(period, len(bars)):
        n, p = key * atr[i], stop[i - 1]
        if cl[i] > p and cl[i - 1] > p:
            stop[i] = max(p, cl[i] - n)
        elif cl[i] < p and cl[i - 1] < p:
            stop[i] = min(p, cl[i] + n)
        elif cl[i] > p:
            stop[i] = cl[i] - n
        else:
            stop[i] = cl[i] + n
        if cl[i - 1] <= p and cl[i] > stop[i]:
            sig[i] = 1
        elif cl[i - 1] >= p and cl[i] < stop[i]:
            sig[i] = -1
    return sig


def eod_index(m1, j: int, d: str) -> int:
    x = j
    while x < len(m1) and m1[x][0] == d and m1[x][1] < "15:10":
        x += 1
    return x if x < len(m1) and m1[x][0] == d else x - 1


def run(m1, tf: int, key: float, mode: str):
    bars = sm.resample(m1, tf)
    sig = ut_stop(bars, key, 10)
    trades, i = [], 20
    while i < len(bars):
        d, hm, s = bars[i][0], bars[i][1], sig[i]
        if not s or not ("09:30" <= hm <= "14:30"):
            i += 1
            continue
        j_in = bars[i][6]
        if j_in >= len(m1) or m1[j_in][0] != d:
            i += 1
            continue
        px_in, j_end = m1[j_in][2], eod_index(m1, j_in, d)
        px_out, j_out = None, None
        if mode == "A":
            k = i + 1
            while k < len(bars) and bars[k][0] == d and bars[k][6] <= j_end:
                if sig[k] == -s:
                    j_out = bars[k][6]
                    break
                k += 1
            if j_out is None or j_out > j_end:
                j_out = j_end
            px_out = m1[j_out][2]
        else:
            w = bars[max(0, i - 9): i + 1]
            sl = min(b[4] for b in w) if s == 1 else max(b[3] for b in w)
            risk = (px_in - sl) * s
            if risk <= 0:
                i += 1
                continue
            tp = px_in + 1.5 * risk * s
            for x in range(j_in, j_end + 1):
                _, _, o, h, l, c = m1[x]
                hit_sl = l <= sl if s == 1 else h >= sl
                hit_tp = h >= tp if s == 1 else l <= tp
                if hit_sl:
                    px_out, j_out = (o if (o - sl) * s < 0 else sl), x  # a gap through the stop fills at the open
                    break
                if hit_tp:
                    px_out, j_out = tp, x
                    break
            if px_out is None:
                j_out, px_out = j_end, m1[j_end][2]
        pts = (px_out - px_in) * s
        held = sm.mins(m1[j_out][1]) - sm.mins(m1[j_in][1])
        trades.append({"d": d, "pts": pts, "held": held, "opt": 0.5 * pts * 65 - 130 - 1.5 * held})
        while i < len(bars) and (bars[i][0] < d or (bars[i][0] == d and bars[i][6] <= j_out)):
            i += 1
    return trades


def main() -> None:
    m1 = sm.load_1m()
    for key, label in ((1.0, "PRIMARY key 1"), (2.0, "context key 2")):
        for mode, mname in (("A", "classic (reverse on opposite signal)"), ("B", "risk mgmt (swing SL, 1.5R target)")):
            print(f"\n{label} · {mname}")
            for tf in (5, 15, 30):
                tr = run(m1, tf, key, mode)
                res = {}
                for h, sel in (("2019-22", lambda d: d < "2023"), ("2023-26", lambda d: d >= "2023")):
                    xs = [t["pts"] for t in tr if sel(t["d"])]
                    op = [t["opt"] for t in tr if sel(t["d"])]
                    res[h] = (len(xs), mean(xs), sm.tstat(xs), sum(1 for x in xs if x > 0) / len(xs), mean(op),
                              mean(t["held"] for t in tr if sel(t["d"])))
                ok = all(r[1] >= 10 and r[2] >= 3 for r in res.values())
                tag = ("PASS" if ok else "FAIL") if key == 1.0 else "    "
                print(f"  {tag} {tf:2d}-min: " + " | ".join(
                    f"{h}: n {r[0]:5d} avg {r[1]:+6.1f} pts t {r[2]:+5.1f} hit {r[3]:.0%} held {r[5]:4.0f} min "
                    f"~option ₹{r[4]:+5.0f}" for h, r in res.items()))
                if key == 1.0:
                    by = defaultdict(list)
                    for t in tr:
                        by[t["d"][:4]].append(t["pts"])
                    print("          by year: " + "  ".join(f"{y} {mean(v):+.1f}" for y, v in sorted(by.items())))


if __name__ == "__main__":
    sys.exit(main())
