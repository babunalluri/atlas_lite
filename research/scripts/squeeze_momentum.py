#!/usr/bin/env python3
"""LazyBear Squeeze Momentum on NIFTY: buy the release in the momentum's direction (scratchpad only, no book, no deploy).

FROZEN before any run (2 Dec 2026 night, operator's screenshot of SQZMOM_LB 20 2 20 1.5).
INDICATOR (LazyBear's Pine, defaults): BB = SMA(close,20) +- 2 * stdev(close,20); KC = SMA(close,20) +- 1.5 * SMA(true
  range,20). Squeeze ON = BB inside KC; OFF = BB outside KC. Momentum val = linreg(close - avg(avg(highest(high,20),
  lowest(low,20)), SMA(close,20)), 20) (value of the regression line at the current bar). Computed on one continuous bar
  series across days (as on a TradingView chart).
SIGNAL: on a bar's close, squeeze OFF now and ON on the previous bar (the first gray cross after black). Long (CE) if
  val > 0 and rising; short (PE) if val < 0 and falling; else no trade. Signal bars closing 09:30-14:30 only, one
  position at a time.
TRADE: in at the next 1-min bar's open; out at the open of the 1-min bar after the first bar close where momentum fades
  (long: val < previous val; short: val > previous val) or flips sign, or at 15:10 at the latest.
TIMEFRAMES: 5, 15, 30 min (bars anchored at 09:15).
SCORE: NIFTY points per trade the trade's way. A bought ATM option needs ~10-15 pts to break even (spread, charges,
  decay; desk's figure). PASS (per timeframe): average >= 10 pts AND t >= 3 in BOTH 2019-22 and 2023-26.
  Also printed: rough option P&L per trade = 0.5 * pts * 65 - Rs 130 (1-pt spread + Kite charges) - decay (Rs 1.5 a
  minute held, ~ATM theta on a non-expiry day), for scale only.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
L, MULT_BB, MULT_KC = 20, 2.0, 1.5


def load_1m():
    bars = json.loads((ROOT / "data/kite_history/nifty_1m_long.json").read_text())["bars"]
    return [(b["t"][:10], b["t"][11:16], b["o"], b["h"], b["l"], b["c"]) for b in bars]


def mins(hm: str) -> int:
    return int(hm[:2]) * 60 + int(hm[3:])


def resample(m1, tf: int):
    """[(day, end_hm, o, h, l, c, idx_of_first_1m_after_bar)] ; bars anchored at 09:15."""
    out, cur = [], None
    for i, (d, hm, o, h, l, c) in enumerate(m1):
        k = (d, (mins(hm) - 555) // tf)
        if cur is None or cur[0] != k:
            if cur:
                out.append(cur[1])
            cur = [k, [d, hm, o, h, l, c, i + 1]]
        else:
            b = cur[1]
            b[1], b[3], b[4], b[5], b[6] = hm, max(b[3], h), min(b[4], l), c, i + 1
    out.append(cur[1])
    return out


def linreg_last(ys):
    n = len(ys)
    xm = (n - 1) / 2
    ym = sum(ys) / n
    sxy = sum((i - xm) * (y - ym) for i, y in enumerate(ys))
    sxx = sum((i - xm) ** 2 for i in range(n))
    slope = sxy / sxx
    return ym + slope * (n - 1 - xm)


def indicator(bars):
    cl = [b[5] for b in bars]
    tr = [bars[0][3] - bars[0][4]] + [max(bars[i][3], cl[i - 1]) - min(bars[i][4], cl[i - 1]) for i in range(1, len(bars))]
    sqz_on, sqz_off, val = [None] * len(bars), [None] * len(bars), [None] * len(bars)
    delta = [None] * len(bars)
    for i in range(L - 1, len(bars)):
        w = cl[i - L + 1: i + 1]
        basis, dev = sum(w) / L, MULT_BB * pstdev(w)
        rma = sum(tr[i - L + 1: i + 1]) / L
        ubb, lbb, ukc, lkc = basis + dev, basis - dev, basis + MULT_KC * rma, basis - MULT_KC * rma
        sqz_on[i] = lbb > lkc and ubb < ukc
        sqz_off[i] = lbb < lkc and ubb > ukc
        hh = max(b[3] for b in bars[i - L + 1: i + 1])
        ll = min(b[4] for b in bars[i - L + 1: i + 1])
        delta[i] = cl[i] - ((hh + ll) / 2 + basis) / 2
        if i >= 2 * L - 2:
            val[i] = linreg_last(delta[i - L + 1: i + 1])
    return sqz_on, sqz_off, val


def tstat(xs):
    return mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 1 and pstdev(xs) else 0.0


def run(m1, tf: int):
    bars = resample(m1, tf)
    on, off, val = indicator(bars)
    trades, i = [], 2 * L
    while i < len(bars):
        d, hm = bars[i][0], bars[i][1]
        sig = None
        if off[i] and on[i - 1] and val[i] is not None and val[i - 1] is not None and "09:30" <= hm <= "14:30":
            if val[i] > 0 and val[i] > val[i - 1]:
                sig = 1
            elif val[i] < 0 and val[i] < val[i - 1]:
                sig = -1
        if sig is None:
            i += 1
            continue
        j_in = bars[i][6]
        if j_in >= len(m1) or m1[j_in][0] != d:
            i += 1
            continue
        px_in, t_in = m1[j_in][2], m1[j_in][1]
        k, j_out = i + 1, None
        while k < len(bars) and bars[k][0] == d and bars[k][1] < "15:10":
            v, vp = val[k], val[k - 1]
            if (sig == 1 and (v < vp or v < 0)) or (sig == -1 and (v > vp or v > 0)):
                j_out = bars[k][6]
                break
            k += 1
        if j_out is None or j_out >= len(m1) or m1[j_out][0] != d or m1[j_out][1] > "15:10":
            j_out = next(x for x in range(j_in, len(m1)) if m1[x][0] != d or m1[x][1] >= "15:10")
            if m1[j_out][0] != d:
                j_out -= 1
        px_out, t_out = m1[j_out][2], m1[j_out][1]
        pts = (px_out - px_in) * sig
        held = mins(t_out) - mins(t_in)
        trades.append({"d": d, "pts": pts, "held": held,
                       "opt": 0.5 * pts * 65 - 130 - 1.5 * held})
        while i < len(bars) and (bars[i][0] < d or (bars[i][0] == d and bars[i][6] <= j_out)):
            i += 1
    return trades


def main() -> None:
    m1 = load_1m()
    print(f"NIFTY 1-min bars {len(m1):,} ({m1[0][0]} .. {m1[-1][0]})\n")
    for tf in (5, 15, 30):
        tr = run(m1, tf)
        res = {}
        for h, sel in (("2019-22", lambda d: d < "2023"), ("2023-26", lambda d: d >= "2023")):
            xs = [t["pts"] for t in tr if sel(t["d"])]
            op = [t["opt"] for t in tr if sel(t["d"])]
            res[h] = (len(xs), mean(xs), tstat(xs), sum(1 for x in xs if x > 0) / len(xs), mean(op),
                      mean(t["held"] for t in tr if sel(t["d"])))
        ok = all(r[1] >= 10 and r[2] >= 3 for r in res.values())
        print(f"{'PASS' if ok else 'FAIL'} {tf:2d}-min: " + " | ".join(
            f"{h}: n {r[0]:5d} avg {r[1]:+6.1f} pts t {r[2]:+5.1f} hit {r[3]:.0%} held {r[5]:4.0f} min "
            f"~option ₹{r[4]:+6.0f}/trade" for h, r in res.items()))
        by_year = defaultdict(list)
        for t in tr:
            by_year[t["d"][:4]].append(t["pts"])
        print("        by year (avg pts): " + "  ".join(f"{y} {mean(v):+.1f} ({len(v)})" for y, v in sorted(by_year.items())))


if __name__ == "__main__":
    main()
