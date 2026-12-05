#!/usr/bin/env python3
"""Larry Williams' volatility breakout and 'Oops!' on NIFTY futures (scratchpad only, no book, no deploy).

FROZEN before any run (3 Dec 2026, operator asked). Data: NIFTY index 1-min Apr 2019 - Nov 2026 as the futures price
(intraday basis moves are small; carry ignored on the overnight 'bailout' holds). 1 lot (65). Costs at TODAY's Kite
futures rates for every year: brokerage Rs 20 an order, STT 0.05% on the sell side, NSE 0.00173%, stamp 0.002% on the
buy side, SEBI, GST; plus 1 pt slippage each side (~15-17 pts a round trip at NIFTY 25,000).
VOLATILITY BREAKOUT (VB): R = yesterday's high - low. Buy stop at today's open + K*R, sell stop at open - K*R, first
  trigger of the day only, entries 09:16-14:30. PRIMARY K 0.5, exit 15:20. Variants: K 0.25 / 0.75 / 1.0; a stop back
  through the open; 'bailout' = exit at the first later open that shows a profit, else the 3rd open.
OOPS: today opens below yesterday's low -> buy when price trades back up to yesterday's low (stop: the day's low at
  entry); opens above yesterday's high -> sell at yesterday's high (stop: the day's high). Entries until 14:30; exit 15:20
  or bailout.
PASS: net Rs > 0 and t >= 2 in BOTH 2019-22 and 2023-26.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from statistics import mean, pstdev

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
from atlas_lite.kite_charges import order_charges  # noqa: E402

QTY, SLIP = 65, 1.0


def fut_charges(px: float, side: str) -> float:
    turnover = px * QTY
    return order_charges(turnover, side=side, brokerage=min(20.0, 0.0003 * turnover), txn_rate=0.0000173,
                         stt_sell_rate=0.0005, stamp_buy_rate=0.00002)["total"]


def load():
    bars = json.loads(open("/Users/babunalluri/MyWork/atlas_lite/data/kite_history/nifty_1m_long.json").read())["bars"]
    days = defaultdict(list)
    for b in bars:
        days[b["t"][:10]].append((b["t"][11:16], b["o"], b["h"], b["l"], b["c"]))
    return [(d, days[d]) for d in sorted(days)]


def net(entry: float, exit_: float, side: int) -> float:
    e, x = entry + SLIP * side, exit_ - SLIP * side
    gross = (x - e) * side * QTY
    buy_px, sell_px = (e, x) if side > 0 else (x, e)
    return gross - fut_charges(buy_px, "buy") - fut_charges(sell_px, "sell")


def bailout_exit(D, i, entry, side, intraday_exit):
    """First later open that shows a profit (up to the 3rd), else the 3rd open; intraday_exit if no later day."""
    for j in range(i + 1, min(i + 4, len(D))):
        o = D[j][1][0][1]
        if (o - entry) * side > 0 or j == i + 3:
            return o
    return intraday_exit


def run_vb(D, K, stop_at_open=False, bailout=False):
    out = []
    for i in range(1, len(D)):
        d, bars = D[i]
        pb = D[i - 1][1]
        R = max(b[2] for b in pb) - min(b[3] for b in pb)
        o = bars[0][1]
        up, dn = o + K * R, o - K * R
        side = entry = None
        for j, (hm, bo, bh, bl, bc) in enumerate(bars):
            if hm > "14:30":
                break
            if bh >= up:
                side, entry, start = 1, max(up, bo), j
                break
            if bl <= dn:
                side, entry, start = -1, min(dn, bo), j
                break
        if side is None:
            continue
        exit_px = None
        for hm, bo, bh, bl, bc in bars[start + 1:]:
            if stop_at_open and ((side > 0 and bl <= o) or (side < 0 and bh >= o)):
                exit_px = o
                break
            if hm >= "15:20":
                exit_px = bo
                break
        if exit_px is None:
            exit_px = bars[-1][4]
        if bailout and not stop_at_open:
            exit_px = bailout_exit(D, i, entry, side, exit_px)
        out.append((d, net(entry, exit_px, side), (exit_px - entry) * side))
    return out


def run_oops(D, bailout=False):
    out = []
    for i in range(1, len(D)):
        d, bars = D[i]
        pb = D[i - 1][1]
        ph, pl = max(b[2] for b in pb), min(b[3] for b in pb)
        o = bars[0][1]
        if pl > o:
            side, lvl = 1, pl
        elif o > ph:
            side, lvl = -1, ph
        else:
            continue
        lo, hi, start = o, o, None
        for j, (hm, bo, bh, bl, bc) in enumerate(bars):
            if hm > "14:30":
                break
            if (side > 0 and bh >= lvl) or (side < 0 and bl <= lvl):
                start = j
                stop = lo if side > 0 else hi
                break
            lo, hi = min(lo, bl), max(hi, bh)
        if start is None:
            continue
        exit_px = None
        for hm, bo, bh, bl, bc in bars[start + 1:]:
            if (side > 0 and bl <= stop) or (side < 0 and bh >= stop):
                exit_px = stop
                break
            if hm >= "15:20":
                exit_px = bo
                break
        if exit_px is None:
            exit_px = bars[-1][4]
        if bailout and exit_px != stop:
            exit_px = bailout_exit(D, i, lvl, side, exit_px)
        out.append((d, net(lvl, exit_px, side), (exit_px - lvl) * side))
    return out


def report(name, tr, primary=False):
    res = {}
    for h, sel in (("2019-22", lambda d: d < "2023"), ("2023-26", lambda d: d >= "2023")):
        xs = [p for d, p, _ in tr if sel(d)]
        pts = [g for d, _, g in tr if sel(d)]
        t = mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 1 and pstdev(xs) else 0
        res[h] = (len(xs), sum(xs), mean(xs), t, mean(pts), sum(1 for x in xs if x > 0) / len(xs))
    ok = all(r[1] > 0 and r[3] >= 2 for r in res.values())
    tag = ("PASS" if ok else "FAIL") if primary else "    "
    print(f"{tag} {name:38} " + " | ".join(f"{h}: n {r[0]:4d} gross {r[4]:+5.1f} pts net ₹{r[2]:+6,.0f}/trade t {r[3]:+4.1f} "
                                          f"won {r[5]:.0%} total ₹{r[1]:+9,.0f}" for h, r in res.items()))


def main() -> None:
    D = load()
    print(f"NIFTY days {len(D)} ({D[0][0]} .. {D[-1][0]}); round-trip cost at 25,000 ≈ "
          f"₹{fut_charges(25000, 'buy') + fut_charges(25000, 'sell') + 2 * SLIP * QTY:,.0f}\n")
    report("VB K0.5 exit 15:20 (PRIMARY)", run_vb(D, 0.5), primary=True)
    for K in (0.25, 0.75, 1.0):
        report(f"VB K{K} exit 15:20", run_vb(D, K))
    report("VB K0.5 + stop back through the open", run_vb(D, 0.5, stop_at_open=True))
    report("VB K0.5 bailout (first profitable open)", run_vb(D, 0.5, bailout=True))
    report("OOPS exit 15:20 (PRIMARY)", run_oops(D), primary=True)
    report("OOPS bailout", run_oops(D, bailout=True))


if __name__ == "__main__":
    main()
