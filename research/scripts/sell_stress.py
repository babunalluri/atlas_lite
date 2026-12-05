#!/usr/bin/env python3
"""Stress test of the expiry-selling core on 7.5 years of real NSE option prices (scratchpad only, no deploy).

Books (rules as in atlas_lite/paper_expiry_sell.py BOOKS):
  EVE  expiry_eve_strangle_1pct: at the open one session before expiry, sell the CE nearest F*(1+1%) and the PE nearest
       F*(1-1%) (F = NIFTY's open), per-leg stop at 2x the sale price, the rest held to the expiry-day close.
  DAY  expiry_day_straddle: at the open on expiry day, sell the ATM CE + PE, per-leg stop at +50%, close at the close.
Data: data/nifty_opt_ohlc_wide.pkl (NSE daily O/H/L/C per option, nearest expiry, 2019-04 .. 2026-11), NIFTY 1-min for
  opens / gaps, India VIX 1-min. Fills: sell at the open print - 1 pt (SLIP_PTS), stops at the stop level + 1 pt, or at
  the next day's OPEN when it gaps through the stop (EVE overnight), closes at the close print + 1 pt. 1 lot (65),
  Kite charges on every fill. Daily O/H/L/C cannot order intraday events: a leg is assumed stopped whenever its day high
  reaches the stop (pessimistic when the high came after a recovery of the other leg).
Stress variants: STOPx = stop fills 20% of the stop distance worse (panic slippage), and the open print 3% richer than
  the fill a real 09:16 sale gets (the 'open-print trap' found 2 Dec on the daily strangle).
Prints: per book and combined per expiry week: totals, by year, worst 10 weeks with the day's gap / range / VIX,
  gap-through-stop count, max drawdown, worst 4-week run, and the crash windows (Mar 2020, Jun 2024 election, ...).
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT))
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

QTY, SLIP = 65, 1.0


def load():
    opt = pickle.loads((ROOT / "data/nifty_opt_ohlc_wide.pkl").read_bytes())
    m1 = json.loads((ROOT / "data/kite_history/nifty_1m_long.json").read_text())["bars"]
    day = {}
    for b in m1:
        d = b["t"][:10]
        x = day.get(d)
        if x is None:
            day[d] = {"o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"]}
        else:
            x["h"], x["l"], x["c"] = max(x["h"], b["h"]), min(x["l"], b["l"]), b["c"]
    vix = {}
    try:
        for b in json.loads((ROOT / "data/kite_history/vix_1m_long.json").read_text())["bars"]:
            vix.setdefault(b["t"][:10], b["o"])
    except OSError:
        pass
    return opt, day, vix


def legs_of(rows):
    out = {}
    for r in rows or []:
        if r[3] and r[6] and r[3] > 0:
            out[(r[1], r[2])] = {"o": float(r[3]), "h": float(r[4]), "l": float(r[5]), "c": float(r[6])}
    return out


def ch(fills):
    return kite_nfo_charges(fills)["total"]


def sell_leg(entry_open: float, path: list[dict], stop_mult: float, worse: float, rich: float):
    """path = the leg's daily bars from the entry day on; returns (pnl before charges, buy-back px, stopped, gapped)."""
    sale = max(0.05, entry_open * (1 - rich) - SLIP)
    stop_px = entry_open * (1 + stop_mult)
    for i, b in enumerate(path):
        if i > 0 and b["o"] >= stop_px:  # gapped through the stop overnight
            px = b["o"] + SLIP
            return (sale - px) * QTY, sale, px, True, True
        if b["h"] >= stop_px:
            px = stop_px + worse * (stop_px - entry_open) + SLIP
            return (sale - px) * QTY, sale, px, True, False
    px = path[-1]["c"] + SLIP
    return (sale - px) * QTY, sale, px, False, False


def trade(legs_spec, stop_mult, worse, rich):
    pnl, fills, stops, gaps = 0.0, [], 0, 0
    for entry_open, path in legs_spec:
        p, sale, buy, st, gp = sell_leg(entry_open, path, stop_mult, worse, rich)
        pnl += p
        fills += [(sale, QTY, "sell"), (buy, QTY, "buy")]
        stops += st
        gaps += gp
    return pnl - ch(fills), stops, gaps


def run(opt, day, worse=0.0, rich=0.0):
    sessions = sorted(d for d in opt if opt[d])
    expiries = sorted({opt[d][0][0] for d in sessions})
    weeks = []
    for e in expiries:
        if e not in opt or not opt[e] or opt[e][0][0] != e or e not in day:
            continue
        i = sessions.index(e)
        if i == 0:
            continue
        p = sessions[i - 1]
        if not opt[p] or opt[p][0][0] != e or p not in day:
            continue
        L_e, L_p = legs_of(opt[e]), legs_of(opt[p])
        row = {"expiry": e, "eve": None, "day": None, "gap": (day[e]["o"] - day[p]["c"]) / day[p]["c"] * 100,
               "range_e": day[e]["h"] - day[e]["l"], "move_2d": (day[e]["c"] - day[p]["o"]) / day[p]["o"] * 100}
        # EVE: +-1% strangle at p's open, held to e's close
        F = day[p]["o"]
        ks = sorted({k for (k, t) in L_p})
        if ks:
            kc = min(ks, key=lambda k: abs(k - F * 1.01))
            kp = min(ks, key=lambda k: abs(k - F * 0.99))
            for k_, t_ in ((kc, "CE"), (kp, "PE")):  # no expiry-day row (expired far OTM / ITM, no trades): intrinsic
                if (k_, t_) in L_p and (k_, t_) not in L_e:
                    iv = (lambda x: max(0.05, x - k_)) if t_ == "CE" else (lambda x: max(0.05, k_ - x))
                    hi = iv(day[e]["h"]) if t_ == "CE" else iv(day[e]["l"])
                    L_e[(k_, t_)] = {"o": iv(day[e]["o"]), "h": hi, "l": 0.05, "c": iv(day[e]["c"])}
            if (kc, "CE") in L_p and (kp, "PE") in L_p and (kc, "CE") in L_e and (kp, "PE") in L_e:
                spec = [(L_p[(kc, "CE")]["o"], [L_p[(kc, "CE")], L_e[(kc, "CE")]]),
                        (L_p[(kp, "PE")]["o"], [L_p[(kp, "PE")], L_e[(kp, "PE")]])]
                row["eve"], row["eve_stops"], row["eve_gaps"] = trade(spec, 1.0, worse, rich)
        # DAY: ATM straddle at e's open
        ks = sorted({k for (k, t) in L_e})
        if ks:
            k = min(ks, key=lambda s: abs(s - day[e]["o"]))
            if (k, "CE") in L_e and (k, "PE") in L_e:
                spec = [(L_e[(k, "CE")]["o"], [L_e[(k, "CE")]]), (L_e[(k, "PE")]["o"], [L_e[(k, "PE")]])]
                row["day"], row["day_stops"], _ = trade(spec, 0.5, worse, rich)
        weeks.append(row)
    return weeks


def tstat(xs):
    return mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 1 and pstdev(xs) else 0.0


def dd(xs):
    peak = cur = worst = 0.0
    for x in xs:
        cur += x
        peak = max(peak, cur)
        worst = min(worst, cur - peak)
    return worst


def summary(weeks, key, label):
    xs = [(w["expiry"], w[key]) for w in weeks if w.get(key) is not None]
    vals = [v for _, v in xs]
    four = min(sum(vals[i:i + 4]) for i in range(len(vals) - 3))
    by_y = defaultdict(list)
    for e, v in xs:
        by_y[e[:4]].append(v)
    print(f"  {label:26} weeks {len(vals):3d} | total ₹{sum(vals):9,.0f} avg ₹{mean(vals):6,.0f} t {tstat(vals):4.1f} | "
          f"won {sum(1 for v in vals if v > 0) / len(vals):.0%} | worst week ₹{min(vals):8,.0f} | worst 4 weeks ₹{four:8,.0f} | "
          f"max drawdown ₹{dd(vals):8,.0f}")
    print("      by year: " + "  ".join(f"{y} ₹{sum(v):,.0f}" for y, v in sorted(by_y.items())))


def main() -> None:
    opt, day, vix = load()
    for worse, rich, label in ((0.0, 0.0, "AS BACKTESTED"), (0.2, 0.03, "STRESSED: stop fills 20% worse, sales 3% cheaper")):
        weeks = run(opt, day, worse, rich)
        for w in weeks:
            w["both"] = (w["eve"] or 0) + (w["day"] or 0) if (w["eve"] is not None or w["day"] is not None) else None
        print(f"\n=== {label} ===")
        summary(weeks, "eve", "EVE ±1% strangle")
        summary(weeks, "day", "DAY ATM straddle")
        summary(weeks, "both", "BOTH (per expiry week)")
        if worse == 0.0:
            ge = [w for w in weeks if w.get("eve_gaps")]
            print(f"\n  EVE legs that gapped through the stop overnight: {sum(w['eve_gaps'] for w in ge)} in {len(ge)} weeks, "
                  f"those weeks ₹{sum(w['eve'] for w in ge):,.0f}")
            print("\n  worst 12 expiry weeks (both books):")
            for w in sorted((w for w in weeks if w["both"] is not None), key=lambda w: w["both"])[:12]:
                v = vix.get(w["expiry"])
                print(f"    {w['expiry']}  both ₹{w['both']:8,.0f} (eve ₹{w['eve'] or 0:8,.0f}, day ₹{w['day'] or 0:8,.0f}) | "
                      f"expiry-day gap {w['gap']:+.2f}% range {w['range_e']:4.0f} pts | eve open→expiry close "
                      f"{w['move_2d']:+.2f}% | VIX {v if v else '-'}")
            print("\n  crash / event windows:")
            for a, b, name in (("2020-02-20", "2020-04-30", "COVID crash"), ("2022-02-20", "2022-03-15", "Ukraine"),
                               ("2024-05-30", "2024-06-10", "Election result"), ("2025-04-01", "2025-04-15", "Tariff shock")):
                sel = [w for w in weeks if a <= w["expiry"] <= b and w["both"] is not None]
                if sel:
                    print(f"    {name:16} {len(sel)} weeks: both ₹{sum(w['both'] for w in sel):9,.0f} | worst week "
                          f"₹{min(w['both'] for w in sel):8,.0f}")


if __name__ == "__main__":
    main()
