#!/usr/bin/env python3
"""session_buy — frozen-bar option-priced test (no book until PASS).

FROZEN 27 Nov 2026 before this run. Do not retune on these results.

ALL-DAY PROTOCOL (options buy CE or PE, 1 lot ATM, one position at a time)
  09:15–09:45  WAIT only (observe).
  09:45–14:00  BUY only if |NIFTY vs 09:15 open| ≥ 0.40% AND side matches
               AND last-5m move in that direction < 15 pts (no chase).
  14:00–15:00  same, but stretch gate ≥ 0.75%.
  Holding: EXIT on (1) trail arm +40 NIFTY pts fav / 50% giveback of best fav,
           (2) thesis fail: fav ≤ −10 pts from entry spot,
           (3) 15:10 flat.
  Re-entry allowed after exit if gates still hold (whole-day book).
  No LLM. No day ₹ stop (not in the frozen sketch).

PRICING
  BS ATM mark from that day's nearest-expiry open straddle IV, ±1 pt slip,
  qty=65, Kite NFO charges. Path = NIFTY 1-min.

PASS BAR (ALL on BOTH halves)
  A: 2023-01-01..2024-12-31  B: 2025-01-01..2026-11-06
  mean ₹/trade ≥ 0, t ≥ 2, n ≥ 80, worst day ₹ ≥ −15,000

Fail → do not code the book.
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

NIFTY_PATH = ROOT / "data" / "kite_history" / "nifty_1m_long.json"
OPT_PATH = ROOT / "data" / "nifty_opt_ohlc_wide.pkl"

OR_END = (9, 45)
MORNING_STRETCH = 0.004  # 0.40%
AFTERNOON_STRETCH = 0.0075  # 0.75%
AFTERNOON_HM = (14, 0)
NO_CHASE_PTS = 15.0
LOOKBACK_M = 5
TRAIL_ARM = 40.0
TRAIL_GB = 0.50
THESIS_FAIL_PTS = -10.0
FLAT_HM = (15, 10)
LAST_ENTRY_HM = (15, 0)
OPEN_HM = (9, 15)
QTY = 65
SLIP = 1.0
R = 0.06

HALF_A = (date(2023, 1, 1), date(2024, 12, 31))
HALF_B = (date(2025, 1, 1), date(2026, 11, 6))
MIN_N, MIN_T, MIN_MEAN, MIN_WORST = 80, 2.0, 0.0, -15_000.0


@dataclass
class Bar:
    t: datetime
    o: float
    h: float
    l: float
    c: float


def phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(S: float, K: float, T: float, sigma: float, call: bool) -> float:
    if T <= 1e-8 or sigma <= 1e-8:
        return max(S - K, 0.0) if call else max(K - S, 0.0)
    vol = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (R + 0.5 * sigma * sigma) * T) / vol
    d2 = d1 - vol
    if call:
        return S * phi(d1) - K * math.exp(-R * T) * phi(d2)
    return K * math.exp(-R * T) * phi(-d2) - S * phi(-d1)


def imply_atm_sigma(S: float, straddle: float, T: float) -> float | None:
    if S <= 0 or straddle <= 0 or T <= 1e-8:
        return None
    sig = max(0.05, min(1.5, straddle / (0.8 * S * math.sqrt(T))))
    K = S
    for _ in range(40):
        mid = bs_price(S, K, T, sig, True) + bs_price(S, K, T, sig, False)
        vol = sig * math.sqrt(T)
        d1 = (math.log(S / K) + (R + 0.5 * sig * sig) * T) / vol
        nd1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
        vega = 2.0 * S * nd1 * math.sqrt(T)
        if vega < 1e-8:
            break
        err = mid - straddle
        if abs(err) < 0.05:
            return sig
        sig = max(0.03, min(2.0, sig - err / vega))
    return sig if 0.03 <= sig <= 2.0 else None


def tstat(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    sd = pstdev(xs)
    return 0.0 if sd < 1e-12 else mean(xs) / (sd / math.sqrt(len(xs)))


def load_nifty() -> dict[date, list[Bar]]:
    raw = json.loads(NIFTY_PATH.read_text())["bars"]
    by: dict[date, list[Bar]] = defaultdict(list)
    for b in raw:
        t = datetime.strptime(b["t"], "%Y-%m-%d %H:%M")
        by[t.date()].append(Bar(t, float(b["o"]), float(b["h"]), float(b["l"]), float(b["c"])))
    for d in by:
        by[d].sort(key=lambda x: x.t)
    return by


def load_opt() -> dict[date, list]:
    raw = pickle.loads(OPT_PATH.read_bytes())
    return {date.fromisoformat(k): v for k, v in raw.items()}


def bar_at(day: list[Bar], hm: tuple[int, int]) -> Bar | None:
    for b in day:
        if (b.t.hour, b.t.minute) == hm:
            return b
    return None


def nearest_expiry_rows(rows: list, d: date) -> tuple[date, list] | None:
    by_exp: dict[date, list] = defaultdict(list)
    for r in rows:
        exp = date.fromisoformat(str(r[0])[:10])
        if exp >= d:
            by_exp[exp].append(r)
    if not by_exp:
        return None
    exp = min(by_exp)
    return exp, by_exp[exp]


def atm_open_straddle(rows: list, spot: float) -> tuple[int, float, float] | None:
    ces = {int(r[1]): float(r[3]) for r in rows if r[2] == "CE" and r[3] is not None and float(r[3]) > 0}
    pes = {int(r[1]): float(r[3]) for r in rows if r[2] == "PE" and r[3] is not None and float(r[3]) > 0}
    common = set(ces) & set(pes)
    if not common:
        return None
    k = min(common, key=lambda s: abs(s - spot))
    return k, ces[k], pes[k]


def option_pnl(buy_mid: float, sell_mid: float) -> float:
    buy = max(0.05, buy_mid + SLIP)
    sell = max(0.05, sell_mid - SLIP)
    gross = (sell - buy) * QTY
    ch = kite_nfo_charges([(buy, QTY, "buy"), (sell, QTY, "sell")])
    return round(gross - float(ch["total"]), 2)


def hm_tuple(b: Bar) -> tuple[int, int]:
    return b.t.hour, b.t.minute


def stretch_gate(hm: tuple[int, int]) -> float | None:
    if hm < OR_END:
        return None  # wait zone
    if hm < AFTERNOON_HM:
        return MORNING_STRETCH
    if hm <= LAST_ENTRY_HM:
        return AFTERNOON_STRETCH
    return None


def simulate_day(day_bars: list[Bar], opt_rows: list | None, d: date) -> list[dict]:
    open_b = bar_at(day_bars, OPEN_HM)
    if open_b is None or open_b.o <= 0 or not opt_rows:
        return []
    packed = nearest_expiry_rows(opt_rows, d)
    if packed is None:
        return []
    exp, erows = packed
    day_open = open_b.o
    T0 = max((exp - d).days, 0) / 365.0

    # index bars by minute for 5m lookback
    by_hm = {(b.t.hour, b.t.minute): i for i, b in enumerate(day_bars)}

    trades: list[dict] = []
    pos = None  # dict while holding

    for i, b in enumerate(day_bars):
        hm = hm_tuple(b)
        if hm < OPEN_HM:
            continue

        # --- manage open position ---
        if pos is not None:
            mins = (b.t - pos["entry_t"]).total_seconds() / 60.0
            fav = pos["sign"] * (b.c - pos["entry_spot"])
            if fav > pos["best_fav"]:
                pos["best_fav"] = fav
            if not pos["armed"] and pos["best_fav"] >= TRAIL_ARM:
                pos["armed"] = True
            why = None
            if fav <= THESIS_FAIL_PTS:
                why = "thesis_fail"
            elif pos["armed"] and fav <= TRAIL_GB * pos["best_fav"]:
                why = "trail"
            elif hm >= FLAT_HM:
                why = "time"
            if why:
                exit_mid = pos["mark"](b.c, mins)
                rs = option_pnl(pos["entry_mid"], exit_mid)
                trades.append({
                    "date": d,
                    "side": pos["side"],
                    "entry_hm": f"{pos['entry_t'].hour:02d}:{pos['entry_t'].minute:02d}",
                    "exit_hm": f"{b.t.hour:02d}:{b.t.minute:02d}",
                    "exit_why": why,
                    "nifty_pts": round(pos["sign"] * (b.c - pos["entry_spot"]), 2),
                    "rs": rs,
                    "stretch_pct": pos["stretch_pct"],
                })
                pos = None
                if hm >= FLAT_HM:
                    break
            continue

        if hm >= FLAT_HM:
            break

        gate = stretch_gate(hm)
        if gate is None:
            continue
        stretch = b.c / day_open - 1.0
        if abs(stretch) < gate:
            continue
        side = "CE" if stretch > 0 else "PE"
        sign = 1.0 if side == "CE" else -1.0
        # no-chase: need a bar 5 minutes earlier
        prev_i = None
        ph, pm = b.t.hour, b.t.minute - LOOKBACK_M
        if pm < 0:
            ph -= 1
            pm += 60
        prev_i = by_hm.get((ph, pm))
        if prev_i is None:
            continue
        move5 = b.c - day_bars[prev_i].c
        if sign * move5 >= NO_CHASE_PTS:
            continue

        atm = atm_open_straddle(erows, b.c)
        if atm is None:
            continue
        strike, ce_o, pe_o = atm
        sigma = imply_atm_sigma(b.c, ce_o + pe_o, max(T0, 1.0 / 365.0))
        if sigma is None:
            continue

        def mark(spot: float, minutes_from_entry: float, _K=float(strike), _sig=sigma, _side=side) -> float:
            t_year = max(T0 - minutes_from_entry / (365.0 * 24 * 60), 1.0 / (365.0 * 24))
            return bs_price(spot, _K, t_year, _sig, call=(_side == "CE"))

        entry_mid = mark(b.c, 0.0)
        pos = {
            "side": side,
            "sign": sign,
            "entry_t": b.t,
            "entry_spot": b.c,
            "entry_mid": entry_mid,
            "best_fav": 0.0,
            "armed": False,
            "mark": mark,
            "stretch_pct": round(100.0 * stretch, 3),
        }

    return trades


def half_name(d: date) -> str | None:
    if HALF_A[0] <= d <= HALF_A[1]:
        return "A_2023_24"
    if HALF_B[0] <= d <= HALF_B[1]:
        return "B_2025_26"
    return None


def summarize(trades: list[dict], label: str) -> dict:
    xs = [t["rs"] for t in trades]
    by_day: dict[date, float] = defaultdict(float)
    for t in trades:
        by_day[t["date"]] += t["rs"]
    days = list(by_day.values())
    out = {
        "label": label,
        "n": len(xs),
        "mean_rs": round(mean(xs), 2) if xs else 0.0,
        "t": round(tstat(xs), 2) if xs else 0.0,
        "hit": round(100.0 * sum(1 for x in xs if x > 0) / len(xs), 1) if xs else 0.0,
        "total_rs": round(sum(xs), 2) if xs else 0.0,
        "worst_day": round(min(days), 2) if days else 0.0,
        "best_day": round(max(days), 2) if days else 0.0,
        "mean_nifty_pts": round(mean([t["nifty_pts"] for t in trades]), 2) if trades else 0.0,
        "exits": {k: sum(1 for t in trades if t["exit_why"] == k) for k in ("trail", "thesis_fail", "time")},
        "trades_per_day": round(len(xs) / max(len(by_day), 1), 2) if xs else 0.0,
    }
    out["pass"] = (
        out["n"] >= MIN_N
        and out["mean_rs"] >= MIN_MEAN
        and out["t"] >= MIN_T
        and out["worst_day"] >= MIN_WORST
    )
    return out


def main() -> None:
    print("LOADING nifty + options…")
    nifty = load_nifty()
    opt = load_opt()
    trades: list[dict] = []
    for d in sorted(nifty):
        if half_name(d) is None:
            continue
        trades.extend(simulate_day(nifty[d], opt.get(d), d))

    a = [t for t in trades if half_name(t["date"]) == "A_2023_24"]
    b = [t for t in trades if half_name(t["date"]) == "B_2025_26"]
    sa, sb, sall = summarize(a, "A_2023_24"), summarize(b, "B_2025_26"), summarize(trades, "BOTH")

    print("\n=== session_buy FROZEN TEST ===")
    print("09:45–14:00 stretch≥0.40% + no-chase5m<15; 14:00–15:00 stretch≥0.75%; "
          "exit trail40/50% or thesis−10 or 15:10; re-entry on")
    print(f"pricing: BS + open ATM straddle IV, slip ±{SLIP:g}, qty={QTY}, Kite")
    for s in (sa, sb, sall):
        print(
            f"{s['label']}: n={s['n']} mean₹={s['mean_rs']} t={s['t']} hit={s['hit']}% "
            f"total₹={s['total_rs']} worstDay₹={s['worst_day']} bestDay₹={s['best_day']} "
            f"meanNiftyPts={s['mean_nifty_pts']} perDay={s['trades_per_day']} "
            f"exits={s['exits']} PASS={s['pass']}"
        )
    overall = sa["pass"] and sb["pass"]
    print(f"\nOVERALL PASS (both halves): {overall}")
    print("→ DO NOT code the book." if not overall else "→ Bar cleared. Book coding allowed on operator go.")

    print("\nSample (first 3 each half):")
    for label, xs in (("A", a), ("B", b)):
        for t in xs[:3]:
            print(
                f"  {label} {t['date']} {t['side']} stretch{t['stretch_pct']}% "
                f"{t['entry_hm']}→{t['exit_why']}@{t['exit_hm']} "
                f"NIFTY {t['nifty_pts']:+.1f} ₹{t['rs']:+.0f}"
            )


if __name__ == "__main__":
    main()
