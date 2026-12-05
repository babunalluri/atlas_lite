#!/usr/bin/env python3
"""day_stretch_buy — frozen-bar option-priced test (no book until PASS).

FROZEN 27 Nov 2026 before this run. Do not retune on these results.

RULE
  At 14:00: if NIFTY 1-min close is ≥ +0.80% vs 09:15 open → BUY ATM CE (1 lot);
            if ≤ −0.80% → BUY ATM PE. Else no trade. Max 1 trade/day.
  Exit (first hit):
    1) Trail on NIFTY: arm after +40 pts favourable from entry spot; sell when
       favourable giveback reaches 50% of best favourable move.
    2) Else 15:10.
    3) Else day stop when marked option P&L after charges ≤ −₹2,000.

PRICING (best available for multi-year history)
  No minute option chain for 2019–26. Mark ATM with Black–Scholes using that
  day's nearest-expiry ATM open straddle IV (known from NSE OHLC), flat vol,
  +1 pt slip buy / −1 pt sell, qty=65, Kite NFO charges. Trail path = NIFTY 1-min.
  Also report raw NIFTY-pt P&L (no option model) for context — it does NOT decide.

PASS BAR (ALL must hold on BOTH halves)
  Half A: 2023-01-01 .. 2024-12-31
  Half B: 2025-01-01 .. 2026-11-06 (data end)
  1) mean ₹/trade ≥ 0
  2) t-stat of per-trade ₹ ≥ 2.0
  3) n ≥ 80
  4) worst calendar-day ₹ ≥ −15,000

Fail → do not code the book. No parameter search after seeing output.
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

STRETCH = 0.008  # 0.80%
TRAIL_ARM_PTS = 40.0
TRAIL_GIVEBACK = 0.50
ENTRY_HM = (14, 0)
EXIT_HM = (15, 10)
OPEN_HM = (9, 15)
QTY = 65
SLIP = 1.0  # pts worse than model mid each side
DAY_STOP_RS = -2000.0
R = 0.06  # risk-free for BS

HALF_A = (date(2023, 1, 1), date(2024, 12, 31))
HALF_B = (date(2025, 1, 1), date(2026, 11, 6))
MIN_N = 80
MIN_T = 2.0
MIN_MEAN = 0.0
MIN_WORST_DAY = -15_000.0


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
    """Newton on ATM call+put = straddle (K=S)."""
    if S <= 0 or straddle <= 0 or T <= 1e-8:
        return None
    # ATM approx seed: straddle ≈ 0.8 S σ √T
    sig = max(0.05, min(1.5, straddle / (0.8 * S * math.sqrt(T))))
    K = S
    for _ in range(40):
        c = bs_price(S, K, T, sig, True)
        p = bs_price(S, K, T, sig, False)
        mid = c + p
        # vega of straddle ≈ 2 * S * n(d1) * √T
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
    if sd < 1e-12:
        return 0.0
    return mean(xs) / (sd / math.sqrt(len(xs)))


def load_nifty() -> dict[date, list[Bar]]:
    raw = json.loads(NIFTY_PATH.read_text())["bars"]
    by: dict[date, list[Bar]] = defaultdict(list)
    for b in raw:
        t = datetime.strptime(b["t"], "%Y-%m-%d %H:%M")
        by[t.date()].append(Bar(t, float(b["o"]), float(b["h"]), float(b["l"]), float(b["c"])))
    for d in by:
        by[d].sort(key=lambda x: x.t)
    return by


def bar_at(day: list[Bar], hm: tuple[int, int]) -> Bar | None:
    h, m = hm
    for b in day:
        if b.t.hour == h and b.t.minute == m:
            return b
    return None


def load_opt() -> dict[date, list]:
    raw = pickle.loads(OPT_PATH.read_bytes())
    return {date.fromisoformat(k): v for k, v in raw.items()}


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
    """ATM strike, CE open, PE open (both > 0)."""
    ces = {
        int(r[1]): float(r[3])
        for r in rows
        if r[2] == "CE" and r[3] is not None and float(r[3]) > 0
    }
    pes = {
        int(r[1]): float(r[3])
        for r in rows
        if r[2] == "PE" and r[3] is not None and float(r[3]) > 0
    }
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


def simulate_day(
    day_bars: list[Bar],
    opt_rows: list | None,
    d: date,
) -> dict | None:
    open_b = bar_at(day_bars, OPEN_HM)
    entry_b = bar_at(day_bars, ENTRY_HM)
    if open_b is None or entry_b is None or open_b.o <= 0:
        return None
    stretch = entry_b.c / open_b.o - 1.0
    if stretch >= STRETCH:
        side = "CE"
        sign = 1.0
    elif stretch <= -STRETCH:
        side = "PE"
        sign = -1.0
    else:
        return None

    entry_spot = entry_b.c
    path = [b for b in day_bars if b.t >= entry_b.t]
    if not path:
        return None
    if opt_rows is None:
        return None
    packed = nearest_expiry_rows(opt_rows, d)
    if packed is None:
        return None
    exp, erows = packed
    atm = atm_open_straddle(erows, entry_spot)
    if atm is None:
        return None
    strike, ce_o, pe_o = atm
    T0 = max((exp - d).days, 0) / 365.0
    sigma = imply_atm_sigma(entry_spot, ce_o + pe_o, max(T0, 1.0 / 365.0))
    if sigma is None:
        return None

    def mark(spot: float, minutes_from_entry: float) -> float:
        t_year = max(T0 - minutes_from_entry / (365.0 * 24 * 60), 1.0 / (365.0 * 24))
        return bs_price(spot, float(strike), t_year, sigma, call=(side == "CE"))

    entry_mid = mark(entry_spot, 0.0)
    buy_fill = max(0.05, entry_mid + SLIP)

    best_fav = 0.0
    armed = False
    exit_bar = None
    exit_why = "time"
    exit_mid = None
    for b in path:
        mins = (b.t - entry_b.t).total_seconds() / 60.0
        fav = sign * (b.c - entry_spot)
        if fav > best_fav:
            best_fav = fav
        if not armed and best_fav >= TRAIL_ARM_PTS:
            armed = True
        mid = mark(b.c, mins)
        sell_fill = max(0.05, mid - SLIP)
        gross = (sell_fill - buy_fill) * QTY
        ch = kite_nfo_charges([(buy_fill, QTY, "buy"), (sell_fill, QTY, "sell")])
        pnl_now = gross - float(ch["total"])
        if pnl_now <= DAY_STOP_RS:
            exit_bar, exit_why, exit_mid = b, "day_stop", mid
            break
        if armed and fav <= TRAIL_GIVEBACK * best_fav:
            exit_bar, exit_why, exit_mid = b, "trail", mid
            break
        if (b.t.hour, b.t.minute) >= EXIT_HM:
            exit_bar, exit_why, exit_mid = b, "time", mid
            break
    if exit_bar is None:
        b = path[-1]
        mins = (b.t - entry_b.t).total_seconds() / 60.0
        exit_bar, exit_why, exit_mid = b, "time", mark(b.c, mins)

    rs = option_pnl(entry_mid, exit_mid)
    nifty_pts = sign * (exit_bar.c - entry_spot)
    return {
        "date": d,
        "side": side,
        "stretch_pct": round(100.0 * stretch, 3),
        "strike": strike,
        "sigma": round(sigma, 4),
        "entry_spot": entry_spot,
        "exit_spot": exit_bar.c,
        "exit_why": exit_why,
        "exit_hm": f"{exit_bar.t.hour:02d}:{exit_bar.t.minute:02d}",
        "nifty_pts": round(nifty_pts, 2),
        "rs": rs,
        "entry_mid": round(entry_mid, 2),
        "exit_mid": round(exit_mid, 2),
    }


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
        "exits": dict(sorted({k: sum(1 for t in trades if t["exit_why"] == k) for k in ("trail", "time", "day_stop")}.items())),
    }
    out["pass"] = (
        out["n"] >= MIN_N
        and out["mean_rs"] >= MIN_MEAN
        and out["t"] >= MIN_T
        and out["worst_day"] >= MIN_WORST_DAY
    )
    return out


def main() -> None:
    print("LOADING nifty + options…")
    nifty = load_nifty()
    opt = load_opt()
    trades: list[dict] = []
    skipped = 0
    for d in sorted(nifty):
        if half_name(d) is None:
            continue
        r = simulate_day(nifty[d], opt.get(d), d)
        if r is None:
            # stretch days missing option mark still count as attempted
            open_b = bar_at(nifty[d], OPEN_HM)
            entry_b = bar_at(nifty[d], ENTRY_HM)
            if open_b and entry_b and open_b.o > 0:
                st = entry_b.c / open_b.o - 1.0
                if abs(st) >= STRETCH:
                    skipped += 1
            continue
        trades.append(r)

    a = [t for t in trades if half_name(t["date"]) == "A_2023_24"]
    b = [t for t in trades if half_name(t["date"]) == "B_2025_26"]
    sa, sb = summarize(a, "A_2023_24"), summarize(b, "B_2025_26")
    sall = summarize(trades, "BOTH")

    print("\n=== day_stretch_buy FROZEN TEST ===")
    print(f"rule: 14:00 |stretch|≥{STRETCH*100:.2f}% → ATM {STRETCH and 'CE/PE'}; "
          f"trail arm {TRAIL_ARM_PTS:g} pts / {TRAIL_GIVEBACK:.0%} giveback; else 15:10; day stop ₹{DAY_STOP_RS:g}")
    print(f"pricing: BS + open ATM straddle IV, slip ±{SLIP:g} pt, qty={QTY}, Kite charges")
    print(f"stretch days missing option mark skipped: {skipped}")
    for s in (sa, sb, sall):
        print(
            f"{s['label']}: n={s['n']} mean₹={s['mean_rs']} t={s['t']} hit={s['hit']}% "
            f"total₹={s['total_rs']} worstDay₹={s['worst_day']} bestDay₹={s['best_day']} "
            f"meanNiftyPts={s['mean_nifty_pts']} exits={s['exits']} PASS={s['pass']}"
        )
    overall = sa["pass"] and sb["pass"]
    print(f"\nOVERALL PASS (both halves): {overall}")
    if not overall:
        print("→ DO NOT code the book. Bar failed.")
    else:
        print("→ Bar cleared. Book coding allowed on operator go.")

    # show a few samples
    print("\nSample trades (first 5 each half):")
    for label, xs in (("A", a), ("B", b)):
        for t in xs[:5]:
            print(
                f"  {label} {t['date']} {t['side']} {t['stretch_pct']}% → {t['exit_why']}@{t['exit_hm']} "
                f"NIFTY {t['nifty_pts']:+.1f} ₹{t['rs']:+.0f} σ={t['sigma']}"
            )


if __name__ == "__main__":
    main()
