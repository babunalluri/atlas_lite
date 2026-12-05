#!/usr/bin/env python3
"""Buying scalper (EMA9/21 + VWAP pullback) — option-priced backtest on available data.

SETUP (as sketched 3 Dec 2026)
  Universe: NIFTY weekly ATM, 1 lot (qty=65)
  Window: entries 09:20–14:45; flat by 15:10
  Trend: EMA9 > EMA21 → CE; EMA9 < EMA21 → PE
  Pullback: prior bar tags VWAP or EMA9 (low/high), signal bar rejects (closes back
            through the level in trend direction)
  Impulse: bar range ≥ 1.2× mean of prior 10 ranges
           (Kite NIFTY 1m history has volume=0 everywhere — range is the proxy)
  No chase: signal close ≤ 10 NIFTY pts from the pullback extreme
  Exit first of: option mark +10 TP / −7 SL / trail (arm +5 → stop +1) / 3-min time
  Cap: max 3 trades/day; stop day after 2 losses or day ₹ ≤ −1,500

PRICING (same family as stretch / session / quote_gap buy tests)
  No minute option chain. ATM fair = BS(S_t, day σ from nearest-expiry open straddle).
  Buy fill = fair + 1pt, sell fill = fair − 1pt. Kite NFO charges. Path = NIFTY 1m.
  Spread ≤ ₹1.5 gate: not observable historically → assumed OK for ATM.

REPORT
  Full sample + halves A/B. No parameter search after seeing output.
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

NIFTY_PATH = ROOT / "data" / "kite_history" / "nifty_1m_long.json"
OPT_PATH = ROOT / "data" / "nifty_opt_ohlc_wide.pkl"

EMA_FAST, EMA_SLOW = 9, 21
RANGE_LOOKBACK = 10
RANGE_MULT = 1.2
TAG_TOL = 2.0  # pts: prior bar must tag level within this
NO_CHASE_PTS = 10.0
HOLD_BARS = 3
TP_PTS = 10.0
SL_PTS = 7.0
TRAIL_ARM = 5.0
TRAIL_LOCK = 1.0
MAX_TRADES_DAY = 3
MAX_LOSSES_DAY = 2
DAY_KILL_RS = -1500.0
QTY = 65
SLIP = 1.0
R = 0.06
ENTRY_LO = (9, 20)
ENTRY_HI = (14, 45)
FLAT_HM = (15, 10)
OPEN_HM = (9, 15)

FULL = (date(2019, 4, 30), date(2026, 11, 6))
HALF_A = (date(2023, 1, 1), date(2024, 12, 31))
HALF_B = (date(2025, 1, 1), date(2026, 11, 6))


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


def ema_series(closes: list[float], n: int) -> list[float | None]:
    out: list[float | None] = [None] * len(closes)
    if len(closes) < n:
        return out
    seed = sum(closes[:n]) / n
    out[n - 1] = seed
    k = 2.0 / (n + 1)
    prev = seed
    for i in range(n, len(closes)):
        prev = closes[i] * k + prev * (1 - k)
        out[i] = prev
    return out


def session_vwap(day: list[Bar]) -> list[float]:
    """Typical-price VWAP; equal weight per minute (no volume in history)."""
    out: list[float] = []
    num = den = 0.0
    for b in day:
        tp = (b.h + b.l + b.c) / 3.0
        num += tp
        den += 1.0
        out.append(num / den)
    return out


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


def option_pnl(buy_px: float, sell_px: float) -> float:
    buy = max(0.05, buy_px)
    sell = max(0.05, sell_px)
    gross = (sell - buy) * QTY
    ch = kite_nfo_charges([(buy, QTY, "buy"), (sell, QTY, "sell")])
    return round(gross - float(ch["total"]), 2)


def T_at(T0: float, b: Bar) -> float:
    mins = b.t.hour * 60 + b.t.minute - (9 * 60 + 15)
    return max(T0 - mins / (365.0 * 24.0 * 60.0), 1e-6)


def simulate_day(day: list[Bar], opt_rows: list, d: date) -> list[dict]:
    open_b = bar_at(day, OPEN_HM)
    ne = nearest_expiry_rows(opt_rows, d)
    if not open_b or not ne or len(day) < EMA_SLOW + RANGE_LOOKBACK + 2:
        return []
    exp, erows = ne
    atm = atm_open_straddle(erows, open_b.c)
    if not atm:
        return []
    strike, ce_o, pe_o = atm
    T0 = max((exp - d).days, 0) / 365.0 + 1.0 / (365.0 * 8.0)
    sig = imply_atm_sigma(open_b.c, ce_o + pe_o, T0)
    if sig is None:
        return []

    closes = [b.c for b in day]
    e9 = ema_series(closes, EMA_FAST)
    e21 = ema_series(closes, EMA_SLOW)
    vwap = session_vwap(day)
    ranges = [b.h - b.l for b in day]
    idx = {(b.t.hour, b.t.minute): i for i, b in enumerate(day)}
    flat_i = idx.get(FLAT_HM, len(day) - 1)

    trades: list[dict] = []
    busy_until = -1
    losses = 0
    day_pnl = 0.0

    for i in range(EMA_SLOW, len(day)):
        if len(trades) >= MAX_TRADES_DAY or losses >= MAX_LOSSES_DAY or day_pnl <= DAY_KILL_RS:
            break
        if i <= busy_until:
            continue
        b, prev = day[i], day[i - 1]
        hm = (b.t.hour, b.t.minute)
        if hm < ENTRY_LO or hm > ENTRY_HI:
            continue
        if e9[i] is None or e21[i] is None or e9[i - 1] is None:
            continue

        if e9[i] > e21[i]:
            call = True
        elif e9[i] < e21[i]:
            call = False
        else:
            continue

        level = min(vwap[i - 1], e9[i - 1]) if call else max(vwap[i - 1], e9[i - 1])
        if call:
            tagged = prev.l <= level + TAG_TOL
            rejected = b.c > level and b.c > prev.c
            pull_ext = prev.l
            chased = (b.c - pull_ext) > NO_CHASE_PTS
        else:
            tagged = prev.h >= level - TAG_TOL
            rejected = b.c < level and b.c < prev.c
            pull_ext = prev.h
            chased = (pull_ext - b.c) > NO_CHASE_PTS
        if not tagged or not rejected or chased:
            continue

        prior = ranges[i - RANGE_LOOKBACK : i]
        if len(prior) < RANGE_LOOKBACK:
            continue
        avg_rng = mean(prior)
        if avg_rng <= 0 or ranges[i] < RANGE_MULT * avg_rng:
            continue

        # Entry at signal close (fair + slip)
        Te = T_at(T0, b)
        fair_e = bs_price(b.c, float(strike), Te, sig, call)
        buy_px = fair_e + SLIP
        entry_spot = b.c
        entry_mid = fair_e

        exit_i = min(i + HOLD_BARS, flat_i)
        exit_reason = "time"
        sell_px = None
        best_fav = 0.0
        trail = None

        for j in range(i + 1, exit_i + 1):
            bj = day[j]
            Tj = T_at(T0, bj)
            # Optimistic path checks on bar extreme, then settle on close mark
            fav_spot = bj.h if call else bj.l
            adv_spot = bj.l if call else bj.h
            fair_fav = bs_price(fav_spot, float(strike), Tj, sig, call)
            fair_adv = bs_price(adv_spot, float(strike), Tj, sig, call)
            fair_c = bs_price(bj.c, float(strike), Tj, sig, call)

            fav = fair_fav - entry_mid
            adv = fair_adv - entry_mid
            best_fav = max(best_fav, fav)
            if best_fav >= TRAIL_ARM:
                trail = TRAIL_LOCK

            # Adverse first (conservative when both extremes could hit)
            if adv <= -SL_PTS:
                sell_px = max(0.05, entry_mid - SL_PTS - SLIP)
                exit_reason = "sl"
                exit_i = j
                break
            if trail is not None and (fair_adv - entry_mid) <= trail:
                sell_px = max(0.05, entry_mid + trail - SLIP)
                exit_reason = "trail"
                exit_i = j
                break
            if fav >= TP_PTS:
                sell_px = max(0.05, entry_mid + TP_PTS - SLIP)
                exit_reason = "tp"
                exit_i = j
                break
            if trail is not None and (fair_c - entry_mid) <= trail:
                sell_px = max(0.05, fair_c - SLIP)
                exit_reason = "trail"
                exit_i = j
                break

        if sell_px is None:
            be = day[exit_i]
            fair_x = bs_price(be.c, float(strike), T_at(T0, be), sig, call)
            sell_px = max(0.05, fair_x - SLIP)
            exit_reason = "time"

        pnl = option_pnl(buy_px, sell_px)
        spot_move = (day[exit_i].c - entry_spot) * (1 if call else -1)
        trades.append(
            {
                "d": d,
                "t": b.t.strftime("%H:%M"),
                "side": "CE" if call else "PE",
                "reason": exit_reason,
                "pnl": pnl,
                "spot_pts": round(spot_move, 2),
                "hold": exit_i - i,
            }
        )
        day_pnl += pnl
        if pnl < 0:
            losses += 1
        busy_until = exit_i

    return trades


def run_range(nifty: dict[date, list[Bar]], opt: dict[date, list], lo: date, hi: date) -> dict:
    pnls: list[float] = []
    by_day: dict[date, float] = defaultdict(float)
    reasons: dict[str, int] = defaultdict(int)
    sides: dict[str, int] = defaultdict(int)
    n_days = 0

    d = lo
    while d <= hi:
        day = nifty.get(d)
        rows = opt.get(d)
        if day and rows:
            n_days += 1
            for tr in simulate_day(day, rows, d):
                pnls.append(tr["pnl"])
                by_day[d] += tr["pnl"]
                reasons[tr["reason"]] += 1
                sides[tr["side"]] += 1
        d += timedelta(days=1)

    return {
        "n": len(pnls),
        "mean": mean(pnls) if pnls else 0.0,
        "t": tstat(pnls),
        "hit": (sum(1 for x in pnls if x > 0) / len(pnls)) if pnls else 0.0,
        "total": sum(pnls) if pnls else 0.0,
        "worst_day": min(by_day.values()) if by_day else 0.0,
        "best_day": max(by_day.values()) if by_day else 0.0,
        "days_with_trade": len(by_day),
        "n_session_days": n_days,
        "reasons": dict(reasons),
        "sides": dict(sides),
        "avg_day": (sum(by_day.values()) / len(by_day)) if by_day else 0.0,
    }


def fmt(r: dict) -> str:
    return (
        f"n={r['n']} mean₹={r['mean']:.1f} t={r['t']:.2f} hit={r['hit']:.1%} "
        f"total₹={r['total']:.0f} worst_day₹={r['worst_day']:.0f} "
        f"best_day₹={r['best_day']:.0f} trade_days={r['days_with_trade']}/{r['n_session_days']} "
        f"exits={r['reasons']} sides={r['sides']}"
    )


def main() -> None:
    print("buy_scalper_ema_vwap  TP=+10 SL=-7 hold=3m trail=+5→+1  SLIP=1  qty=65")
    print("volume unavailable → range ≥ 1.2× prior-10 mean used as impulse")
    print("loading…")
    nifty = load_nifty()
    opt = load_opt()
    print(f"nifty days={len(nifty)} opt days={len(opt)}")

    for name, (lo, hi) in [
        ("FULL_2019_26", FULL),
        ("A_2023_24", HALF_A),
        ("B_2025_26", HALF_B),
    ]:
        r = run_range(nifty, opt, lo, hi)
        print(f"{name}: {fmt(r)}")


if __name__ == "__main__":
    main()
