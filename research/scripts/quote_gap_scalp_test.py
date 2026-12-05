#!/usr/bin/env python3
"""quote_gap_scalp — frozen-bar option-priced test (no book until PASS).

FROZEN 29 Nov 2026 before this run. Do not retune on these results.

IDEA (scalp / arb-like buy; not true arb)
  No multi-year minute bid/ask chain. Proxy for "stale ask vs new fair":
  At minute t, ATM fair = Black–Scholes(S_t, day σ from open straddle).
  Assume the ask still shows last minute's mid + slip (stale quote).
  Buy only when that stale ask is ≥ K option pts cheap vs fair_t after a
  1-minute spot jump in the option's favour.

RULE (primary, locked)
  K_GAP = 1.0 option pts
  HOLD  = 2 minutes
  SLIP  = 1.0 pt on entry ask and exit bid (same as other buy tests)
  Side  = CE if S_t > S_{t-1}, PE if S_t < S_{t-1}; flat skip if equal
  Enter when: ask_stale ≤ fair_t − K_GAP
              ask_stale = fair_{t-1} + SLIP
  Exit at t+HOLD (or 15:10 if sooner): bid = fair_exit − SLIP
  Window: entries 10:00–14:30 only (skip open auction & late day)
  Max 3 round-trips / day. One lot ATM, qty=65. Nearest weekly expiry.
  No overlapping positions.

PRICING
  BS ATM from that day's nearest-expiry open-straddle IV, flat vol, path = NIFTY 1-min.
  Kite NFO charges. Buyer-kind model (same family as stretch/session tests).

PASS BAR (ALL on BOTH halves)
  A: 2023-01-01..2024-12-31  B: 2025-01-01..2026-11-06
  mean ₹/trade ≥ 0, t ≥ 2, n ≥ 80, worst day ₹ ≥ −15,000

Fail → do not code the book. No parameter search after seeing output.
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

K_GAP = 1.0
HOLD_BARS = 2
SLIP = 1.0
MAX_TRADES_DAY = 3
QTY = 65
R = 0.06
ENTRY_LO = (10, 0)
ENTRY_HI = (14, 30)
FLAT_HM = (15, 10)
OPEN_HM = (9, 15)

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
    buy = max(0.05, buy_mid)
    sell = max(0.05, sell_mid)
    gross = (sell - buy) * QTY
    ch = kite_nfo_charges([(buy, QTY, "buy"), (sell, QTY, "sell")])
    return round(gross - float(ch["total"]), 2)


def run_half(
    nifty: dict[date, list[Bar]],
    opt: dict[date, list],
    lo: date,
    hi: date,
    *,
    delayed_fill: bool = False,
) -> dict:
    pnls: list[float] = []
    by_day: dict[date, float] = defaultdict(float)
    n_skip_iv = 0
    n_days = 0

    d = lo
    while d <= hi:
        day = nifty.get(d)
        rows = opt.get(d)
        if day and rows:
            n_days += 1
            open_b = bar_at(day, OPEN_HM)
            ne = nearest_expiry_rows(rows, d)
            if not open_b or not ne:
                n_skip_iv += 1
            else:
                exp, erows = ne
                atm = atm_open_straddle(erows, open_b.c)
                if not atm:
                    n_skip_iv += 1
                else:
                    strike, ce_o, pe_o = atm
                    T0 = max((exp - d).days, 0) / 365.0 + 1.0 / (365.0 * 8.0)
                    sig = imply_atm_sigma(open_b.c, ce_o + pe_o, T0)
                    if sig is None:
                        n_skip_iv += 1
                    else:
                        idx = {(b.t.hour, b.t.minute): i for i, b in enumerate(day)}
                        flat_i = idx.get(FLAT_HM, len(day) - 1)
                        trades_today = 0
                        busy_until = -1
                        for i in range(1, len(day)):
                            if trades_today >= MAX_TRADES_DAY:
                                break
                            if i <= busy_until:
                                continue
                            b, prev = day[i], day[i - 1]
                            hm = (b.t.hour, b.t.minute)
                            if hm < ENTRY_LO or hm > ENTRY_HI:
                                continue
                            if b.c == prev.c:
                                continue
                            call = b.c > prev.c
                            mins = b.t.hour * 60 + b.t.minute - (9 * 60 + 15)
                            T = max(T0 - mins / (365.0 * 24.0 * 60.0), 1e-6)
                            fair_now = bs_price(b.c, float(strike), T, sig, call)
                            fair_prev = bs_price(prev.c, float(strike), T, sig, call)
                            ask_stale = fair_prev + SLIP
                            if ask_stale > fair_now - K_GAP:
                                continue
                            if delayed_fill:
                                # Signal at t using stale ask, but fill only next
                                # minute at updated ask (no look-ahead fill).
                                if i + 1 >= len(day):
                                    continue
                                fill_i = i + 1
                                bf = day[fill_i]
                                mins_f = bf.t.hour * 60 + bf.t.minute - (9 * 60 + 15)
                                Tf = max(T0 - mins_f / (365.0 * 24.0 * 60.0), 1e-6)
                                ask = bs_price(bf.c, float(strike), Tf, sig, call) + SLIP
                                exit_i = min(fill_i + HOLD_BARS, flat_i)
                            else:
                                ask = ask_stale
                                exit_i = min(i + HOLD_BARS, flat_i)
                            be = day[exit_i]
                            mins_e = be.t.hour * 60 + be.t.minute - (9 * 60 + 15)
                            Te = max(T0 - mins_e / (365.0 * 24.0 * 60.0), 1e-6)
                            fair_exit = bs_price(be.c, float(strike), Te, sig, call)
                            bid = fair_exit - SLIP
                            pnl = option_pnl(ask, bid)
                            pnls.append(pnl)
                            by_day[d] += pnl
                            trades_today += 1
                            busy_until = exit_i
        d = d + timedelta(days=1)

    worst = min(by_day.values()) if by_day else 0.0
    return {
        "n": len(pnls),
        "mean": mean(pnls) if pnls else 0.0,
        "t": tstat(pnls),
        "hit": (sum(1 for x in pnls if x > 0) / len(pnls)) if pnls else 0.0,
        "total": sum(pnls),
        "worst_day": worst,
        "days_with_trade": len(by_day),
        "n_skip": n_skip_iv,
        "n_session_days": n_days,
    }


def passes(r: dict) -> bool:
    return (
        r["n"] >= MIN_N
        and r["t"] >= MIN_T
        and r["mean"] >= MIN_MEAN
        and r["worst_day"] >= MIN_WORST
    )


def main() -> None:
    print("quote_gap_scalp FROZEN K_GAP=", K_GAP, "HOLD=", HOLD_BARS, "SLIP=", SLIP)
    print("loading…")
    nifty = load_nifty()
    opt = load_opt()
    print(f"nifty days={len(nifty)} opt days={len(opt)}")

    results = {}
    for name, (lo, hi) in [("A_2023_24", HALF_A), ("B_2025_26", HALF_B)]:
        r = run_half(nifty, opt, lo, hi)
        results[name] = r
        ok = passes(r)
        print(
            f"{name}: n={r['n']} mean₹={r['mean']:.1f} t={r['t']:.2f} "
            f"hit={r['hit']:.1%} total₹={r['total']:.0f} worst_day₹={r['worst_day']:.0f} "
            f"days={r['days_with_trade']} PASS={ok}"
        )

    both = all(passes(results[k]) for k in results)
    print("OVERALL (stale-ask fill as frozen):", "PASS" if both else "FAIL")

    print("\nLOOK-AHEAD AUDIT (not the pass bar): fill next minute at updated ask")
    for name, (lo, hi) in [("A_2023_24", HALF_A), ("B_2025_26", HALF_B)]:
        r = run_half(nifty, opt, lo, hi, delayed_fill=True)
        ok = passes(r)
        print(
            f"{name} delayed: n={r['n']} mean₹={r['mean']:.1f} t={r['t']:.2f} "
            f"hit={r['hit']:.1%} worst_day₹={r['worst_day']:.0f} PASS={ok}"
        )
    if both:
        print(
            "NOTE: stale-ask PASS assumes you buy the OLD ask AFTER seeing the NEW spot. "
            "That fill is not available live. No book until real bid/ask latency test."
        )
    else:
        print("No book. Do not retune.")


if __name__ == "__main__":
    main()
