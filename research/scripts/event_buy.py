#!/usr/bin/env python3
"""Event-day ATM option BUY test (scratchpad only — no book, no deploy).

FROZEN before any run (25 Nov 2026). Do not change the bar or the primary rule
after seeing results.

PRIMARY RULE
  Calendar days: RBI MPC decision day, Union Budget day, IST session after a US
  FOMC decision, Lok Sabha result day (see EVENT_DAYS below).
  Filter: India VIX previous close <= its own 20-session SMA (all known before
  the event open) — i.e. IV has not already prepaid the jump.
  Trade: buy nearest-ATM CE + PE (straddle) at NSE open + 0.5 pt each leg;
  sell both at NSE close − 0.5 pt (floor 0.05). 1 lot qty=65. Kite NFO charges.
  One trade per event day; skip if either leg missing / open<=0.

PASS BAR (must meet ALL)
  1. Net P&L after charges > 0 in BOTH 2019-04..2022-12 AND 2023-01..2026-11
  2. t-stat of per-trade P&L >= 2.0 in BOTH halves
  3. At least 30 trades in the filtered set overall

Fail → reject event-buy as a CE/PE edge. Controls (no VIX filter; CE-only /
PE-only / direction-from-open single leg) are printed for context only and do
NOT decide the bar.

Data caveats (accepted): NSE option open can be stale vs 09:16 ask (known from
earlier buying research); this test still uses open±0.5 as every other EOD
option study here does. Real fills would be worse for the buyer.
"""

from __future__ import annotations

import math
import pickle
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

OPT_PATH = ROOT / "data" / "nifty_opt_ohlc_wide.pkl"
VIX_PATH = ROOT / "data" / "kite_history" / "vix_1m_long.json"
QTY = 65
SLIP = 0.5  # pts worse than print each side
VIX_LOOKBACK = 20

# ---- Frozen event calendar (IST trading day the news is traded) ----
# RBI: last day of MPC (policy ~10:00 IST). FOMC: next NSE session after the US
# announcement date (2pm ET → late night IST). Budget: presentation day.
# Elections: result day.
_RBI = [
    # 2019
    "2019-04-04", "2019-06-06", "2019-08-07", "2019-10-04", "2019-12-05",
    # 2020
    "2020-02-06", "2020-03-27", "2020-05-22", "2020-08-06", "2020-10-09",
    "2020-12-04",
    # 2021
    "2021-02-05", "2021-04-07", "2021-06-04", "2021-08-06", "2021-10-08",
    "2021-12-08",
    # 2022
    "2022-02-10", "2022-04-08", "2022-05-04", "2022-06-08", "2022-08-05",
    "2022-09-30", "2022-11-03", "2022-12-07",
    # 2023
    "2023-02-08", "2023-04-06", "2023-06-08", "2023-08-10", "2023-10-06",
    "2023-12-08",
    # 2024
    "2024-02-08", "2024-04-05", "2024-06-07", "2024-08-08", "2024-10-09",
    "2024-12-06",
    # 2025
    "2025-02-07", "2025-04-09", "2025-06-06", "2025-08-06", "2025-10-01",
    "2025-12-05",
    # 2026 (through available data)
    "2026-02-06", "2026-04-08", "2026-06-05", "2026-08-05", "2026-10-07",
]
_BUDGET = [
    "2019-07-05",  # full budget (interim was 1 Feb)
    "2020-02-01", "2021-02-01", "2022-02-01", "2023-02-01",
    "2024-02-01", "2025-02-01", "2026-02-01",
]
_ELECTION = ["2019-05-23", "2024-06-04"]
# US FOMC announcement calendar dates → we map to next NSE session in code.
_FOMC_US = [
    "2019-05-01", "2019-06-19", "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
    "2020-01-29", "2020-03-03", "2020-03-15", "2020-04-29", "2020-06-10", "2020-07-29",
    "2020-09-16", "2020-11-05", "2020-12-16",
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28", "2021-09-22",
    "2021-11-03", "2021-12-15",
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21",
    "2022-11-02", "2022-12-14",
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20",
    "2023-11-01", "2023-12-13",
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18",
    "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17",
    "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-05-06", "2026-06-17", "2026-07-29", "2026-09-16",
    "2026-10-28",
]


def _parse(d: str) -> date:
    return date.fromisoformat(d)


def load_vix_closes() -> dict[date, float]:
    import json

    bars = json.loads(VIX_PATH.read_text())["bars"]
    by: dict[date, list[float]] = defaultdict(list)
    for b in bars:
        d = date.fromisoformat(b["t"][:10])
        by[d].append(float(b["c"]))
    return {d: closes[-1] for d, closes in by.items()}


def next_session(d: date, sessions: set[date]) -> date | None:
    for i in range(1, 10):
        cand = d + timedelta(days=i)
        if cand in sessions:
            return cand
    return None


def build_events(sessions: set[date]) -> dict[date, str]:
    out: dict[date, str] = {}
    for s in _RBI:
        d = _parse(s)
        if d in sessions:
            out[d] = "RBI"
    for s in _BUDGET:
        d = _parse(s)
        for i in range(0, 5):  # roll forward if the presentation day is a holiday
            cand = d + timedelta(days=i)
            if cand in sessions:
                out[cand] = "Budget"
                break
    for s in _ELECTION:
        d = _parse(s)
        if d in sessions:
            out[d] = "Election"
    for s in _FOMC_US:
        us = _parse(s)
        n = next_session(us, sessions)
        if n is not None:
            out.setdefault(n, "FOMC")  # RBI/Budget/Election win if same day
    return out


def atm_legs(
    rows: list, spot_hint: float | None = None
) -> tuple[float, float, float, float, int, float] | None:
    """Return (ce_o, ce_c, pe_o, pe_c, strike, spot) or None.

    Spot column is null on many 2019–23 rows; then use nifty daily open (hint)
    or the strike where CE open ≈ PE open.
    """
    if not rows:
        return None
    ces = {
        int(r[1]): r
        for r in rows
        if r[2] == "CE" and r[3] is not None and r[6] is not None and float(r[3]) > 0 and float(r[6]) > 0
    }
    pes = {
        int(r[1]): r
        for r in rows
        if r[2] == "PE" and r[3] is not None and r[6] is not None and float(r[3]) > 0 and float(r[6]) > 0
    }
    common = list(set(ces) & set(pes))
    if not common:
        return None
    spot_raw = next((r[8] for r in rows if r[8] is not None), None)
    if spot_raw is not None:
        spot = float(spot_raw)
    elif spot_hint is not None:
        spot = float(spot_hint)
    else:
        # parity proxy: ATM ≈ where call open ≈ put open
        k = min(common, key=lambda s: abs(float(ces[s][3]) - float(pes[s][3])))
        spot = float(k)
    k = min(common, key=lambda s: abs(s - spot))
    ce, pe = ces[k], pes[k]
    return float(ce[3]), float(ce[6]), float(pe[3]), float(pe[6]), k, spot


def trade_pnl(buy_pts: float, sell_pts: float) -> float:
    buy = max(0.05, buy_pts + SLIP)
    sell = max(0.05, sell_pts - SLIP)
    gross = (sell - buy) * QTY
    ch = kite_nfo_charges([(buy, QTY, "buy"), (sell, QTY, "sell")])
    return round(gross - ch["total"], 2)


def tstat(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    sd = pstdev(xs)
    if sd <= 1e-12:
        return 0.0
    return m / (sd / math.sqrt(len(xs)))


def half(d: date) -> str:
    return "2019-22" if d <= date(2022, 12, 31) else "2023-26"


def summarize(name: str, trades: list[dict]) -> dict:
    by_h: dict[str, list[float]] = {"2019-22": [], "2023-26": []}
    for t in trades:
        by_h[half(t["day"])].append(t["pnl"])
    body = {"name": name, "n": len(trades), "total": round(sum(t["pnl"] for t in trades), 2)}
    ok_halves = True
    for h, xs in by_h.items():
        tot = round(sum(xs), 2)
        t = round(tstat(xs), 2)
        body[h] = {"n": len(xs), "total": tot, "avg": round(mean(xs), 2) if xs else 0.0, "t": t}
        if tot <= 0 or t < 2.0:
            ok_halves = False
    body["pass_bar"] = bool(ok_halves and len(trades) >= 30)
    return body


def main() -> int:
    opt = pickle.loads(OPT_PATH.read_bytes())
    sessions = {date.fromisoformat(k) for k in opt}
    vix = load_vix_closes()
    vix_days = sorted(vix)
    events = build_events(sessions)

    primary: list[dict] = []
    no_filter: list[dict] = []
    ce_only: list[dict] = []
    pe_only: list[dict] = []
    from collections import Counter

    skipped: Counter[str] = Counter()

    # nifty_daily.json is close-only floats — no open. ATM uses option spot or CE≈PE parity.
    for day, kind in sorted(events.items()):
        rows = opt.get(day.isoformat())
        legs = atm_legs(rows or [], spot_hint=None)
        if legs is None:
            skipped["no_atm"] += 1
            continue
        ce_o, ce_c, pe_o, pe_c, strike, spot = legs
        prev_vix_day = None
        for vd in reversed(vix_days):
            if vd < day:
                prev_vix_day = vd
                break
        prior = [vix[d] for d in vix_days if d < day][-VIX_LOOKBACK:]
        if prev_vix_day is None or len(prior) < VIX_LOOKBACK:
            skipped["no_vix"] += 1
            continue
        sma = mean(prior)
        vix_prev = vix[prev_vix_day]
        cheap = vix_prev <= sma

        straddle_pnl = trade_pnl(ce_o, ce_c) + trade_pnl(pe_o, pe_c)
        row = {
            "day": day,
            "kind": kind,
            "strike": strike,
            "spot": spot,
            "vix_prev": round(vix_prev, 2),
            "vix_sma20": round(sma, 2),
            "cheap": cheap,
            "pnl": straddle_pnl,
            "ce_pnl": trade_pnl(ce_o, ce_c),
            "pe_pnl": trade_pnl(pe_o, pe_c),
        }
        no_filter.append(row)
        if cheap:
            primary.append(row)
        ce_only.append({**row, "pnl": trade_pnl(ce_o, ce_c)})
        pe_only.append({**row, "pnl": trade_pnl(pe_o, pe_c)})

    results = [
        summarize("PRIMARY straddle + VIX<=SMA20", primary),
        summarize("control: straddle all events (no VIX filter)", no_filter),
        summarize("control: CE only all events", ce_only),
        summarize("control: PE only all events", pe_only),
    ]

    print("=" * 72)
    print("EVENT-BUY TEST — bar frozen 25 Nov 2026")
    print("Pass = both halves total>0 AND t>=2 AND n>=30 on PRIMARY only")
    print("=" * 72)
    print(f"event days in calendar ∩ option data: {len(events)}")
    print(f"skipped: {dict(skipped)}")
    print()
    for r in results:
        flag = "PASS" if r.get("pass_bar") and r["name"].startswith("PRIMARY") else (
            "FAIL" if r["name"].startswith("PRIMARY") else "info"
        )
        print(f"[{flag}] {r['name']}")
        print(f"  n={r['n']}  total=₹{r['total']}")
        for h in ("2019-22", "2023-26"):
            b = r[h]
            print(f"  {h}: n={b['n']} total=₹{b['total']} avg=₹{b['avg']} t={b['t']}")
        print()

    primary_pass = results[0]["pass_bar"]
    print("VERDICT:", "PASS — candidate buying edge" if primary_pass else "FAIL — no event-buy edge")
    if primary:
        by_k: dict[str, list[float]] = defaultdict(list)
        for t in primary:
            by_k[t["kind"]].append(t["pnl"])
        print("PRIMARY by event kind:")
        for k, xs in sorted(by_k.items()):
            print(f"  {k}: n={len(xs)} total=₹{round(sum(xs),2)} avg=₹{round(mean(xs),2)}")
        worst = sorted(primary, key=lambda t: t["pnl"])[:5]
        best = sorted(primary, key=lambda t: t["pnl"], reverse=True)[:5]
        print("worst 5:", ", ".join(f"{t['day']} {t['kind']} ₹{t['pnl']}" for t in worst))
        print("best 5:", ", ".join(f"{t['day']} {t['kind']} ₹{t['pnl']}" for t in best))
    return 0 if primary_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
