"""Shared kit for the 4 Dec 2026 buying deep-dive on REAL 1-minute NIFTY option prices (HF minute data, verified;
Aug 2023 - Jul 2026, nearest weekly expiry). Fills: buy at the option's 1-min OPEN of the entry minute + 0.5 pt, sell at
the exit minute's CLOSE - 0.5 pt (stops: at the stop level - 0.5 - 5% of the stop distance). Kite charges, 1 lot (65).
SEARCH Aug 2023 - Dec 2024, TEST Jan 2025 - Jul 2026 (each study looks at TEST once)."""
from __future__ import annotations

import glob
import math
import pickle
import sys
from pathlib import Path
from statistics import mean, median, pstdev

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT))
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

H = ROOT / "data/hf_options"
LOT, HALF = 65, 0.5
SEARCH, TEST = ("2023-08-01", "2024-12-31"), ("2025-01-01", "2026-07-31")
HM = [f"{m // 60:02d}:{m % 60:02d}" for m in range(1440)]


def mins(hm: str) -> int:
    return int(hm[:2]) * 60 + int(hm[3:5])


def load():
    days = pickle.loads((H / "_nifty_days_full.pkl").read_bytes())
    ohlc = pickle.loads((H / "_nifty_index_ohlc.pkl").read_bytes())
    exps = {Path(f).name.rsplit("_", 1)[1][:10] for f in glob.glob(str(H / "options_NIFTY_*.parquet"))}
    out = {}
    for d, v in days.items():
        if d in ohlc and ohlc[d] and ohlc[d][0][0] == "09:15":
            idx = {hm: (o, h, lo, c) for hm, o, h, lo, c in ohlc[d]}
            out[d] = {"idx": idx, "opt": v["opt"], "expiry_day": d in exps}
    return out


def leg_px(leg: dict, hm: str, field: int, back: int = 0):
    """field 0 open, 3 close; look back up to `back` minutes for a print."""
    m = mins(hm)
    for k in range(back + 1):
        x = leg.get(HM[m - k])
        if x:
            return float(x[field])
    return None


def strike_for(day: dict, spot: float, side: str, offset_pts: int) -> int:
    """ATM by nearest strike to spot; offset > 0 = in the money by that many points."""
    k = round(spot / 50) * 50
    return int(k - offset_pts if side == "CE" else k + offset_pts)


def trade(day: dict, side: str, K: int, entry_hm: str, exit_hm: str, stop_pct: float | None = None,
          target_pct: float | None = None, trail: tuple[float, float] | None = None):
    """Long one option K side from entry_hm's open to exit_hm's close; optional stop / target on the option price
    (checked on 1-min high / low after the entry minute; stop first if both). Returns rupees net or None."""
    leg = day["opt"].get((K, side))
    if not leg:
        return None
    o = leg_px(leg, entry_hm, 0)
    if o is None:
        o = leg_px(leg, entry_hm, 3, back=2)
    if o is None or o <= 1:
        return None
    buy = o + HALF
    out = None
    peak = buy
    for m in range(mins(entry_hm), mins(exit_hm) + 1):
        x = leg.get(HM[m])
        if not x:
            continue
        _, hi, lo, cl = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        if stop_pct is not None:
            lvl = buy * (1 - stop_pct)
            if trail and peak >= buy * (1 + trail[0]):
                lvl = max(lvl, buy + (peak - buy) * trail[1])
            if lo <= lvl and m > mins(entry_hm):
                out = lvl - HALF - 0.05 * max(0.0, buy - lvl)
                break
        if target_pct is not None and hi >= buy * (1 + target_pct) and m > mins(entry_hm):
            out = buy * (1 + target_pct) - HALF
            break
        peak = max(peak, hi)
    if out is None:
        cl = leg_px(leg, exit_hm, 3, back=10)
        if cl is None:
            return None
        out = cl - HALF
    out = max(0.05, out)
    ch = kite_nfo_charges([(buy, LOT, "buy"), (out, LOT, "sell")])["total"]
    return (out - buy) * LOT - ch


def stats(xs):
    if not xs:
        return (0, 0, 0, 0, 0)
    sd = pstdev(xs)
    t = mean(xs) / (sd / math.sqrt(len(xs))) if len(xs) > 1 and sd else 0.0
    return (mean(xs), t, sum(1 for x in xs if x > 0) / len(xs), median(xs), min(xs))


def fmt(s, n):
    return f"n {n:4d} avg ₹{s[0]:+6,.0f} t {s[1]:+4.1f} won {s[2]:4.0%} med ₹{s[3]:+6,.0f} worst ₹{s[4]:+7,.0f}"
