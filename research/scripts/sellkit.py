"""Option-selling backtest kit (doc/research/selling-search.md). Real NSE daily prices, NIFTY weekly expiries.

Data: data/nifty_opt_eod.pkl (close of every strike, nearest + next expiry) and data/nifty_opt_ohlc_wide.pkl (O/H/L/C,
nearest expiry). Trades: legs entered at a session's CLOSE (default) k sessions before their expiry, held to the expiry
close, per-leg stops checked on later sessions' highs (short legs) when O/H/L/C exists for that expiry, else on closes.
Fills: sell -1 pt, buy +1 pt; a stop that the open gapped through fills at the open + 1. Kite charges on every fill.
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT))
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

QTY, SLIP = 65, 1.0
SEARCH, VALID, FINAL = ("2019-01-01", "2022-12-31"), ("2023-01-01", "2024-12-31"), ("2025-01-01", "2026-12-31")


class Data:
    def __init__(self) -> None:
        eod = pickle.loads((ROOT / "data/nifty_opt_eod.pkl").read_bytes())["days"]
        ohlc = pickle.loads((ROOT / "data/nifty_opt_ohlc_wide.pkl").read_bytes())
        self.close: dict[str, dict[tuple[str, int, str], float]] = {}
        for d, rows in eod.items():
            m = {}
            for r in rows or []:
                px = r[3] if (r[5] or 0) > 0 and r[3] else r[4]
                if px and px > 0:
                    m[(r[0], int(r[1]), r[2])] = float(px)
            if m:
                self.close[d] = m
        self.ohlc: dict[str, dict[tuple[str, int, str], tuple[float, float, float, float]]] = {}
        for d, rows in ohlc.items():
            self.ohlc[d] = {(r[0], int(r[1]), r[2]): (float(r[3]), float(r[4]), float(r[5]), float(r[6]))
                            for r in rows or [] if r[3] and r[6] and r[3] > 0}
        bars = json.loads((ROOT / "data/kite_history/nifty_1m_long.json").read_text())["bars"]
        self.spot: dict[str, dict[str, float]] = {}
        for b in bars:
            d = b["t"][:10]
            x = self.spot.get(d)
            if x is None:
                self.spot[d] = {"o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"]}
            else:
                x["h"], x["l"], x["c"] = max(x["h"], b["h"]), min(x["l"], b["l"]), b["c"]
        vix_bars = json.loads((ROOT / "data/kite_history/vix_1m_long.json").read_text())["bars"]
        self.vix: dict[str, float] = {}
        for b in vix_bars:
            self.vix[b["t"][:10]] = b["c"]  # last print of the day = close
        self.sessions = sorted(d for d in self.close if d in self.spot)
        exps = set()
        for d in self.sessions:
            exps |= {k[0] for k in self.close[d]}
        self.expiries = sorted(e for e in exps if e in self.close and e in self.spot)

    def strikes(self, d: str, exp: str, typ: str) -> list[int]:
        return sorted(k for (e, k, t) in self.close.get(d, {}) if e == exp and t == typ)

    def nearest(self, d: str, exp: str, typ: str, target: float) -> int | None:
        ks = self.strikes(d, exp, typ)
        return min(ks, key=lambda k: abs(k - target)) if ks else None

    def session_before(self, exp: str, k: int) -> str | None:
        i = bisect_left(self.sessions, exp)
        if i >= len(self.sessions) or self.sessions[i] != exp or i - k < 0:
            return None
        return self.sessions[i - k]


@dataclass
class Leg:
    exp: str
    strike: int
    typ: str  # CE / PE
    sign: int  # -1 sold, +1 bought
    stop: float | None = None  # short legs: buy back once the price reaches entry * (1 + stop)


@dataclass
class Result:
    exp: str
    entry_day: str
    pnl: float
    credit: float  # net premium received per unit (sale - purchase), at fills
    stopped: int
    gapped: int
    margin: float
    legs: list = field(default_factory=list)


def run_trade(D: Data, entry_day: str, legs: list[Leg], margin: float, worse: float = 0.0, rich: float = 0.0,
              exit_day: str | None = None, pos_stop: float | None = None, take: float | None = None,
              at_open: bool = False) -> Result | None:
    """Enter all legs at entry_day's close (or its OPEN print with at_open: then pass `rich` for the measured gap
    between the open print and a real 09:16 sale); exit at exit_day's close (default: the legs' expiry)."""
    c0 = D.close.get(entry_day, {})
    o0 = D.ohlc.get(entry_day, {})
    px0 = []
    for L in legs:
        if at_open:
            bar = o0.get((L.exp, L.strike, L.typ))
            p = bar[0] if bar else None
        else:
            p = c0.get((L.exp, L.strike, L.typ))
        if p is None:
            return None
        px0.append(p)
    exp = legs[0].exp
    end = exit_day or exp
    days = [d for d in D.sessions if (entry_day <= d if at_open else entry_day < d) and d <= end]
    if not days or days[-1] != end:
        return None
    fills, pnl_pts, stopped, gapped = [], 0.0, 0, 0
    open_legs = []
    for L, p in zip(legs, px0):
        f = (p * (1 - rich) - SLIP) if L.sign < 0 else (p + SLIP)
        f = max(0.05, f)
        fills.append((f, QTY, "sell" if L.sign < 0 else "buy"))
        open_legs.append([L, p, f])
    credit = sum(f for L, p, f in open_legs if L.sign < 0) - sum(f for L, p, f in open_legs if L.sign > 0)
    closed = set()
    for d in days:
        cl = D.close.get(d, {})
        oh = D.ohlc.get(d, {})
        for i, (L, p, f) in enumerate(open_legs):
            if i in closed or L.sign > 0 or L.stop is None:
                continue
            lvl = p * (1 + L.stop)
            bar = oh.get((L.exp, L.strike, L.typ))
            px = None
            if bar:
                o, h = bar[0], bar[1]
                if o >= lvl and d != entry_day:
                    px, gapped = o + SLIP, gapped + 1
                elif h >= lvl:
                    px = lvl + worse * (lvl - p) + SLIP
            else:
                c = cl.get((L.exp, L.strike, L.typ))
                if c is not None and c >= lvl:
                    px = c + SLIP
            if px is not None:
                pnl_pts += f - px
                fills.append((px, QTY, "buy"))
                closed.add(i)
                stopped += 1
        # whole-position checks on the close (credit-based stop / profit take)
        if pos_stop is not None or take is not None:
            mark = 0.0
            ok = True
            for i, (L, p, f) in enumerate(open_legs):
                if i in closed:
                    continue
                c = cl.get((L.exp, L.strike, L.typ))
                if c is None:
                    ok = False
                    break
                mark += c * (-L.sign)  # cost to close: + for shorts
            if ok:
                open_pnl = credit - mark - sum(0 for _ in [])
                hit = (pos_stop is not None and open_pnl <= -pos_stop * credit) or \
                      (take is not None and open_pnl >= take * credit)
                if hit and d != end:
                    end = d
                    break
        if d == end:
            break
    cl = D.close.get(end, {})
    sp = D.spot.get(end, {}).get("c")
    for i, (L, p, f) in enumerate(open_legs):
        if i in closed:
            continue
        c = cl.get((L.exp, L.strike, L.typ))
        if c is None:  # no row on the expiry day: intrinsic at the close
            if sp is None:
                return None
            c = max(0.05, (sp - L.strike) if L.typ == "CE" else (L.strike - sp))
        if L.sign < 0:
            px = c + SLIP
            pnl_pts += f - px
            fills.append((px, QTY, "buy"))
        else:
            px = max(0.05, c - SLIP)
            pnl_pts += px - f
            fills.append((px, QTY, "sell"))
    pnl = pnl_pts * QTY - kite_nfo_charges(fills)["total"]
    return Result(exp, entry_day, pnl, credit, stopped, gapped, margin)


def tstat(xs):
    return mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 1 and pstdev(xs) else 0.0


def max_dd(xs):
    peak = cur = worst = 0.0
    for x in xs:
        cur += x
        peak = max(peak, cur)
        worst = min(worst, cur - peak)
    return worst


def stats(results: list[Result], period: tuple[str, str] | None = None) -> dict:
    rs = [r for r in results if r and (period is None or period[0] <= r.exp <= period[1])]
    xs = [r.pnl for r in rs]
    if len(xs) < 5:
        return {"n": len(xs)}
    by_y = defaultdict(float)
    for r in rs:
        by_y[r.exp[:4]] += r.pnl
    marg = mean(r.margin for r in rs)
    return {"n": len(xs), "avg": mean(xs), "t": tstat(xs), "won": sum(1 for x in xs if x > 0) / len(xs),
            "worst": min(xs), "worst4": min(sum(xs[i:i + 4]) for i in range(max(1, len(xs) - 3))),
            "dd": max_dd(xs), "per_lakh": mean(xs) / marg * 1e5, "years": dict(by_y), "margin": marg,
            "stops": sum(r.stopped for r in rs) / len(rs)}


def fmt(s: dict) -> str:
    if s.get("n", 0) < 5:
        return f"n {s.get('n', 0)}"
    return (f"n {s['n']:3d} avg ₹{s['avg']:6,.0f} t {s['t']:4.1f} won {s['won']:.0%} worst ₹{s['worst']:7,.0f} "
            f"dd ₹{s['dd']:8,.0f} per₹1L ₹{s['per_lakh']:5,.0f}")
