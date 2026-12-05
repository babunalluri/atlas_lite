#!/usr/bin/env python3
"""Offline check of the model vote exit candidates on REAL 1-minute NIFTY option prices (HF minute data, Aug 2023 -
Jul 2026; operator 4 Dec 2026: "yes, run the offline check").

FROZEN before running.
- The real PaperModelVote code (StopVote from vote_exits.py), called each minute at second 3 with today's closed 1-min
  NIFTY candles (HF index OHLC). ATM = synthetic forward (nearest-spot strike + CE - PE, rounded to 50) from the last
  closed minute, as the live books. Quotes: the option's last 1-min close at or before the previous minute (up to 5 min
  back), bid = close - 0.5, ask = close + 0.5. Nearest weekly expiry only (the cache). Kite charges, 1 lot (65).
- Books: aggressive copy (top 20%, no hurdle, may re-enter) and main (top 10% + hurdle, flat after a trail sale).
- Variants: base (today's exits), opt25 (sell when bid <= 75% of the buy), nifty60 (NIFTY 60 pts against).
- Periods: 2023-08..2024-12 (inside the models' training years: shown, not judged), 2025 (the models' early-stop year),
  2026-01..2026-07 (unseen by the models).
PRIMARY (the only one that can change the book): aggressive copy opt25 vs base. PASS if it beats base in BOTH 2025 and
2026 on total P&L, AND the per-day difference over 2025+2026 has t >= 2.
"""

from __future__ import annotations

import math
import pickle
import statistics
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/scripts"))

from vote_exits import StopVote  # noqa: E402

from atlas_lite.paper_model_vote import AGGR_CONF_CUT, AGGR_FLAT_AFTER_TRAIL, AGGR_NAME, AGGR_STRATEGY, VoteModels  # noqa: E402

H = ROOT / "data/hf_options"
HALF = 0.5
VARIANTS = {"base": {}, "opt25": {"opt_stop": 0.25}, "nifty60": {"nifty_stop": 60.0}}
PERIODS = {"2023-24 (train)": ("2023-08-01", "2024-12-31"), "2025 (early stop)": ("2025-01-01", "2025-12-31"),
           "2026 (unseen)": ("2026-01-01", "2026-07-31")}


def mins(hm: str) -> int:
    return int(hm[:2]) * 60 + int(hm[3:5])


def hm_of(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


class Quotes:
    def __init__(self, opt: dict) -> None:
        self.opt, self.at = opt, "09:15"

    def get(self, sym: str):
        try:
            k, typ = sym.split(":")[1].split("_")
            leg = self.opt.get((int(k), typ))
        except (ValueError, IndexError):
            return None
        if not leg:
            return None
        m = mins(self.at)
        for back in range(1, 7):
            x = leg.get(hm_of(m - back))
            if x:
                c = float(x[3])
                return {"last_price": c, "bid": max(0.05, c - HALF), "ask": c + HALF}
        return None


def forward_atm(day: dict, spot: float, hm: str, q: Quotes) -> int | None:
    k0 = round(spot / 50) * 50
    q.at = hm
    ce, pe = q.get(f"X:{k0}_CE"), q.get(f"X:{k0}_PE")
    if not ce or not pe:
        return k0
    return int(round((k0 + ce["last_price"] - pe["last_price"]) / 50) * 50)


def run_day(day: str, ohlc: list, dd: dict) -> dict[tuple[str, str], float]:
    tmp = Path(tempfile.mkdtemp())
    books: dict[tuple[str, str], StopVote] = {}
    for var, kw in VARIANTS.items():
        books[("aggr", var)] = StopVote(path=tmp / f"a_{var}.jsonl", strategy=AGGR_STRATEGY, name=AGGR_NAME,
                                        conf_cut=AGGR_CONF_CUT, hurdle_min_share=None,
                                        flat_after_trail=AGGR_FLAT_AFTER_TRAIL, models=MODELS_A, **kw)
        books[("main", var)] = StopVote(path=tmp / f"m_{var}.jsonl", models=MODELS_M, **kw)
    q = Quotes(dd["opt"])
    bars = [{"t": f"{day} {hm}", "o": o, "h": h, "l": lo, "c": c} for hm, o, h, lo, c in ohlc]
    by_hm = {b["t"][11:16]: b for b in bars}
    for m in range(mins("09:16"), mins("15:14") + 1):
        hm = hm_of(m)
        closed = [b for b in bars if b["t"][11:16] < hm]
        if not closed:
            continue
        last = closed[-1]
        atm = forward_atm(dd, float(last["c"]), hm, q)
        feed = {"atm": atm, "ce_symbol": f"X:{atm}_CE", "pe_symbol": f"X:{atm}_PE", "bars_today": closed,
                "spot": float(last["c"]), "expiry": None}
        now = datetime.fromisoformat(f"{day}T{hm}:03+05:30")
        q.at = hm
        for b in books.values():
            b.on_frame(now=now, feed=feed, book=q)
    _ = by_hm
    return {k: b.realized for k, b in books.items()}


MODELS_A = VoteModels()
MODELS_A.conf_cut = float(AGGR_CONF_CUT)
MODELS_M = VoteModels()


def main() -> None:
    ohlc = pickle.loads((H / "_nifty_index_ohlc.pkl").read_bytes())
    print("loading option cache ...", flush=True)
    days = pickle.loads((H / "_nifty_days_full.pkl").read_bytes())
    todo = sorted(d for d in days if d in ohlc and ohlc[d] and ohlc[d][0][0] == "09:15")
    print(f"{len(todo)} days {todo[0]} .. {todo[-1]}", flush=True)
    res: dict[str, dict] = {}
    for i, d in enumerate(todo):
        try:
            res[d] = run_day(d, ohlc[d], days[d])
        except Exception as exc:  # noqa: BLE001
            print(d, "skipped", type(exc).__name__, exc, flush=True)
        if i % 50 == 0:
            print(f"  {i}/{len(todo)} {d}", flush=True)
    pickle.dump(res, open(ROOT / "research/scripts/vote_exits_offline.pkl", "wb"))
    for bk in ("aggr", "main"):
        print(f"\n{bk}:")
        for pname, (a, b) in PERIODS.items():
            ds = [d for d in res if a <= d <= b]
            if not ds:
                continue
            base = [res[d][(bk, "base")] for d in ds]
            for var in VARIANTS:
                xs = [res[d][(bk, var)] for d in ds]
                diff = [x - y for x, y in zip(xs, base)]
                sd = statistics.pstdev(diff)
                t = statistics.mean(diff) / (sd / math.sqrt(len(diff))) if sd else 0.0
                print(f"  {pname:18} {var:8} days {len(ds):3d} total ₹{sum(xs):+10,.0f} avg ₹{statistics.mean(xs):+6,.0f}/day "
                      f"median ₹{statistics.median(xs):+6,.0f} worst ₹{min(xs):+8,.0f} | vs base ₹{sum(diff):+9,.0f} t {t:+.1f}")
    ds = [d for d in res if "2025-01-01" <= d <= "2026-07-31"]
    diff = [res[d][("aggr", "opt25")] - res[d][("aggr", "base")] for d in ds]
    t = statistics.mean(diff) / (statistics.pstdev(diff) / math.sqrt(len(diff)))
    y25 = sum(res[d][("aggr", "opt25")] - res[d][("aggr", "base")] for d in ds if d < "2026")
    y26 = sum(res[d][("aggr", "opt25")] - res[d][("aggr", "base")] for d in ds if d >= "2026")
    ok = y25 > 0 and y26 > 0 and t >= 2
    print(f"\nPRIMARY aggr opt25 vs base: 2025 ₹{y25:+,.0f}, 2026 ₹{y26:+,.0f}, 2025+26 day-diff t {t:+.2f} -> "
          f"{'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
