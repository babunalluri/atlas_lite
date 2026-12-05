#!/usr/bin/env python3
"""Squeeze -> big move? Buy the ATM straddle after a volatility squeeze (scratchpad only, no book, no deploy).

FROZEN before any run (2 Dec 2026, operator asked "any indicator that finds a big move either way?").

SIGNALS (all known before day D's open, from NIFTY daily bars up to D-1, built from the 1-min file):
  NR7      D-1's high-low range is the smallest of the last 7 sessions
  NR4ID    D-1 is an inside day (high <= prior high, low >= prior low) and the smallest range of the last 4
  BBSQ     Bollinger bandwidth (20 closes, 2 sd) on D-1 in the lowest 10% of its own previous 120 sessions
  ATRSQ    ATR(5) / ATR(50) on D-1 below 0.70 (true range, simple means)
TRADE: day D, nearest-expiry ATM CE + PE (strike nearest NIFTY's 09:15 open) bought at the NSE option open + 0.5 pt,
  sold at the close - 0.5 pt (floor 0.05), 1 lot (65) each, Kite NFO charges per leg. Same data and fills as every
  EOD option study here (scratchpad/event_buy.py). Option open prints can be stale: real fills would be worse.
  Expiry days are included (the straddle is cheapest there) and also reported separately.
CONTROL: the same straddle on every day (baseline).
PASS BAR (per signal, decided on these numbers only): net > 0 AND t >= 2 in BOTH 2019-22 and 2023-26, n >= 30 each,
  AND the signal's average beats the all-days average in both halves.
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT))
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

QTY, SLIP = 65, 0.5


def daily_bars() -> list[dict]:
    bars = json.loads((ROOT / "data/kite_history/nifty_1m_long.json").read_text())["bars"]
    by: dict[str, dict] = {}
    for b in bars:
        d = b["t"][:10]
        x = by.get(d)
        if x is None:
            by[d] = {"d": d, "o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"]}
        else:
            x["h"], x["l"], x["c"] = max(x["h"], b["h"]), min(x["l"], b["l"]), b["c"]
    return [by[k] for k in sorted(by)]


def leg_pnl(o: float, c: float) -> float:
    buy, sell = max(0.05, o + SLIP), max(0.05, c - SLIP)
    ch = kite_nfo_charges([(buy, QTY, "buy"), (sell, QTY, "sell")])["total"]
    return (sell - buy) * QTY - ch


def tstat(xs: list[float]) -> float:
    if len(xs) < 2 or pstdev(xs) == 0:
        return 0.0
    return mean(xs) / (pstdev(xs) / math.sqrt(len(xs)))


def main() -> None:
    days = daily_bars()
    opt = pickle.loads((ROOT / "data/nifty_opt_ohlc_wide.pkl").read_bytes())
    sig: dict[str, set[str]] = defaultdict(set)
    rng = [x["h"] - x["l"] for x in days]
    trs = [rng[0]] + [max(days[i]["h"], days[i - 1]["c"]) - min(days[i]["l"], days[i - 1]["c"]) for i in range(1, len(days))]
    bw: list[float | None] = []
    for i in range(len(days)):
        cl = [x["c"] for x in days[max(0, i - 19): i + 1]]
        bw.append(4 * pstdev(cl) / mean(cl) if len(cl) == 20 else None)
    for i in range(50, len(days) - 1):  # signal on day i (= D-1), trade on day i+1 (= D)
        D = days[i + 1]["d"]
        if rng[i] == min(rng[i - 6: i + 1]):
            sig["NR7"].add(D)
        if days[i]["h"] <= days[i - 1]["h"] and days[i]["l"] >= days[i - 1]["l"] and rng[i] == min(rng[i - 3: i + 1]):
            sig["NR4ID"].add(D)
        past = [b for b in bw[max(0, i - 120): i] if b is not None]
        if bw[i] is not None and len(past) >= 100 and sum(1 for b in past if b < bw[i]) <= 0.10 * len(past):
            sig["BBSQ"].add(D)
        if mean(trs[i - 4: i + 1]) / mean(trs[i - 49: i + 1]) < 0.70:
            sig["ATRSQ"].add(D)

    trades: dict[str, dict] = {}
    skipped = 0
    for x in days[51:]:
        rows = opt.get(x["d"])
        if not rows:
            skipped += 1
            continue
        ce = {r[1]: r for r in rows if r[2] == "CE" and r[3] and r[6]}
        pe = {r[1]: r for r in rows if r[2] == "PE" and r[3] and r[6]}
        ks = set(ce) & set(pe)
        if not ks:
            skipped += 1
            continue
        k = min(ks, key=lambda s: abs(s - x["o"]))
        if abs(k - x["o"]) > 100:
            skipped += 1
            continue
        pnl = leg_pnl(ce[k][3], ce[k][6]) + leg_pnl(pe[k][3], pe[k][6])
        trades[x["d"]] = {"pnl": pnl, "expiry": ce[k][0] == x["d"],
                          "move": abs(x["c"] - x["o"]), "range": x["h"] - x["l"]}

    def half(d: str) -> str:
        return "2019-22" if d < "2023" else "2023-26"

    def report(name: str, ds: set[str] | None, base: dict | None) -> dict:
        sel = {d: t for d, t in trades.items() if ds is None or d in ds}
        out = {}
        for h in ("2019-22", "2023-26"):
            xs = [t["pnl"] for d, t in sel.items() if half(d) == h]
            mv = [t["range"] for d, t in sel.items() if half(d) == h]
            out[h] = {"n": len(xs), "tot": sum(xs), "avg": mean(xs) if xs else 0.0, "t": tstat(xs),
                      "rng": mean(mv) if mv else 0.0}
        ok = all(out[h]["n"] >= 30 and out[h]["tot"] > 0 and out[h]["t"] >= 2 for h in out)
        if base:
            ok = ok and all(out[h]["avg"] > base[h]["avg"] for h in out)
        line = " | ".join(f"{h}: n {o['n']:4d} avg ₹{o['avg']:7.0f} t {o['t']:5.1f} tot ₹{o['tot']:10,.0f} "
                          f"day range {o['rng']:4.0f}" for h, o in out.items())
        verdict = "" if ds is None else ("PASS" if ok else "FAIL")
        print(f"{verdict:4} {name:22} {line}")
        return out

    print(f"days with a straddle: {len(trades)} (skipped {skipped}); 2019-04 .. 2026-11\n")
    base = report("all days (control)", None, None)
    for s in ("NR7", "NR4ID", "BBSQ", "ATRSQ"):
        report(s, sig[s], base)
    print("\nexpiry days only:")
    exp = {d for d, t in trades.items() if t["expiry"]}
    base_e = report("all expiry days", exp, None)
    for s in ("NR7", "NR4ID", "BBSQ", "ATRSQ"):
        report(s + " on expiry", sig[s] & exp, base_e)
    print("\nnon-expiry days only:")
    nexp = set(trades) - exp
    base_n = report("all non-expiry days", nexp, None)
    for s in ("NR7", "NR4ID", "BBSQ", "ATRSQ"):
        report(s + " non-expiry", sig[s] & nexp, base_n)


if __name__ == "__main__":
    main()
