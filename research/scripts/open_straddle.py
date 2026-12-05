#!/usr/bin/env python3
"""Opening long straddle 09:15 -> 09:25 at the strike where CE ~= PE (scratchpad only, no book, no deploy).

FROZEN before any run (2 Dec 2026 evening, operator's idea).
DATA: the recorder's depth tape (data/recordings/depth-DAY.jsonl[.gz]): NIFTY ATM-1 / ATM / ATM+1 CE and PE, real best
  bid / ask several times a second, every recorded day (5 Oct - 1 Dec 2026, 42 days).
RULE: at entry time E, among the strikes whose CE and PE both have a two-sided quote, take the one with the smallest
  |CE mid - PE mid| (the "CE = PE" strike). Buy 1 lot (65) of each at the ASK at E; sell both at the BID at exit X
  (latest quote at or before X). Kite NFO charges per leg.
PRIMARY: E = first two-sided quote at/after 09:15:00, X = 09:25:00.
  Variants (context only): E 09:15:30 / 09:16:00, X 09:20 / 09:30.
Also printed: the same trade at mid prices (no spread) and the NIFTY move, to show cost vs move.
PASS BAR (primary only): total > 0, t >= 2, and positive in both halves of the days (first 21 / last 21).
Caveat: 42 days is a small sample; a pass would only earn a paper book, not money.

SHORT MODE (--short), FROZEN 2 Dec 2026 evening before running (operator's idea): same strike choice at E, SELL 1 lot of
  each at the BID at E, BUY BACK at the ASK at X. No stop (pure hold, as asked). PRIMARY: E = first quote at the open,
  X = 10:15. Variants (context): E 09:16 / 09:20, X 09:45 / 10:45. Same pass bar. Expiry days marked. Margin for 1 lot
  short straddle ~Rs 1.5-2 lakh (not modelled).
"""

from __future__ import annotations

import bisect
import gzip
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from zoneinfo import ZoneInfo

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT))
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
REC = ROOT / "data/recordings"
QTY = 65


def load(day: str):
    p = REC / f"depth-{day}.jsonl.gz"
    fh = gzip.open(p, "rt") if p.exists() else open(REC / f"depth-{day}.jsonl")
    q: dict[str, tuple[list[int], list[tuple[float, float]]]] = {}
    meta: dict[str, tuple[int, str]] = {}  # symbol -> (strike, CE/PE)
    spot_t, spot_v = [], []
    for line in fh:
        r = json.loads(line)
        if r.get("index", "nifty") != "nifty" or r.get("leg") == "held":
            continue
        t = int(r["ts_ms"])
        if r.get("spot"):
            spot_t.append(t)
            spot_v.append(float(r["spot"]))
        if not (r.get("bid") and r.get("ask")):
            continue
        s = r["symbol"]
        meta[s] = (int(r["strike"]), "CE" if s.endswith("CE") else "PE")
        ts, vs = q.setdefault(s, ([], []))
        ts.append(t)
        vs.append((float(r["bid"]), float(r["ask"])))
    fh.close()
    return q, meta, (spot_t, spot_v)


FALLBACK_SPREAD = 0.5  # pts added (buy) / taken off (sell) when the exit price comes from the structure tape's LTP


def load_structure(day: str) -> dict[str, list[tuple[int, float, float]]]:
    """hm -> [(strike, ce, pe)] from the once-a-minute structure tape (ATM, +-50/100/250)."""
    p = REC / f"structure-{day}.jsonl.gz"
    if not p.exists():
        return {}
    out: dict[str, list[tuple[int, float, float]]] = {}
    with gzip.open(p, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            rows = [(int(r["atm"]), r.get("ce"), r.get("pe"))]
            rows += [(int(w["strike"]), w.get("ce"), w.get("pe")) for w in (r.get("wings") or {}).values()]
            out[r["hm"]] = sorted((k, float(c), float(pp)) for k, c, pp in rows if c and pp)
    return out


def struct_px(st, hm: str, k: int, side: str) -> float | None:
    """LTP of strike k at minute hm; between two recorded strikes: linear in strike."""
    rows = st.get(hm)
    if not rows:
        return None
    j = 1 if side == "CE" else 2
    for r in rows:
        if r[0] == k:
            return r[j]
    lo = [r for r in rows if r[0] < k]
    hi = [r for r in rows if r[0] > k]
    if not lo or not hi:
        return None
    a, b = lo[-1], hi[0]
    return a[j] + (b[j] - a[j]) * (k - a[0]) / (b[0] - a[0])


def at(series, t: int, max_age_ms: int = 60_000):
    ts, vs = series
    i = bisect.bisect_right(ts, t) - 1
    return vs[i] if i >= 0 and t - ts[i] <= max_age_ms else None


def ms(day: str, hms: str) -> int:
    return int(datetime.fromisoformat(f"{day}T{hms}+05:30").timestamp() * 1000)


def trade(day, q, meta, spot, st, e_hms: str, x_hms: str, short: bool = False):
    e, x = ms(day, e_hms), ms(day, x_hms)
    if e_hms == "09:15:00":  # first two-sided quote at/after the open
        firsts = [ts[bisect.bisect_left(ts, e)] for ts, _ in q.values() if bisect.bisect_left(ts, e) < len(ts)]
        if not firsts:
            return None
        e = min(firsts) + 500  # half a second for both legs to show
    by_k: dict[int, dict[str, tuple[float, float]]] = {}
    for s, (k, side) in meta.items():
        v = at(q[s], e, 5_000)
        if v:
            by_k.setdefault(k, {})[side] = (v, s)
    cands = [(abs((d["CE"][0][0] + d["CE"][0][1]) / 2 - (d["PE"][0][0] + d["PE"][0][1]) / 2), k, d)
             for k, d in by_k.items() if "CE" in d and "PE" in d]
    if not cands:
        return None
    gap, k, d = min(cands)
    out_ce, out_pe = at(q[d["CE"][1]], x), at(q[d["PE"][1]], x)
    fb = 0
    for side in ("CE", "PE"):  # the strike left the depth tape (NIFTY moved): price it from the structure tape
        if (out_ce if side == "CE" else out_pe) is None:
            px = struct_px(st, x_hms[:5], k, side)
            if px is None:
                return None
            v = (max(0.05, px - FALLBACK_SPREAD), px + FALLBACK_SPREAD)
            fb += 1
            if side == "CE":
                out_ce = v
            else:
                out_pe = v
    (ce_b, ce_a), (pe_b, pe_a) = d["CE"][0], d["PE"][0]
    if short:  # sell at the bid now, buy back at the ask at X
        ch = kite_nfo_charges([(ce_b, QTY, "sell"), (out_ce[1], QTY, "buy"), (pe_b, QTY, "sell"), (out_pe[1], QTY, "buy")])
        pnl = ((ce_b - out_ce[1]) + (pe_b - out_pe[1])) * QTY - ch["total"]
    else:
        ch = kite_nfo_charges([(ce_a, QTY, "buy"), (out_ce[0], QTY, "sell"), (pe_a, QTY, "buy"), (out_pe[0], QTY, "sell")])
        pnl = ((out_ce[0] - ce_a) + (out_pe[0] - pe_a)) * QTY - ch["total"]
    mid = (((out_ce[0] + out_ce[1]) - (ce_a + ce_b)) / 2 + ((out_pe[0] + out_pe[1]) - (pe_a + pe_b)) / 2) * QTY
    s0, s1 = at(spot, e), at(spot, x)
    if short:
        mid = -mid
    return {"k": k, "gap": gap, "cost": ce_a + pe_a, "spread": (ce_a - ce_b) + (pe_a - pe_b), "pnl": pnl, "mid": mid,
            "move": abs(s1 - s0) if s0 and s1 else None, "fb": fb}


def tstat(xs):
    return mean(xs) / (pstdev(xs) / math.sqrt(len(xs))) if len(xs) > 1 and pstdev(xs) else 0.0


def main() -> None:
    days = sorted({p.name[6:16] for p in REC.glob("depth-2026-*.jsonl*")})
    data = {d: (*load(d), load_structure(d)) for d in days}
    short = "--short" in sys.argv
    runs = [("09:15:00", "10:15:00", True), ("09:15:00", "09:45:00", False), ("09:15:00", "10:45:00", False),
            ("09:16:00", "10:15:00", False), ("09:20:00", "10:15:00", False)] if short else [("09:15:00", "09:25:00", True), ("09:15:00", "09:20:00", False), ("09:15:00", "09:30:00", False),
            ("09:15:30", "09:25:00", False), ("09:16:00", "09:25:00", False)]
    for e, x, primary in runs:
        rows = {d: trade(d, *data[d], e, x, short) for d in days}
        ok = [(d, r) for d, r in rows.items() if r]
        xs = [r["pnl"] for _, r in ok]
        h1, h2 = xs[: len(xs) // 2], xs[len(xs) // 2:]
        verdict = ""
        if primary:
            verdict = "PASS" if sum(xs) > 0 and tstat(xs) >= 2 and sum(h1) > 0 and sum(h2) > 0 else "FAIL"
        mv = [r["move"] for _, r in ok if r["move"] is not None]
        print(f"{verdict:4} entry {e} exit {x}: days {len(ok)} | net ₹{sum(xs):,.0f} avg ₹{mean(xs):,.0f} t {tstat(xs):.1f} "
              f"win {sum(1 for v in xs if v > 0)}/{len(xs)} | halves ₹{sum(h1):,.0f} / ₹{sum(h2):,.0f} | at mid (no spread, "
              f"no charges) avg ₹{mean(r['mid'] for _, r in ok):,.0f} | straddle ₹{mean(r['cost'] for _, r in ok):.0f} pts, "
              f"spread paid {mean(r['spread'] for _, r in ok):.1f} pts | |NIFTY move| {mean(mv):.0f} pts | "
              f"exits priced from the structure tape: {sum(1 for _, r in ok if r['fb'])} days")
        if primary:
            for d, r in ok:
                print(f"    {d} K {r['k']} CE-PE gap {r['gap']:5.1f} cost {r['cost']:6.1f} spread {r['spread']:4.1f} "
                      f"move {r['move'] or 0:5.0f}  P&L ₹{r['pnl']:8,.0f}" + ("  (exit from structure)" if r["fb"] else ""))


if __name__ == "__main__":
    main()
