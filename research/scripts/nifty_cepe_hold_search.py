#!/usr/bin/env python3
"""NIFTY CE/PE buy edge search — full intraday hold sweep.

Same clean slate as nifty_cepe_scalp_search.py:
  NIFTY only · intraday · CE(+1)/PE(−1) · train 2019–22 / test 2023–26 once.

HOLDS: 1, 2, 3, 5, 10, 15, 30, 45, 60, 90, 120 minutes, plus 'eod'
  (exit at last same-session 1m bar ≤ 15:15). Flat same session; no overnight.

FROZEN PASS BAR
  mean ≥ +10 NIFTY pts AND t ≥ 2 AND n ≥ 100 on BOTH train and test.
  (ATM buy cost hurdle.) For holds ≤ 5m also report a soft screen at ≥4 pts
  (cost floor) — PASS label still requires ≥10.

Train ranks candidates; test decides pass. Report best train-pick even if fail.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "kite_history" / "nifty_1m_long.json"
TRAIN_END = date(2022, 12, 31)
MIN_PTS = 10.0
MIN_PTS_SHORT = 4.0  # soft screen only for holds ≤ 5
MIN_T = 2.0
MIN_N = 100
# positive ints = minutes; 0 = hold to 15:15 same day
HOLDS: tuple[int, ...] = (1, 2, 3, 5, 10, 15, 30, 45, 60, 90, 120, 0)


@dataclass
class Bar:
    t: datetime
    o: float
    h: float
    l: float
    c: float


def load() -> list[Bar]:
    raw = json.loads(DATA.read_text())["bars"]
    return [
        Bar(datetime.strptime(b["t"], "%Y-%m-%d %H:%M"), float(b["o"]), float(b["h"]), float(b["l"]), float(b["c"]))
        for b in raw
    ]


def tstat(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    sd = pstdev(xs)
    if sd < 1e-12:
        return 0.0
    return mean(xs) / (sd / math.sqrt(len(xs)))


def half(d: date) -> str:
    return "train" if d <= TRAIN_END else "test"


def session_ok(a: Bar, b: Bar) -> bool:
    return a.t.date() == b.t.date()


def day_opens(bars: list[Bar]) -> dict[date, float]:
    out: dict[date, float] = {}
    for b in bars:
        d = b.t.date()
        if d not in out and b.t.hour == 9 and b.t.minute == 15:
            out[d] = b.o
    return out


def agg(bars: list[Bar], minutes: int) -> list[tuple[int, Bar]]:
    out: list[tuple[int, Bar]] = []
    bucket: list[Bar] = []
    idxs: list[int] = []
    cur = None
    for i, b in enumerate(bars):
        mins = b.t.hour * 60 + b.t.minute
        if mins < 9 * 60 + 15 or mins > 15 * 60 + 29:
            continue
        slot = ((mins - (9 * 60 + 15)) // minutes) * minutes
        key = (b.t.date(), slot)
        if cur is None:
            cur = key
        if key != cur:
            if bucket:
                out.append(
                    (
                        idxs[-1],
                        Bar(bucket[-1].t, bucket[0].o, max(x.h for x in bucket), min(x.l for x in bucket), bucket[-1].c),
                    )
                )
            bucket, idxs, cur = [b], [i], key
        else:
            bucket.append(b)
            idxs.append(i)
    if bucket:
        out.append(
            (idxs[-1], Bar(bucket[-1].t, bucket[0].o, max(x.h for x in bucket), min(x.l for x in bucket), bucket[-1].c))
        )
    return out


def _eod_index(bars: list[Bar], i: int) -> int | None:
    """Index of 15:15 bar same day as bars[i], else last same-day bar ≤ 15:15."""
    d = bars[i].t.date()
    best = None
    for j in range(i + 1, len(bars)):
        if bars[j].t.date() != d:
            break
        mins = bars[j].t.hour * 60 + bars[j].t.minute
        if mins <= 15 * 60 + 15:
            best = j
            if mins == 15 * 60 + 15:
                return j
        else:
            break
    return best


def simulate(bars: list[Bar], entries: list[tuple[int, int]], hold: int) -> dict[str, list[float]]:
    """hold=0 means exit at 15:15 same day (intraday eod)."""
    entries = sorted(entries, key=lambda x: x[0])
    out: dict[str, list[float]] = {"train": [], "test": []}
    busy = -1
    n = len(bars)
    for i, direction in entries:
        if i < busy:
            continue
        entry_mins = bars[i].t.hour * 60 + bars[i].t.minute
        if hold == 0:
            if entry_mins >= 15 * 60 + 14:
                continue
            j = _eod_index(bars, i)
            if j is None:
                continue
        else:
            if entry_mins > 15 * 60 + 15 - hold:
                continue
            j = i + hold
            if j >= n or not session_ok(bars[i], bars[j]):
                continue
        out[half(bars[i].t.date())].append((bars[j].c - bars[i].c) * direction)
        busy = j
    return out


def score(moves: dict[str, list[float]]) -> dict:
    body = {}
    for h in ("train", "test"):
        xs = moves[h]
        body[h] = {
            "n": len(xs),
            "mean": mean(xs) if xs else 0.0,
            "t": tstat(xs),
            "hit": (sum(1 for x in xs if x > 0) / len(xs)) if xs else 0.0,
        }
    body["pass"] = (
        body["train"]["n"] >= MIN_N
        and body["test"]["n"] >= MIN_N
        and body["train"]["mean"] >= MIN_PTS
        and body["test"]["mean"] >= MIN_PTS
        and body["train"]["t"] >= MIN_T
        and body["test"]["t"] >= MIN_T
    )
    tr = body["train"]
    body["train_rank"] = tr["mean"] * max(0.0, min(tr["t"], 5.0)) if tr["n"] >= MIN_N else -1e9
    return body


def main() -> int:
    print("Loading …", flush=True)
    bars = load()
    opens = day_opens(bars)
    setups: list[tuple[str, int, list[tuple[int, int]]]] = []

    def hold_label(h: int) -> str:
        return "eod" if h == 0 else f"{h}m"

    signals: list[tuple[str, list[tuple[int, int]]]] = []

    # 1m momentum / fade / breakout (skip n=1 mom/fade — ~600k signals × 12 holds)
    for n in (3, 5, 10, 15, 30):
        mom, fade, brk = [], [], []
        for i in range(n, len(bars)):
            if bars[i].t.date() != bars[i - n].t.date():
                continue
            diff = bars[i].c - bars[i - n].c
            if abs(diff) > 1e-9:
                mom.append((i, 1 if diff > 0 else -1))
                fade.append((i, -1 if diff > 0 else 1))
            window = bars[i - n : i]
            hi, lo = max(x.h for x in window), min(x.l for x in window)
            if bars[i].c > hi:
                brk.append((i, +1))
            elif bars[i].c < lo:
                brk.append((i, -1))
        signals.append((f"1m_mom_{n}", mom))
        signals.append((f"1m_fade_{n}", fade))
        signals.append((f"1m_break_{n}", brk))

    for tf in (5, 15, 30, 60):
        ag = agg(bars, tf)
        mom, fade = [], []
        for i1m, b in ag:
            if b.c > b.o:
                mom.append((i1m, +1))
                fade.append((i1m, -1))
            elif b.c < b.o:
                mom.append((i1m, -1))
                fade.append((i1m, +1))
        signals.append((f"{tf}m_close_dir", mom))
        signals.append((f"{tf}m_close_fade", fade))

    for hh, mm in ((9, 45), (10, 0), (10, 30), (11, 0), (12, 0), (13, 0), (14, 0)):
        for thr in (0.25, 0.5, 0.75, 1.0):
            ents = []
            for i, b in enumerate(bars):
                if b.t.hour != hh or b.t.minute != mm:
                    continue
                o = opens.get(b.t.date())
                if not o:
                    continue
                pct = (b.c - o) / o * 100.0
                if pct >= thr:
                    ents.append((i, +1))
                elif pct <= -thr:
                    ents.append((i, -1))
            signals.append((f"vs_open_{hh:02d}{mm:02d}_{thr:g}pct", ents))

    or_hi: dict[date, float] = {}
    or_lo: dict[date, float] = {}
    for b in bars:
        d = b.t.date()
        mins = b.t.hour * 60 + b.t.minute
        if 9 * 60 + 15 <= mins <= 9 * 60 + 29:
            or_hi[d] = max(or_hi.get(d, -1e18), b.h)
            or_lo[d] = min(or_lo.get(d, 1e18), b.l)
    orb: list[tuple[int, int]] = []
    fired: set[date] = set()
    for i, b in enumerate(bars):
        d = b.t.date()
        if d in fired or d not in or_hi:
            continue
        mins = b.t.hour * 60 + b.t.minute
        if mins < 9 * 60 + 30:
            continue
        if b.c > or_hi[d]:
            orb.append((i, +1))
            fired.add(d)
        elif b.c < or_lo[d]:
            orb.append((i, -1))
            fired.add(d)
    signals.append(("orb_0930", orb))

    for tf in (15, 30):
        ag = agg(bars, tf)
        sol, crow = [], []
        for k in range(2, len(ag)):
            (_i0, a), (_i1, b), (i2, c) = ag[k - 2], ag[k - 1], ag[k]
            if a.t.date() != c.t.date():
                continue
            if a.c > a.o and b.c > b.o and c.c > c.o and b.c > a.c and c.c > b.c:
                sol.append((i2, +1))
            if a.c < a.o and b.c < b.o and c.c < c.o and b.c < a.c and c.c < b.c:
                crow.append((i2, -1))
        signals.append((f"{tf}m_soldiers", sol))
        signals.append((f"{tf}m_crows", crow))

    for name, ents in signals:
        for hold in HOLDS:
            setups.append((name, hold, ents))

    print(f"{len(setups)} cells ({len(signals)} signals × {len(HOLDS)} holds) …", flush=True)
    rows = []
    for idx, (name, hold, ents) in enumerate(setups, 1):
        if len(ents) < 50:
            continue
        if idx % 50 == 0:
            print(f"  … {idx}/{len(setups)}", flush=True)
        sc = score(simulate(bars, ents, hold))
        rows.append({"name": name, "hold": hold, **sc})

    passed = [r for r in rows if r["pass"]]
    ranked = sorted(
        [r for r in rows if r["train"]["n"] >= MIN_N and r["test"]["n"] >= 50],
        key=lambda r: r["train_rank"],
        reverse=True,
    )

    print("=" * 72)
    print(
        "NIFTY CE/PE — intraday holds "
        f"{[hold_label(h) for h in HOLDS]} | PASS ≥{MIN_PTS}pt t≥{MIN_T} n≥{MIN_N} both halves"
    )
    print(f"scored {len(rows)}  PASS {len(passed)}")
    print("=" * 72)

    def show(tag: str, r: dict) -> None:
        tr, te = r["train"], r["test"]
        print(
            f"[{tag}] {r['name']:28} hold={hold_label(r['hold']):4}  "
            f"train n={tr['n']:5} +{tr['mean']:6.1f}pt t={tr['t']:5.2f} hit={tr['hit']:.0%} | "
            f"test n={te['n']:5} +{te['mean']:6.1f}pt t={te['t']:5.2f} hit={te['hit']:.0%}"
        )

    if passed:
        for r in sorted(passed, key=lambda x: x["test"]["mean"], reverse=True)[:15]:
            show("PASS", r)
    else:
        print("No setup passed.")

    print("\nTop 12 by TRAIN rank:")
    for i, r in enumerate(ranked[:12]):
        show("BEST" if i == 0 else "info", r)

    # best per hold on test among train-ranked top that have test n
    print("\nBest train-pick per hold (and its TEST):")
    for hold in HOLDS:
        sub = [r for r in ranked if r["hold"] == hold]
        if not sub:
            continue
        r = sub[0]
        te = r["test"]
        rough = 0.5 * te["mean"] * 65 - 90
        print(
            f"  hold {hold_label(hold):4}: {r['name']} → test +{te['mean']:.1f}pt t={te['t']:.2f} "
            f"hit={te['hit']:.0%} ≈ ₹{rough:.0f}/opt-trade"
        )

    print()
    print(
        "VERDICT:",
        "PASS — edge candidate" if passed else "FAIL — no CE/PE buy edge on any intraday hold tested",
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
