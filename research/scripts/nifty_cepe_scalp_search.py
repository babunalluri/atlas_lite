#!/usr/bin/env python3
"""Clean-slate search: NIFTY intraday CE/PE buy, hold 1–2 minutes only.

Constraints (operator, 26 Nov 2026): NIFTY only · intraday · any signal TF ·
max a couple of minutes per trade · goal = find an edge.

FROZEN before results
  TRAIN = 2019-04-30 .. 2022-12-31 (pick winners here only)
  TEST  = 2023-01-01 .. 2026-11-06 (score once, no retune)
  Hold  = 1 or 2 closed 1-min bars after entry (same session); flat by 15:15.
  Side  = +1 → CE proxy (long NIFTY), −1 → PE proxy (short NIFTY).
  Entry = close of the signal bar; exit = close of entry+hold.
  One new trade only when flat (no overlap).

PASS BAR (must meet ALL on TEST; train used only to rank)
  1. mean NIFTY pts in trade direction ≥ +4.0 on TEST
     (≈ 2 ATM option pts ≈ ₹130/lot — about the spread+charges floor)
  2. t-stat ≥ 2.0 on TEST
  3. n ≥ 200 on TEST
  4. same three on TRAIN (so we did not pick a train fluke that was negative)

If nothing passes: report the single best TEST setup by train rank anyway
(honest "best of a bad lot").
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
MIN_PTS = 4.0
MIN_T = 2.0
MIN_N = 200
HOLDS = (1, 2)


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


def session_ok(a: Bar, b: Bar) -> bool:
    return a.t.date() == b.t.date()


def half(d: date) -> str:
    return "train" if d <= TRAIN_END else "test"


def agg(bars: list[Bar], minutes: int) -> list[tuple[int, Bar]]:
    """Return list of (1m_index_of_last_minute_in_bucket, agg_bar)."""
    out: list[tuple[int, Bar]] = []
    bucket_idx: list[int] = []
    bucket: list[Bar] = []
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
                        bucket_idx[-1],
                        Bar(
                            bucket[-1].t,
                            bucket[0].o,
                            max(x.h for x in bucket),
                            min(x.l for x in bucket),
                            bucket[-1].c,
                        ),
                    )
                )
            bucket = [b]
            bucket_idx = [i]
            cur = key
        else:
            bucket.append(b)
            bucket_idx.append(i)
    if bucket:
        out.append(
            (
                bucket_idx[-1],
                Bar(
                    bucket[-1].t,
                    bucket[0].o,
                    max(x.h for x in bucket),
                    min(x.l for x in bucket),
                    bucket[-1].c,
                ),
            )
        )
    return out


def day_open_map(bars: list[Bar]) -> dict[date, float]:
    opens: dict[date, float] = {}
    for b in bars:
        d = b.t.date()
        if d not in opens and b.t.hour == 9 and b.t.minute == 15:
            opens[d] = b.o
    return opens


def simulate(bars: list[Bar], entries: list[tuple[int, int]], hold: int) -> dict[str, list[float]]:
    """entries: list of (1m_index, direction). Process in time order, no overlap."""
    entries = sorted(entries, key=lambda x: x[0])
    out: dict[str, list[float]] = {"train": [], "test": []}
    busy_until = -1
    n = len(bars)
    for i, direction in entries:
        if i < busy_until:
            continue
        j = i + hold
        if j >= n or not session_ok(bars[i], bars[j]):
            continue
        # no entries in last `hold` minutes before 15:15
        if bars[i].t.hour * 60 + bars[i].t.minute > 15 * 60 + 15 - hold:
            continue
        move = (bars[j].c - bars[i].c) * direction
        out[half(bars[i].t.date())].append(move)
        busy_until = j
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
    ok = (
        body["train"]["n"] >= MIN_N
        and body["test"]["n"] >= MIN_N
        and body["train"]["mean"] >= MIN_PTS
        and body["test"]["mean"] >= MIN_PTS
        and body["train"]["t"] >= MIN_T
        and body["test"]["t"] >= MIN_T
    )
    body["pass"] = ok
    # train rank key: mean * clipped t (prefer solid train edges)
    tr = body["train"]
    body["train_rank"] = tr["mean"] * max(0.0, min(tr["t"], 5.0)) if tr["n"] >= MIN_N else -1e9
    return body


def main() -> int:
    print("Loading NIFTY 1m …", flush=True)
    bars = load()
    print(f"{len(bars)} bars  {bars[0].t} → {bars[-1].t}", flush=True)
    opens = day_open_map(bars)

    # precompute rolling highs/lows on 1m for breakout family
    # and multi-TF aggregates
    setups: list[tuple[str, int, list[tuple[int, int]]]] = []
    # name, hold, entries

    # --- Family A: 1m momentum (last N closes up/down) ---
    for n in (1, 2, 3, 5):
        for hold in HOLDS:
            ents: list[tuple[int, int]] = []
            for i in range(n, len(bars)):
                if bars[i].t.date() != bars[i - n].t.date():
                    continue
                diff = bars[i].c - bars[i - n].c
                if abs(diff) < 1e-9:
                    continue
                ents.append((i, 1 if diff > 0 else -1))
            setups.append((f"1m_mom_{n}", hold, ents))

    # --- Family B: 1m breakout of prior N-bar high/low ---
    for n in (5, 10, 15, 30):
        for hold in HOLDS:
            ents = []
            for i in range(n, len(bars)):
                if bars[i].t.date() != bars[i - n].t.date():
                    continue
                window = bars[i - n : i]
                hi = max(x.h for x in window)
                lo = min(x.l for x in window)
                if bars[i].c > hi:
                    ents.append((i, +1))
                elif bars[i].c < lo:
                    ents.append((i, -1))
            setups.append((f"1m_break_{n}", hold, ents))

    # --- Family C: fade prior N-bar move (mean reversion) ---
    for n in (1, 2, 3, 5):
        for hold in HOLDS:
            ents = []
            for i in range(n, len(bars)):
                if bars[i].t.date() != bars[i - n].t.date():
                    continue
                diff = bars[i].c - bars[i - n].c
                if abs(diff) < 1e-9:
                    continue
                ents.append((i, -1 if diff > 0 else +1))
            setups.append((f"1m_fade_{n}", hold, ents))

    # --- Family D: multi-TF candle direction → enter at TF close, hold 1–2m ---
    for tf in (5, 15):
        ag = agg(bars, tf)
        for hold in HOLDS:
            ents_mom = []
            ents_fade = []
            for i1m, b in ag:
                if b.c > b.o:
                    ents_mom.append((i1m, +1))
                    ents_fade.append((i1m, -1))
                elif b.c < b.o:
                    ents_mom.append((i1m, -1))
                    ents_fade.append((i1m, +1))
            setups.append((f"{tf}m_close_dir", hold, ents_mom))
            setups.append((f"{tf}m_close_fade", hold, ents_fade))

    # --- Family E: vs day open at clock times (signal on that 1m bar) ---
    for hh, mm in ((10, 0), (11, 0), (12, 0), (13, 0), (14, 0)):
        for thr in (0.15, 0.25, 0.5):  # % from open
            for hold in HOLDS:
                ents = []
                for i, b in enumerate(bars):
                    if b.t.hour != hh or b.t.minute != mm:
                        continue
                    o = opens.get(b.t.date())
                    if o is None or o <= 0:
                        continue
                    pct = (b.c - o) / o * 100.0
                    if pct >= thr:
                        ents.append((i, +1))
                    elif pct <= -thr:
                        ents.append((i, -1))
                setups.append((f"vs_open_{hh:02d}{mm:02d}_{thr:g}pct", hold, ents))

    # --- Family F: engulfing on 5m → hold 1–2m ---
    ag5 = agg(bars, 5)
    for hold in HOLDS:
        ents_b = []
        ents_s = []
        for k in range(1, len(ag5)):
            i1m, b = ag5[k]
            _, a = ag5[k - 1]
            if a.t.date() != b.t.date():
                continue
            # bullish engulf
            if a.c < a.o and b.c > b.o and b.o <= a.c and b.c >= a.o and abs(b.c - b.o) > abs(a.c - a.o):
                ents_b.append((i1m, +1))
            if a.c > a.o and b.c < b.o and b.o >= a.c and b.c <= a.o and abs(b.c - b.o) > abs(a.c - a.o):
                ents_s.append((i1m, -1))
        setups.append((f"5m_engulf_bull", hold, ents_b))
        setups.append((f"5m_engulf_bear", hold, ents_s))

    print(f"Evaluating {len(setups)} setup×hold cells …", flush=True)
    rows = []
    for name, hold, ents in setups:
        if len(ents) < MIN_N:
            continue
        moves = simulate(bars, ents, hold)
        sc = score(moves)
        rows.append({"name": name, "hold": hold, **sc})

    passed = [r for r in rows if r["pass"]]
    # best by train rank among those with enough test n
    ranked = sorted(
        [r for r in rows if r["train"]["n"] >= MIN_N and r["test"]["n"] >= 50],
        key=lambda r: r["train_rank"],
        reverse=True,
    )

    print("=" * 72)
    print("NIFTY CE/PE SCALP SEARCH — hold 1–2 min only")
    print(f"PASS = train&test mean≥{MIN_PTS}pt t≥{MIN_T} n≥{MIN_N}")
    print(f"cells scored: {len(rows)}   PASS: {len(passed)}")
    print("=" * 72)

    def show(tag: str, r: dict) -> None:
        tr, te = r["train"], r["test"]
        print(
            f"[{tag}] {r['name']} hold={r['hold']}m  "
            f"train n={tr['n']} +{tr['mean']:.2f}pt t={tr['t']:.2f} hit={tr['hit']:.0%}  |  "
            f"test n={te['n']} +{te['mean']:.2f}pt t={te['t']:.2f} hit={te['hit']:.0%}"
        )

    if passed:
        passed.sort(key=lambda r: r["test"]["mean"], reverse=True)
        print("PASSED setups:")
        for r in passed[:10]:
            show("PASS", r)
    else:
        print("No setup passed the frozen bar.")

    print("\nTop 10 by TRAIN rank (selected without peeking at test means for ranking):")
    for r in ranked[:10]:
        show("best" if r is ranked[0] else "info", r)

    if ranked:
        best = ranked[0]
        te = best["test"]
        print("\nBEST (train-selected) on TEST:")
        print(f"  {best['name']} hold={best['hold']}m → +{te['mean']:.2f} NIFTY pts/trade, "
              f"t={te['t']:.2f}, hit={te['hit']:.0%}, n={te['n']}")
        # rough option $: delta~0.5 → 0.5*pts option pts * 65 − ~₹90 costs
        opt_pts = 0.5 * te["mean"]
        rough_rs = opt_pts * 65 - 90
        print(f"  Rough ATM option P&L/trade ≈ ₹{rough_rs:.0f} (0.5Δ×pts×65 − ₹90 costs) — "
              f"{'still negative' if rough_rs < 0 else 'thin positive on avg only'}")

    print()
    print("VERDICT:", "PASS — edge candidate" if passed else "FAIL — no 1–2 min CE/PE buy edge")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
