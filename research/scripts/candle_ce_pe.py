#!/usr/bin/env python3
"""NIFTY candlestick → buy CE or PE only. Fresh screen, bar frozen before results.

FROZEN PASS BAR (26 Nov 2026, before run)
  For each (timeframe, pattern, hold_bars) that fires ≥ 50 times in BOTH
  2019-04..2022-12 and 2023-01..2026-11:
    mean NIFTY move in the pattern's buy direction ≥ +10 pts in BOTH halves
    AND t-stat ≥ 2.0 in BOTH halves.
  Direction: bullish pattern → long NIFTY (proxy for ATM CE); bearish → short
  (proxy for ATM PE). Entry = close of the pattern's last bar; exit = close
  of entry + hold_bars (flat by 15:15; no overnight).
  Fail → no candlestick CE/PE edge at the ≥10-pt hurdle (option costs).

Patterns (standard textbook definitions; no post-hoc tweaks).
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "kite_history" / "nifty_1m_long.json"

TFS = (5, 15, 30, 60)  # minutes; daily handled separately
HOLDS = (1, 3, 6)
HALF_SPLIT = date(2023, 1, 1)
MIN_N = 50
MIN_PTS = 10.0
MIN_T = 2.0


@dataclass(frozen=True)
class Bar:
    t: datetime
    o: float
    h: float
    l: float
    c: float

    @property
    def body(self) -> float:
        return abs(self.c - self.o)

    @property
    def range(self) -> float:
        return max(1e-9, self.h - self.l)

    @property
    def up(self) -> bool:
        return self.c > self.o

    @property
    def down(self) -> bool:
        return self.c < self.o


def load_1m() -> list[Bar]:
    raw = json.loads(DATA.read_text())["bars"]
    out: list[Bar] = []
    for b in raw:
        t = datetime.strptime(b["t"], "%Y-%m-%d %H:%M")
        out.append(Bar(t, float(b["o"]), float(b["h"]), float(b["l"]), float(b["c"])))
    return out


def aggregate(bars_1m: list[Bar], minutes: int) -> list[Bar]:
    out: list[Bar] = []
    bucket: list[Bar] = []
    cur_key = None
    for b in bars_1m:
        # session minutes from 09:15
        mins = b.t.hour * 60 + b.t.minute
        if mins < 9 * 60 + 15 or mins > 15 * 60 + 29:
            continue
        slot = ((mins - (9 * 60 + 15)) // minutes) * minutes
        key = (b.t.date(), slot)
        if cur_key is None:
            cur_key = key
        if key != cur_key:
            if bucket:
                out.append(
                    Bar(
                        bucket[-1].t,
                        bucket[0].o,
                        max(x.h for x in bucket),
                        min(x.l for x in bucket),
                        bucket[-1].c,
                    )
                )
            bucket = [b]
            cur_key = key
        else:
            bucket.append(b)
    if bucket:
        out.append(
            Bar(
                bucket[-1].t,
                bucket[0].o,
                max(x.h for x in bucket),
                min(x.l for x in bucket),
                bucket[-1].c,
            )
        )
    return out


def aggregate_daily(bars_1m: list[Bar]) -> list[Bar]:
    by: dict[date, list[Bar]] = defaultdict(list)
    for b in bars_1m:
        by[b.t.date()].append(b)
    out: list[Bar] = []
    for d in sorted(by):
        xs = by[d]
        out.append(Bar(xs[-1].t, xs[0].o, max(x.h for x in xs), min(x.l for x in xs), xs[-1].c))
    return out


# ---- pattern detectors: return +1 (bull/CE), -1 (bear/PE), 0 none at index i (pattern completes on bar i)
def bullish_engulfing(a: Bar, b: Bar) -> bool:
    return a.down and b.up and b.o <= a.c and b.c >= a.o and b.body > a.body


def bearish_engulfing(a: Bar, b: Bar) -> bool:
    return a.up and b.down and b.o >= a.c and b.c <= a.o and b.body > a.body


def hammer(b: Bar) -> bool:
    # small body near high, long lower wick
    upper = b.h - max(b.o, b.c)
    lower = min(b.o, b.c) - b.l
    return b.body / b.range < 0.35 and lower >= 2 * b.body and upper <= b.body


def shooting_star(b: Bar) -> bool:
    upper = b.h - max(b.o, b.c)
    lower = min(b.o, b.c) - b.l
    return b.body / b.range < 0.35 and upper >= 2 * b.body and lower <= b.body


def doji(b: Bar) -> bool:
    return b.body / b.range < 0.1


def morning_star(a: Bar, b: Bar, c: Bar) -> bool:
    return a.down and b.body < a.body * 0.5 and c.up and c.c > (a.o + a.c) / 2


def evening_star(a: Bar, b: Bar, c: Bar) -> bool:
    return a.up and b.body < a.body * 0.5 and c.down and c.c < (a.o + a.c) / 2


def three_soldiers(a: Bar, b: Bar, c: Bar) -> bool:
    return a.up and b.up and c.up and b.c > a.c and c.c > b.c and a.body > 0 and b.body > 0 and c.body > 0


def three_crows(a: Bar, b: Bar, c: Bar) -> bool:
    return a.down and b.down and c.down and b.c < a.c and c.c < b.c and a.body > 0 and b.body > 0 and c.body > 0


def marubozu_bull(b: Bar) -> bool:
    return b.up and (b.h - b.c) / b.range < 0.05 and (b.o - b.l) / b.range < 0.05 and b.body / b.range > 0.7


def marubozu_bear(b: Bar) -> bool:
    return b.down and (b.h - b.o) / b.range < 0.05 and (b.c - b.l) / b.range < 0.05 and b.body / b.range > 0.7


def piercing(a: Bar, b: Bar) -> bool:
    mid = (a.o + a.c) / 2
    return a.down and b.up and b.o < a.l and b.c > mid and b.c < a.o


def dark_cloud(a: Bar, b: Bar) -> bool:
    mid = (a.o + a.c) / 2
    return a.up and b.down and b.o > a.h and b.c < mid and b.c > a.o


def harami_bull(a: Bar, b: Bar) -> bool:
    return a.down and b.up and b.o > a.c and b.c < a.o and b.body < a.body


def harami_bear(a: Bar, b: Bar) -> bool:
    return a.up and b.down and b.o < a.c and b.c > a.o and b.body < a.body


def outside_bull(a: Bar, b: Bar) -> bool:
    return b.up and b.h > a.h and b.l < a.l


def outside_bear(a: Bar, b: Bar) -> bool:
    return b.down and b.h > a.h and b.l < a.l


def pin_bull(b: Bar) -> bool:
    return hammer(b) and b.up


def pin_bear(b: Bar) -> bool:
    return shooting_star(b) and b.down


def signals_at(bars: list[Bar], i: int) -> list[tuple[str, int]]:
    """List of (name, direction) completing on bar i."""
    out: list[tuple[str, int]] = []
    b = bars[i]
    if i >= 1:
        a = bars[i - 1]
        if bullish_engulfing(a, b):
            out.append(("engulf_bull", +1))
        if bearish_engulfing(a, b):
            out.append(("engulf_bear", -1))
        if piercing(a, b):
            out.append(("piercing", +1))
        if dark_cloud(a, b):
            out.append(("dark_cloud", -1))
        if harami_bull(a, b):
            out.append(("harami_bull", +1))
        if harami_bear(a, b):
            out.append(("harami_bear", -1))
        if outside_bull(a, b):
            out.append(("outside_bull", +1))
        if outside_bear(a, b):
            out.append(("outside_bear", -1))
    if hammer(b):
        out.append(("hammer", +1))
    if shooting_star(b):
        out.append(("shooting_star", -1))
    if doji(b) and i >= 1:
        # doji after down → CE bias; after up → PE bias (reversal textbook)
        if bars[i - 1].down:
            out.append(("doji_after_down", +1))
        if bars[i - 1].up:
            out.append(("doji_after_up", -1))
    if marubozu_bull(b):
        out.append(("marubozu_bull", +1))
    if marubozu_bear(b):
        out.append(("marubozu_bear", -1))
    if pin_bull(b):
        out.append(("pin_bull", +1))
    if pin_bear(b):
        out.append(("pin_bear", -1))
    if i >= 2:
        a, m = bars[i - 2], bars[i - 1]
        if morning_star(a, m, b):
            out.append(("morning_star", +1))
        if evening_star(a, m, b):
            out.append(("evening_star", -1))
        if three_soldiers(a, m, b):
            out.append(("three_soldiers", +1))
        if three_crows(a, m, b):
            out.append(("three_crows", -1))
    return out


def tstat(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    sd = pstdev(xs)
    if sd < 1e-12:
        return 0.0
    return mean(xs) / (sd / math.sqrt(len(xs)))


def same_session(a: Bar, b: Bar) -> bool:
    return a.t.date() == b.t.date()


def run_tf(label: str, bars: list[Bar]) -> list[dict]:
    # collect moves[name][hold][half] = list of pts
    store: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(lambda: {"2019-22": [], "2023-26": []})
    for i in range(2, len(bars)):
        sigs = signals_at(bars, i)
        if not sigs:
            continue
        d = bars[i].t.date()
        half = "2019-22" if d < HALF_SPLIT else "2023-26"
        for name, direction in sigs:
            for h in HOLDS:
                j = i + h
                if j >= len(bars) or not same_session(bars[i], bars[j]):
                    continue
                move = (bars[j].c - bars[i].c) * direction
                store[(name, h)][half].append(move)
    rows = []
    for (name, h), halves in store.items():
        a, b = halves["2019-22"], halves["2023-26"]
        if len(a) < MIN_N or len(b) < MIN_N:
            continue
        ma, mb = mean(a), mean(b)
        ta, tb = tstat(a), tstat(b)
        hit_a = sum(1 for x in a if x > 0) / len(a)
        hit_b = sum(1 for x in b if x > 0) / len(b)
        passed = ma >= MIN_PTS and mb >= MIN_PTS and ta >= MIN_T and tb >= MIN_T
        rows.append(
            {
                "tf": label,
                "pattern": name,
                "hold": h,
                "n0": len(a),
                "n1": len(b),
                "m0": ma,
                "m1": mb,
                "t0": ta,
                "t1": tb,
                "hit0": hit_a,
                "hit1": hit_b,
                "pass": passed,
            }
        )
    return rows


def main() -> int:
    print("Loading 1-min NIFTY …", flush=True)
    m1 = load_1m()
    print(f"1m bars: {len(m1)}  {m1[0].t} → {m1[-1].t}", flush=True)
    all_rows: list[dict] = []
    for tf in TFS:
        print(f"TF {tf}m …", flush=True)
        bars = aggregate(m1, tf)
        all_rows.extend(run_tf(f"{tf}m", bars))
    print("TF daily …", flush=True)
    all_rows.extend(run_tf("1d", aggregate_daily(m1)))

    eligible = all_rows
    passed = [r for r in eligible if r["pass"]]
    print("=" * 72)
    print("CANDLE → CE/PE BUY SCREEN — bar frozen: ≥10 pts & t≥2 both halves, n≥50")
    print(f"combinations with enough samples: {len(eligible)}")
    print(f"PASS count: {len(passed)}")
    print("=" * 72)
    # top 10 by min(mean0, mean1)
    ranked = sorted(eligible, key=lambda r: min(r["m0"], r["m1"]), reverse=True)
    print("Top 10 by worse-half mean pts (CE/PE direction):")
    for r in ranked[:10]:
        flag = "PASS" if r["pass"] else "fail"
        print(
            f"  [{flag}] {r['tf']:4} {r['pattern']:18} hold={r['hold']}  "
            f"2019-22 n={r['n0']} +{r['m0']:.1f}pt t={r['t0']:.2f} hit={r['hit0']:.0%}  |  "
            f"2023-26 n={r['n1']} +{r['m1']:.1f}pt t={r['t1']:.2f} hit={r['hit1']:.0%}"
        )
    # reversal vs continuation summary
    rev = {"hammer", "shooting_star", "engulf_bull", "engulf_bear", "morning_star", "evening_star",
           "piercing", "dark_cloud", "harami_bull", "harami_bear", "doji_after_down", "doji_after_up",
           "pin_bull", "pin_bear"}
    cont = {"three_soldiers", "three_crows", "marubozu_bull", "marubozu_bear", "outside_bull", "outside_bear"}
    for label, names in (("reversal", rev), ("continuation", cont)):
        xs = [r for r in eligible if r["pattern"] in names]
        if not xs:
            continue
        print(
            f"{label}: {len(xs)} cells, median worse-half mean "
            f"{median([min(r['m0'], r['m1']) for r in xs]):.2f} pt, "
            f"pass {sum(1 for r in xs if r['pass'])}"
        )
    print()
    print("VERDICT:", "PASS — candidate CE/PE edge" if passed else "FAIL — no candlestick CE/PE edge (≥10 pts)")
    return 0 if passed else 1


def median(xs: list[float]) -> float:
    ys = sorted(xs)
    n = len(ys)
    if n == 0:
        return 0.0
    mid = n // 2
    return ys[mid] if n % 2 else 0.5 * (ys[mid - 1] + ys[mid])


if __name__ == "__main__":
    raise SystemExit(main())
