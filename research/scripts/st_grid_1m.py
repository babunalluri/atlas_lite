#!/usr/bin/env python3
"""Supertrend stop-and-reverse, all day (operator 3 Dec): flip up -> ATM CE, flip down -> ATM PE, no entries after
15:00, square-off 15:10. Grid: period {7,10,14,20,30} x multiplier {1,1.5,2,3,4,5} x bars {5,15} min = 60 cells.
Picked on 2019-22 ONLY (Rs per day, ATM option rough model), then shown on 2023-24 and 2025-26 untouched."""
import importlib.util, math, itertools
from statistics import mean, pstdev
from collections import defaultdict
spec = importlib.util.spec_from_file_location("ds", "research/scripts/darvas_st.py"); ds = importlib.util.module_from_spec(spec); spec.loader.exec_module(ds)
m1 = ds.sm.load_1m()
BARS = {tf: ds.sm.resample(m1, tf) for tf in (1,)}


def run(tf, period, mult):
    bars = BARS[tf]; st, up = ds.supertrend(bars, period, mult); trades = []; pos = None
    for i in range(1, len(bars)):
        d, hm = bars[i][0], bars[i][1]
        if up[i] is None or up[i - 1] is None:
            continue
        j = bars[i][6]
        if pos and (hm >= "15:10" or bars[i - 1][0] != d):
            pd = pos[3]
            jx = next((x for x in range(pos[1], len(m1)) if m1[x][0] != pd or m1[x][1] >= "15:10"), len(m1) - 1)
            if m1[jx][0] != pd:
                jx -= 1
            trades.append(close(pos, jx)); pos = None
        if hm >= "15:10":
            continue
        if up[i] != up[i - 1] and j < len(m1) and m1[j][0] == d:
            if pos:
                trades.append(close(pos, j)); pos = None
            if hm <= "15:00":
                pos = (1 if up[i] else -1, j, m1[j][2], d)
    return trades


def close(pos, jx):
    side, ji, pi, d = pos; px = m1[jx][2]; pts = (px - pi) * side
    held = ds.sm.mins(m1[jx][1]) - ds.sm.mins(m1[ji][1])
    return {"d": d, "pts": pts, "opt": 0.5 * pts * 65 - 130 - 1.5 * max(held, 0)}


def per_day(tr, lo, hi):
    by = defaultdict(float)
    for q in tr:
        if lo <= q["d"] <= hi:
            by[q["d"]] += q["opt"]
    v = list(by.values()); n = sum(1 for q in tr if lo <= q["d"] <= hi)
    t = mean(v) / (pstdev(v) / math.sqrt(len(v))) if len(v) > 1 and pstdev(v) else 0
    return mean(v), t, n / max(1, len(v))


rows = []
for tf, p, m in itertools.product((1,), (7, 10, 14, 20, 30), (1, 1.5, 2, 3, 4, 5, 7, 10)):
    tr = run(tf, p, m)
    rows.append(((tf, p, m), per_day(tr, "2019", "2022-12-31"), per_day(tr, "2023", "2024-12-31"), per_day(tr, "2025", "2026-12-31")))
rows.sort(key=lambda r: -r[1][0])
print("Picked on 2019-22 (Rs per day, 1 lot ATM option, rough); 2023-24 / 2025-26 not used to pick. Top 12, then the classic 10/3:")
for r in rows[:12] + [x for x in rows if x[0][1:] in ((10, 3),)]:
    (tf, p, m), a, b, c = r
    print(f"  {tf:2d}-min ST({p},{m:g}) | 2019-22 ₹{a[0]:+5,.0f}/day t {a[1]:+4.1f} ({a[2]:.1f} trades/day) | 2023-24 ₹{b[0]:+5,.0f} t {b[1]:+4.1f} | 2025-26 ₹{c[0]:+5,.0f} t {c[1]:+4.1f}")
pos_all = [r for r in rows if r[1][0] > 0 and r[2][0] > 0 and r[3][0] > 0]
print(f"cells positive in all three periods: {len(pos_all)} of {len(rows)}")
