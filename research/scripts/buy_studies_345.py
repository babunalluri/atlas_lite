#!/usr/bin/env python3
"""Studies 3 - 5 of the 4 Dec 2026 buying deep-dive (real 1-min option prices; see doc/research/buying-mindmap.md).

FROZEN before running. Thresholds that are quantiles are taken from SEARCH days only.
3. WIDE FIRST HOUR -> long ATM straddle. First-hour range (09:15-10:14 high-low, % of the open) in the top 20% / 10% of
   SEARCH days, or |gap| >= 0.7%. Buy the ATM straddle at T in {10:15, 10:30, 11:00}, hold 60 min or to 15:14.
4. EXPIRY-DAY AFTERNOON MOMENTUM. Expiry days only: at T in {13:00, 13:30, 14:00}, NIFTY >= X% from the open
   (X in {0.4, 0.6, 0.8}) -> buy the option in that direction, ATM / 100 OTM / 200 OTM, sell at 14:45 / 15:14 / 15:25.
5. TREND-DAY FOLLOW. At 10:15: |move from open| >= 0.4%, first-hour range in SEARCH's top 30%, and the 10:14 close in the
   top (bottom) 20% of the first-hour range for up (down). Buy ATM / ITM100 in that direction at 10:15, exit 12:00 /
   14:00 / 15:14, no stop or a 30% option stop.
PASS for any cell: SEARCH t >= 2.5 and TEST avg > 0 with t >= 2.
"""
import itertools
import sys

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HM, SEARCH, TEST, fmt, load, mins, stats, strike_for, trade  # noqa: E402


def first_hour(day):
    idx = day["idx"]
    hs = [idx[h] for h in idx if "09:15" <= h <= "10:14"]
    if len(hs) < 50:
        return None
    o = idx["09:15"][0]
    hi, lo = max(x[1] for x in hs), min(x[2] for x in hs)
    return o, hi, lo, idx.get("10:14", hs[-1])[3]


def report(name, rows):
    rows.sort(key=lambda r: -r[1][1])
    print(f"\n== {name}: top 12 by SEARCH t")
    for key, a, b, n1, n2 in rows[:12]:
        ok = a[1] >= 2.5 and b[0] > 0 and b[1] >= 2
        print(f" {'PASS' if ok else '    '} {key} | SEARCH {fmt(a, n1)} | TEST {fmt(b, n2)}")
    print(f" cells passing: {sum(1 for r in rows if r[1][1] >= 2.5 and r[2][0] > 0 and r[2][1] >= 2)} of {len(rows)}")


def split(res):
    s1 = [v for d, v in res.items() if SEARCH[0] <= d <= SEARCH[1]]
    s2 = [v for d, v in res.items() if TEST[0] <= d <= TEST[1]]
    return stats(s1), stats(s2), len(s1), len(s2)


def main():
    days = load()
    ds = sorted(days)
    prev_close = {}
    for a, b in zip(ds, ds[1:]):
        prev_close[b] = days[a]["idx"][max(days[a]["idx"])][3]
    fh = {d: first_hour(days[d]) for d in ds}
    rng = {d: (v[1] - v[2]) / v[0] * 100 for d, v in fh.items() if v}
    srch = sorted(v for d, v in rng.items() if SEARCH[0] <= d <= SEARCH[1])
    q = {p: srch[int(len(srch) * p)] for p in (0.7, 0.8, 0.9)}
    print(f"first-hour range cut-offs (SEARCH): 70% {q[0.7]:.2f}%  80% {q[0.8]:.2f}%  90% {q[0.9]:.2f}%")

    # 3
    rows = []
    for cond, T, h in itertools.product(("top20", "top10", "gap0.7"), ("10:15", "10:30", "11:00"), (60, None)):
        res = {}
        for d in ds:
            v = fh[d]
            if not v:
                continue
            if cond == "top20" and rng[d] < q[0.8] or cond == "top10" and rng[d] < q[0.9]:
                continue
            if cond == "gap0.7":
                pc = prev_close.get(d)
                if not pc or abs(v[0] / pc - 1) * 100 < 0.7:
                    continue
            idx = days[d]["idx"]
            prev = HM[mins(T) - 1]
            if prev not in idx:
                continue
            K = round(idx[prev][3] / 50) * 50
            X = "15:14" if h is None else HM[mins(T) + h]
            a, b = trade(days[d], "CE", K, T, X), trade(days[d], "PE", K, T, X)
            if a is not None and b is not None:
                res[d] = a + b
        rows.append(((cond, T, h or "15:14"), *split(res)))
    report("3 wide first hour -> straddle", rows)

    # 4
    rows = []
    for T, X, off, XT in itertools.product(("13:00", "13:30", "14:00"), (0.4, 0.6, 0.8), (0, -100, -200),
                                           ("14:45", "15:14", "15:25")):
        res = {}
        for d in ds:
            if not days[d]["expiry_day"]:
                continue
            idx = days[d]["idx"]
            prev = HM[mins(T) - 1]
            if prev not in idx:
                continue
            mv = (idx[prev][3] / idx["09:15"][0] - 1) * 100
            if abs(mv) < X:
                continue
            side = "CE" if mv > 0 else "PE"
            r = trade(days[d], side, strike_for(days[d], idx[prev][3], side, off), T, XT)
            if r is not None:
                res[d] = r
        rows.append(((T, X, f"OTM{-off}" if off else "ATM", XT), *split(res)))
    report("4 expiry afternoon momentum", rows)

    # 5
    rows = []
    for off, XT, stop in itertools.product((0, 100), ("12:00", "14:00", "15:14"), (None, 0.3)):
        res = {}
        for d in ds:
            v = fh[d]
            if not v or rng[d] < q[0.7]:
                continue
            o, hi, lo, c = v
            mv = (c / o - 1) * 100
            pos = (c - lo) / (hi - lo) if hi > lo else 0.5
            if mv >= 0.4 and pos >= 0.8:
                side = "CE"
            elif mv <= -0.4 and pos <= 0.2:
                side = "PE"
            else:
                continue
            r = trade(days[d], side, strike_for(days[d], c, side, off), "10:15", XT, stop_pct=stop)
            if r is not None:
                res[d] = r
        rows.append(((f"ITM{off}" if off else "ATM", XT, f"stop{stop}" if stop else "nostop"), *split(res)))
    report("5 trend-day follow", rows)


if __name__ == "__main__":
    main()
