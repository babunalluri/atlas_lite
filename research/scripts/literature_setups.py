#!/usr/bin/env python3
"""Setups from the option-buying literature on real NIFTY option data (operator 4 Dec 2026: "go ahead and test possible
setups"). HF 1-min NIFTY options with volume, Aug 2023 - Jul 2026.

FROZEN before running. Cut-offs from SEARCH (Aug 2023 - Dec 2024) only; TEST Jan 2025 - Jul 2026 judged once.
L1 Maurer & Mueller (opening option volume): put share = put volume / (put + call volume), strikes within 300 pts of the
   09:15 open, 09:15-09:29. Put-heavy (top 20%) -> NIFTY DOWN, call-heavy (bottom 20%) -> UP (the paper's direction),
   fade reported too. Outcomes: NIFTY 09:30 -> 10:30 pts; ATM option bought 09:30 -> 10:30 and 09:30 -> 15:10.
L2 Pan & Poteshman-style flow (unsigned): every 15 min 10:00-14:30, put share of the last 15 minutes' volume within
   300 pts of spot; top / bottom 20% -> DOWN / UP (follow) and fade; NIFTY pts and ATM option over the next 30 / 60 min.
L3 Goyal & Saretto (realised vs implied, no ML): at 09:30 / 10:00 / 11:00 / 12:00 on non-expiry days, realised =
   average |NIFTY close(15:10) - close(T)| over the previous 20 days at the same T; implied = ATM straddle x
   sqrt(minutes to 15:10 / trading minutes to expiry); ratio top 10% / 20% -> buy the ATM straddle T -> 15:10.
PASS: SEARCH t >= 2.5 (options; index pts for L1/L2 shown) and TEST avg > 0 with t >= 2.
"""
import math
import sys
from collections import defaultdict
from statistics import mean

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HM, SEARCH, TEST, fmt, load, mins, stats, strike_for, trade  # noqa: E402


def vol_share(day, spot, a, b):
    pv = cv = 0.0
    for (k, typ), leg in day["opt"].items():
        if abs(k - spot) > 300:
            continue
        v = sum((x[4] or 0) for hm, x in leg.items() if a <= hm <= b)
        if typ == "PE":
            pv += v
        else:
            cv += v
    return pv / (pv + cv) if pv + cv > 0 else None


def judge(name, opt, pts=None):
    o1 = [v for d, v in opt.items() if SEARCH[0] <= d[:10] <= SEARCH[1]]
    o2 = [v for d, v in opt.items() if TEST[0] <= d[:10] <= TEST[1]]
    a, b = stats(o1), stats(o2)
    ok = a[1] >= 2.5 and b[0] > 0 and b[1] >= 2
    extra = ""
    if pts:
        p1 = [v for d, v in pts.items() if d[:10] <= SEARCH[1]]; p2 = [v for d, v in pts.items() if d[:10] >= TEST[0]]
        s1, s2 = stats(p1), stats(p2)
        extra = f" | NIFTY pts {s1[0]:+.1f} (t {s1[1]:+.1f}, hit {s1[2]:.0%}) / {s2[0]:+.1f} (t {s2[1]:+.1f}, hit {s2[2]:.0%})"
    print(f" {'PASS' if ok else '    '} {name:44} SEARCH {fmt(a, len(o1))} | TEST {fmt(b, len(o2))}{extra}")


def main():
    days = load()
    ds = sorted(days)
    # ---- L1
    print("== L1 opening option volume (Maurer & Mueller)")
    sh = {}
    for d in ds:
        idx = days[d]["idx"]
        if "09:15" not in idx or "10:30" not in idx or "09:29" not in idx:
            continue
        s = vol_share(days[d], idx["09:15"][0], "09:15", "09:29")
        if s is not None:
            sh[d] = s
    srch = sorted(v for d, v in sh.items() if d <= SEARCH[1])
    hi, lo = srch[int(len(srch) * 0.8)], srch[int(len(srch) * 0.2)]
    for flip, lab in ((1, "paper: put-heavy -> DOWN"), (-1, "fade")):
        for X in ("10:30", "15:10"):
            opt, pts = {}, {}
            for d, s in sh.items():
                sig = -1 if s >= hi else 1 if s <= lo else 0
                if not sig:
                    continue
                sig *= flip
                idx = days[d]["idx"]
                side = "CE" if sig > 0 else "PE"
                r = trade(days[d], side, strike_for(days[d], idx["09:29"][3], side, 0), "09:30", X)
                if r is not None:
                    opt[d] = r
                if X == "10:30":
                    pts[d] = (idx["10:30"][3] - idx["09:30"][0]) * sig if "09:30" in idx else 0
            judge(f"{lab}, ATM 09:30 -> {X}", opt, pts if X == "10:30" else None)
    # ---- L2
    print("\n== L2 intraday put / call volume flow (last 15 min)")
    rows = []
    for d in ds:
        idx = days[d]["idx"]
        for m in range(mins("10:00"), mins("14:30") + 1, 15):
            T, prev = HM[m], HM[m - 1]
            if prev not in idx or T not in idx:
                continue
            s = vol_share(days[d], idx[prev][3], HM[m - 15], prev)
            if s is not None:
                rows.append((d, T, s, idx[prev][3]))
    srch = sorted(s for d, T, s, sp in rows if d <= SEARCH[1])
    hi, lo = srch[int(len(srch) * 0.8)], srch[int(len(srch) * 0.2)]
    for flip, lab in ((1, "follow: put-heavy -> DOWN"), (-1, "fade: put-heavy -> UP")):
        for h in (30, 60):
            opt, pts = {}, {}
            for d, T, s, sp in rows:
                sig = -1 if s >= hi else 1 if s <= lo else 0
                if not sig:
                    continue
                sig *= flip
                idx = days[d]["idx"]
                X = HM[mins(T) + h]
                if X not in idx:
                    continue
                side = "CE" if sig > 0 else "PE"
                r = trade(days[d], side, strike_for(days[d], sp, side, 0), T, X)
                if r is not None:
                    opt[f"{d} {T}"] = r
                pts[f"{d} {T}"] = (idx[X][3] - idx[T][0]) * sig
            judge(f"{lab}, {h} min", opt, pts)
    # ---- L3
    print("\n== L3 realised vs implied, no ML (Goyal & Saretto)")
    exps = sorted(d for d in ds if days[d]["expiry_day"])
    hist = defaultdict(dict)  # T -> day -> |move to 15:10|
    for d in ds:
        idx = days[d]["idx"]
        for T in ("09:30", "10:00", "11:00", "12:00"):
            p = HM[mins(T) - 1]
            if p in idx and "15:10" in idx:
                hist[T][d] = abs(idx["15:10"][3] - idx[p][3])
    rows = []
    for k, d in enumerate(ds):
        if days[d]["expiry_day"] or k < 20:
            continue
        nxt = next((e for e in exps if e >= d), None)
        if not nxt:
            continue
        n_left = sum(1 for x in ds if d < x <= nxt)
        idx = days[d]["idx"]
        for T in ("09:30", "10:00", "11:00", "12:00"):
            p = HM[mins(T) - 1]
            past = [hist[T][x] for x in ds[k - 20:k] if x in hist[T]]
            if p not in idx or len(past) < 15:
                continue
            K = round(idx[p][3] / 50) * 50
            ce, pe = days[d]["opt"].get((K, "CE")), days[d]["opt"].get((K, "PE"))
            if not ce or not pe or p not in ce or p not in pe:
                continue
            implied = (float(ce[p][3]) + float(pe[p][3])) * math.sqrt((mins("15:10") - mins(T)) / ((mins("15:30") - mins(T)) + 375 * n_left))
            a, b = trade(days[d], "CE", K, T, "15:10"), trade(days[d], "PE", K, T, "15:10")
            if a is not None and b is not None:
                rows.append((d, T, mean(past) / implied, a + b))
    srch = sorted(r for d, T, r, v in rows if d <= SEARCH[1])
    for q in (0.8, 0.9):
        cut = srch[int(len(srch) * q)]
        first = {}
        for d, T, r, v in sorted(rows):
            if r >= cut and d not in first:
                first[d] = v
        judge(f"ratio top {100 - int(q * 100)}%, one a day, straddle -> 15:10", first)
    allv = {f"{d} {T}": v for d, T, r, v in rows}
    judge("every slot (the normal buyer)", allv)


if __name__ == "__main__":
    main()
