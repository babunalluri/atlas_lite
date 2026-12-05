#!/usr/bin/env python3
"""Study 12 — direction ("candle colour") from OPEN INTEREST, not from price (operator 4 Dec: "use any other logic to
find the color"). HF minute OI, nearest weekly expiry, Aug 2023 - Jul 2026 (data/hf_options/_nifty_oi_15m.pkl).

FROZEN before running. Decision times T every 15 min 10:00 .. 14:30 (OI from the slot just before T, NIFTY from the
minute before T). Three logics, each giving UP / DOWN / none:
 S1 OI WALLS: R = strike >= spot with the largest CE OI, S = strike <= spot with the largest PE OI (within 1,000 pts).
    x = (spot - S) / (R - S). x <= 0.15 (at support) -> UP; x >= 0.85 (at resistance) -> DOWN.
 S2 WRITING FLOW: within +-200 pts of spot, (PE OI change since 09:20) - (CE OI change since 09:20), divided by the
    total OI there at 09:20. Top 20% (cut from SEARCH) -> UP (puts being written = support); bottom 20% -> DOWN.
 S3 PCR CHANGE: total PE OI / total CE OI (within 1,000 pts) now minus at 09:20. Top 20% -> UP, bottom 20% -> DOWN.
 Each also tested REVERSED (fade) — reported, both directions counted as tries.
Outcomes: NIFTY points over the next 30 and 60 min in the predicted direction (no costs); and the real ATM option bought
in that direction (T's open + 0.5 -> exit's close - 0.5, Kite charges, 1 lot).
PASS: SEARCH (Aug 2023 - Dec 2024) option t >= 2.5 and TEST (Jan 2025 - Jul 2026) option avg > 0 with t >= 2.
"""
import pickle
import sys
from collections import defaultdict

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HM, SEARCH, TEST, fmt, load, mins, stats, strike_for, trade  # noqa: E402

H = "/Users/babunalluri/MyWork/atlas_lite/data/hf_options/"


def main():
    oi = pickle.load(open(H + "_nifty_oi_15m.pkl", "rb"))
    slots, OI = oi["slots"], oi["days"]
    days = load()
    Ts = [HM[m] for m in range(mins("10:00"), mins("14:30") + 1, 15)]
    raw = defaultdict(list)  # logic -> [(day, T, score or signal, spot)]
    for d in sorted(OI):
        if d not in days:
            continue
        idx, rec = days[d]["idx"], OI[d]
        for T in Ts:
            prev = HM[mins(T) - 1]
            if prev not in idx:
                continue
            spot = idx[prev][3]
            si = max(i for i, s in enumerate(slots) if s < mins(T))
            ce = {k: v[si] for (k, t), v in rec.items() if t == "CE" and v[si] and abs(k - spot) <= 1000}
            pe = {k: v[si] for (k, t), v in rec.items() if t == "PE" and v[si] and abs(k - spot) <= 1000}
            if len(ce) < 5 or len(pe) < 5:
                continue
            Rk = max((k for k in ce if k >= spot), key=lambda k: ce[k], default=None)
            Sk = max((k for k in pe if k <= spot), key=lambda k: pe[k], default=None)
            if Rk and Sk and Rk > Sk:
                raw["S1"].append((d, T, (spot - Sk) / (Rk - Sk), spot))
            near = [(k, t) for (k, t) in rec if abs(k - spot) <= 200]
            base = sum(rec[x][0] or 0 for x in near)
            if base > 0:
                dpe = sum((rec[x][si] or 0) - (rec[x][0] or 0) for x in near if x[1] == "PE")
                dce = sum((rec[x][si] or 0) - (rec[x][0] or 0) for x in near if x[1] == "CE")
                raw["S2"].append((d, T, (dpe - dce) / base, spot))
            ce0 = sum(v[0] or 0 for (k, t), v in rec.items() if t == "CE" and abs(k - spot) <= 1000)
            pe0 = sum(v[0] or 0 for (k, t), v in rec.items() if t == "PE" and abs(k - spot) <= 1000)
            if ce0 and pe0:
                raw["S3"].append((d, T, sum(pe.values()) / sum(ce.values()) - pe0 / ce0, spot))
    for logic, rows in raw.items():
        if logic == "S1":
            sig = [(d, T, 1 if x <= 0.15 else -1 if x >= 0.85 else 0, sp) for d, T, x, sp in rows]
        else:
            s = sorted(x for d, T, x, sp in rows if SEARCH[0] <= d <= SEARCH[1])
            hi, lo = s[int(len(s) * 0.8)], s[int(len(s) * 0.2)]
            sig = [(d, T, 1 if x >= hi else -1 if x <= lo else 0, sp) for d, T, x, sp in rows]
        sig = [r for r in sig if r[2]]
        for flip, lab in ((1, "follow"), (-1, "fade")):
            for h in (30, 60):
                pts, opt = {}, {}
                for d, T, s, sp in sig:
                    s *= flip
                    idx = days[d]["idx"]
                    X = HM[mins(T) + h]
                    if X not in idx or T not in idx:
                        continue
                    pts[(d, T)] = (idx[X][3] - idx[T][0]) * s
                    side = "CE" if s > 0 else "PE"
                    r = trade(days[d], side, strike_for(days[d], sp, side, 0), T, X)
                    if r is not None:
                        opt[(d, T)] = r
                p1 = [v for (d, _), v in pts.items() if d <= SEARCH[1]]; p2 = [v for (d, _), v in pts.items() if d >= TEST[0]]
                o1 = [v for (d, _), v in opt.items() if d <= SEARCH[1]]; o2 = [v for (d, _), v in opt.items() if d >= TEST[0]]
                a, b = stats(o1), stats(o2)
                ok = a[1] >= 2.5 and b[0] > 0 and b[1] >= 2
                x1, x2 = stats(p1), stats(p2)
                print(f"{'PASS' if ok else '    '} {logic} {lab:6} {h}m | NIFTY pts SEARCH {x1[0]:+5.1f} (t {x1[1]:+4.1f}, hit {x1[2]:.0%}) "
                      f"TEST {x2[0]:+5.1f} (t {x2[1]:+4.1f}, hit {x2[2]:.0%}) | option SEARCH {fmt(a, len(o1))} | TEST {fmt(b, len(o2))}")


if __name__ == "__main__":
    main()
