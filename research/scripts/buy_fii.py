#!/usr/bin/env python3
"""Study 7 — POSITIONING: NSE participant-wise open interest (published each evening) -> next day's NIFTY direction.

FROZEN before looking at the data. For each participant P in {FII, Client, Pro} on day t-1:
  fut_net = Future Index Long - Future Index Short
  opt_net = (Option Index Call Long - Call Short) - (Option Index Put Long - Put Short)   (a crude delta proxy)
  signal  = change from day t-2 to day t-1 (contracts)
Direction on day t = sign(signal) for FII and Pro (follow), and -sign(signal) for Client (fade retail).
Only days with |signal| in the top 30% of SEARCH days (cut-off from SEARCH only).
Measured on day t:
  (a) NIFTY points open -> 15:14 (09:15 open to the 15:14 close), 2021-05 .. 2026-11 (diagnostic, no costs)
  (b) the gap: day t open vs day t-1 close (diagnostic: is the information already in the open?)
  (c) real option trade, ITM100 and ATM in the signal's direction, 09:16 -> 15:14 (HF prices, Aug 2023 - Jul 2026).
Index SEARCH 2021-05 .. 2023-12, TEST 2024-01 .. 2026-11. Options SEARCH/TEST as the kit.
PASS (tradeable): (c) SEARCH t >= 2.5 and TEST avg > 0 with t >= 2. (a) passing alone = a lead, not a trade.
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import SEARCH, TEST, fmt, load, stats, strike_for, trade  # noqa: E402

FII_DIR = "/path/to/fao_participant_oi_csvs"  # superseded: participant OI was already tested 23 Nov (data/nse_participant_oi); this study was stopped
ROOT = "/Users/babunalluri/MyWork/atlas_lite"
ISEARCH, ITEST = ("2021-05-01", "2023-12-31"), ("2024-01-01", "2026-11-30")


def read_oi():
    out = {}
    for f in glob.glob(os.path.join(FII_DIR, "fao_*.csv")):
        b = os.path.basename(f)[4:12]
        day = f"{b[4:8]}-{b[2:4]}-{b[0:2]}"
        try:
            rows = list(csv.reader(open(f, encoding="utf-8", errors="ignore")))
        except OSError:
            continue
        hdr = next((r for r in rows if r and r[0].strip() == "Client Type"), None)
        if not hdr:
            continue
        hdr = [h.strip() for h in hdr]
        rec = {}
        for r in rows:
            if r and r[0].strip() in ("Client", "FII", "Pro", "DII"):
                v = {h: float(x) for h, x in zip(hdr[1:], r[1:]) if x.strip()}
                fut = v["Future Index Long"] - v["Future Index Short"]
                opt = (v["Option Index Call Long"] - v["Option Index Call Short"]) - (v["Option Index Put Long"] - v["Option Index Put Short"])
                rec[r[0].strip()] = (fut, opt)
        if len(rec) >= 3:
            out[day] = rec
    return out


def index_days():
    bars = json.load(open(f"{ROOT}/data/kite_history/nifty_1m_long.json"))["bars"]
    d = defaultdict(dict)
    for b in bars:
        d[b["t"][:10]][b["t"][11:16]] = b
    out = {}
    for day, m in d.items():
        if "09:15" in m and "15:14" in m:
            out[day] = (m["09:15"]["o"], m["15:14"]["c"], m[max(m)]["c"])
    return out


def main():
    oi = read_oi()
    idx = index_days()
    print(f"OI days {len(oi)} ({min(oi)} .. {max(oi)}), index days {len(idx)}")
    ds = sorted(d for d in oi if d in idx)
    opt_days = load()
    for P, k, sgn in (("FII", 0, 1), ("FII", 1, 1), ("Pro", 0, 1), ("Pro", 1, 1), ("Client", 0, -1), ("Client", 1, -1)):
        sig = {}
        for a, b, c in zip(ds, ds[1:], ds[2:]):  # signal from a -> b, traded on c
            if P in oi[a] and P in oi[b]:
                sig[c] = (oi[b][P][k] - oi[a][P][k], b)
        cut = sorted(abs(v[0]) for d, v in sig.items() if ISEARCH[0] <= d <= ISEARCH[1])
        cut = cut[int(len(cut) * 0.7)] if cut else 0
        pts, gap, opt_atm, opt_itm = {}, {}, {}, {}
        for d, (s, prev) in sig.items():
            if abs(s) < cut or s == 0:
                continue
            dirn = (1 if s > 0 else -1) * sgn
            o, c1514, _ = idx[d]
            pts[d] = (c1514 - o) * dirn
            gap[d] = (o - idx[prev][2]) * dirn
            if d in opt_days:
                side = "CE" if dirn > 0 else "PE"
                for off, store in ((0, opt_atm), (100, opt_itm)):
                    r = trade(opt_days[d], side, strike_for(opt_days[d], o, side, off), "09:16", "15:14")
                    if r is not None:
                        store[d] = r
        name = f"{P} {'fut' if k == 0 else 'opt'} {'follow' if sgn > 0 else 'fade'} (|chg| >= {cut:,.0f})"
        print(f"\n== {name}")
        for lab, res, (a1, a2), (b1, b2) in (("index pts 09:15->15:14", pts, ISEARCH, ITEST),
                                             ("gap pts (already in open)", gap, ISEARCH, ITEST),
                                             ("ATM option", opt_atm, SEARCH, TEST), ("ITM100 option", opt_itm, SEARCH, TEST)):
            s1 = [v for d, v in res.items() if a1 <= d <= a2]
            s2 = [v for d, v in res.items() if b1 <= d <= b2]
            unit = "pts" if "pts" in lab else "₹"
            x1, x2 = stats(s1), stats(s2)
            ok = "PASS" if (x1[1] >= 2.5 and x2[0] > 0 and x2[1] >= 2) else "    "
            if unit == "pts":
                print(f"  {ok} {lab:26} SEARCH n {len(s1):3d} avg {x1[0]:+6.1f} t {x1[1]:+4.1f} won {x1[2]:.0%} | "
                      f"TEST n {len(s2):3d} avg {x2[0]:+6.1f} t {x2[1]:+4.1f} won {x2[2]:.0%}")
            else:
                print(f"  {ok} {lab:26} SEARCH {fmt(x1, len(s1))} | TEST {fmt(x2, len(s2))}")


if __name__ == "__main__":
    main()
