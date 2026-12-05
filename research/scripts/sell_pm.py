#!/usr/bin/env python3
"""Expiry-afternoon ATM straddle sale on every recorded expiry with a structure tape (24 Sep - 1 Dec 2026). Prices: the
structure tape's once-a-minute last price (ATM, +-50/100/250; other strikes interpolated), sold at LTP - 0.5, bought
back at LTP + 0.5 (the measured ATM spread on expiry afternoons is ~0.1-0.4). Per-leg stop at 2x the sale (checked each
minute), exit 15:10. Kite charges, 1 lot. Entries 12:00 / 13:00 / 14:00 (13:00 = the live book)."""
import gzip
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

STOP = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
REC = Path("/Users/babunalluri/MyWork/atlas_lite/data/recordings")


def load(day):
    rows = {}
    with gzip.open(REC / f"structure-{day}.jsonl.gz", "rt") as fh:
        for l in fh:
            r = json.loads(l)
            pts = {int(r["atm"]): (r["ce"], r["pe"])}
            for w in (r.get("wings") or {}).values():
                pts[int(w["strike"])] = (w["ce"], w["pe"])
            rows[r["hm"]] = {"exp": r["expiry"], "atm": int(r["atm"]), "spot": r["spot"], "pts": pts}
    return rows


def px(row, k, i):
    pts = {s: v[i] for s, v in row["pts"].items() if v[i]}
    if k in pts:
        return pts[k]
    lo, hi = [s for s in pts if s < k], [s for s in pts if s > k]
    if lo and hi:
        a, b = max(lo), min(hi)
        return pts[a] + (pts[b] - pts[a]) * (k - a) / (b - a)
    return None


def trade(rows, entry):
    r0 = rows.get(entry)
    if not r0:
        return None
    k = r0["atm"]
    sale = [px(r0, k, 0) - 0.5, px(r0, k, 1) - 0.5]
    out, fills = [None, None], []
    for hm in sorted(h for h in rows if entry < h <= "15:10"):
        for i in (0, 1):
            if out[i] is None:
                p = px(rows[hm], k, i)
                if p is not None and ((STOP and p >= STOP * (sale[i] + 0.5)) or hm == "15:10"):
                    out[i] = p + 0.5
    if None in out:
        return None
    ch = kite_nfo_charges([(sale[0], 65, "sell"), (out[0], 65, "buy"), (sale[1], 65, "sell"), (out[1], 65, "buy")])["total"]
    return ((sale[0] - out[0]) + (sale[1] - out[1])) * 65 - ch


days = sorted(p.name[10:20] for p in REC.glob("structure-2026-*.jsonl.gz"))
for entry in ("12:00", "13:00", "14:00"):
    res = []
    for d in days:
        rows = load(d)
        if not rows or rows[min(rows)]["exp"] != d:
            continue
        p = trade(rows, entry)
        if p is not None:
            res.append((d, p))
    xs = [p for _, p in res]
    print(f"entry {entry}: expiries {len(xs)} total ₹{sum(xs):,.0f} avg ₹{mean(xs):,.0f} won {sum(1 for x in xs if x > 0)}/{len(xs)} "
          f"worst ₹{min(xs):,.0f} | " + " ".join(f"{d[5:]} {p:+,.0f}" for d, p in res))
