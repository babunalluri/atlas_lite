#!/usr/bin/env python3
"""Stress test: the two model vote books (main and aggressive copy, current code) replayed on every recorded day, with
the big-gap and big-move days pulled out (scratchpad only, no book change, no deploy).

Replay: the real PaperModelVote class, called each minute at second 3 with the dashboard feed of the minute before and
today's closed 1-min NIFTY candles (as live), quotes from the recorder (depth tape bid / ask within a few seconds; else
the structure tape's last price +-1 pt), Kite charges, square-off 15:14. Main book: top-10% cut + hurdle, flat for the
day after a trailing-SL sale. Aggressive: top-20% cut, no hurdle, may enter again after a trailing-SL sale (deployed
2 Dec evening). Day caches: data/replays/day_*.pkl / depth_*.pkl (built by scripts/llm_replay_day.py helpers).
"""

from __future__ import annotations

import importlib.util
import pickle
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("lrd", ROOT / "scripts/llm_replay_day.py")
lrd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lrd)  # type: ignore[union-attr]

from atlas_lite.paper_model_vote import (AGGR_CONF_CUT, AGGR_FLAT_AFTER_TRAIL, AGGR_NAME, AGGR_STRATEGY,  # noqa: E402
                                         PaperModelVote)

OUT = ROOT / "data/replays"


def day_data(day: str):
    c, dc = OUT / f"day_{day}.pkl", OUT / f"depth_{day}.pkl"
    if not c.exists():
        c.write_bytes(pickle.dumps(lrd.build_day(day)))
    if not dc.exists():
        dc.write_bytes(pickle.dumps(lrd.build_depth(day)))
    return pickle.loads(c.read_bytes()), pickle.loads(dc.read_bytes())


def run_day(day: str):
    D, depth = day_data(day)
    feed, bars = D["feed"], D["bars"]
    if not bars or not feed:
        return None
    tmp = Path(tempfile.mkdtemp())
    books = {
        "main": PaperModelVote(path=tmp / "m.jsonl"),
        "aggr": PaperModelVote(path=tmp / "a.jsonl", strategy=AGGR_STRATEGY, name=AGGR_NAME, conf_cut=AGGR_CONF_CUT,
                               hurdle_min_share=None, flat_after_trail=AGGR_FLAT_AFTER_TRAIL),
    }
    q = lrd.ReplayQuotes(D["px"], feed, depth)
    trades = {k: [] for k in books}
    for hm in [f"{h:02d}:{m:02d}" for h in range(9, 16) for m in range(60)]:
        if not ("09:16" <= hm <= "15:14"):
            continue
        prev = lrd._minute(hm, -1)
        if prev not in feed:
            continue
        f = {**feed[prev], "bars_today": [x for x in bars if x["t"][11:16] < hm]}
        now = datetime.fromisoformat(f"{day}T{hm}:03+05:30")
        q.at = now.hour * 3600 + now.minute * 60 + 3
        for name, b in books.items():
            ev = b.on_frame(now=now, feed=f, book=q)
            if ev and ev.get("event") in ("open", "close"):
                trades[name].append((hm, ev))
    o, c = bars[0]["o"], bars[-1]["c"]
    hi, lo = max(x["h"] for x in bars), min(x["l"] for x in bars)
    pc = (D.get("prev_day") or {}).get("close")
    gap = (o - pc) / pc * 100 if pc else None
    return {"gap": gap, "range": hi - lo, "oc": c - o, "pnl": {k: b.realized for k, b in books.items()},
            "n": {k: sum(1 for _, e in v if e["event"] == "open") for k, v in trades.items()}, "trades": trades}


def main() -> None:
    days = sorted({p.name[6:16] for p in (ROOT / "data/recordings").glob("depth-2026-*.jsonl*")})
    rows = {}
    for d in days:
        try:
            r = run_day(d)
        except Exception as exc:  # noqa: BLE001
            print(d, "skipped:", type(exc).__name__, exc)
            continue
        if r:
            rows[d] = r
    print(f"{'day':10} {'gap%':>6} {'range':>6} {'open->close':>11} | {'main':>8} n | {'aggr':>8} n")
    for d, r in rows.items():
        g = f"{r['gap']:+.2f}" if r["gap"] is not None else "  -  "
        flag = " <- big gap" if r["gap"] is not None and abs(r["gap"]) >= 0.5 else (" <- big move" if r["range"] >= 250 else "")
        print(f"{d} {g:>6} {r['range']:6.0f} {r['oc']:+11.0f} | {r['pnl']['main']:8,.0f} {r['n']['main']} | "
              f"{r['pnl']['aggr']:8,.0f} {r['n']['aggr']}{flag}")

    def agg(sel, label):
        for k in ("main", "aggr"):
            xs = [rows[d]["pnl"][k] for d in sel]
            if xs:
                print(f"  {label:32} {k}: days {len(xs):2d} total ₹{sum(xs):9,.0f} avg ₹{sum(xs)/len(xs):7,.0f} "
                      f"worst ₹{min(xs):8,.0f} best ₹{max(xs):8,.0f} trades {sum(rows[d]['n'][k] for d in sel)}")
    print()
    agg(list(rows), "all recorded days")
    agg([d for d, r in rows.items() if r["gap"] is not None and abs(r["gap"]) >= 0.5], "gap >= 0.5%")
    agg([d for d, r in rows.items() if r["gap"] is not None and abs(r["gap"]) >= 1.0], "gap >= 1.0%")
    agg([d for d, r in rows.items() if r["range"] >= 250], "day range >= 250 pts")
    agg([d for d, r in rows.items() if (r["gap"] is None or abs(r["gap"]) < 0.5) and r["range"] < 250], "quiet days")
    worst = sorted(((rows[d]["pnl"][k], d, k) for d in rows for k in ("main", "aggr")))[:4]
    print("\nworst book-days and their trades:")
    for p, d, k in worst:
        print(f"  {d} {k} ₹{p:,.0f}:")
        for hm, e in rows[d]["trades"][k]:
            if e["event"] == "open":
                print(f"     {hm} buy {e['leg'].upper()} {e['strike']} @ {e['fill']}")
            else:
                print(f"     {hm} sell @ {e['exit']} ₹{e['pnl']:,.0f} ({e['reason']})")


if __name__ == "__main__":
    main()
