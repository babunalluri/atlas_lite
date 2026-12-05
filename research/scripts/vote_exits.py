#!/usr/bin/env python3
"""Exit rules for the two model vote books (operator 4 Dec 2026: "Shall we add exit rules to Model vote books?").

FROZEN before running. The real PaperModelVote code (main: top 10% + hurdle, flat after a trailing-SL sale;
aggressive: top 20%, no hurdle, may enter again) replayed minute by minute on every recorded day (as in
vote_gap_stress.py: depth-tape bid / ask, else structure tape +-1, Kite charges, square-off 15:14), with ONE extra exit
added on top of today's exits (vote reversal, NIFTY trail +80 / half back, 15:14). Checked once a minute on the closed
candle, like the trail:
  opt25 / opt30  : the option's bid <= (1 - 25% / 30%) x the buy price
  nifty40 / nifty60: NIFTY closed 40 / 60 pts against the trade since the buy
  time60 / time90: held 60 / 90 minutes and the bid is not above the buy price
After one of these stops the book may enter again, but not on the same side for 30 minutes (else the next confident
vote would buy the same option straight back).
Adopt only if better than 'base' for BOTH books on the total AND on the median day, and the worst day is not worse.
"""

from __future__ import annotations

import importlib.util
import pickle
import statistics
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("lrd", ROOT / "scripts/llm_replay_day.py")
lrd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lrd)  # type: ignore[union-attr]

from atlas_lite.paper_model_vote import (AGGR_CONF_CUT, AGGR_FLAT_AFTER_TRAIL, AGGR_NAME, AGGR_STRATEGY,  # noqa: E402
                                         PaperModelVote, VoteModels)

OUT = ROOT / "data/replays"
VARIANTS = {"base": {}, "opt25": {"opt_stop": 0.25}, "opt30": {"opt_stop": 0.30}, "nifty40": {"nifty_stop": 40.0},
            "nifty60": {"nifty_stop": 60.0}, "time60": {"timeout": 60}, "time90": {"timeout": 90}}
SAME_SIDE_BLOCK_MIN = 30


def _m(ts: str) -> int:
    return int(ts[11:13]) * 60 + int(ts[14:16])


@dataclass
class StopVote(PaperModelVote):
    opt_stop: float | None = None
    nifty_stop: float | None = None
    timeout: int | None = None
    block: tuple[str, int] | None = None  # (leg, until minute)

    def _trail_step(self, now: datetime, book: Any, candle: str, nifty: float) -> dict[str, Any] | None:
        note = super()._trail_step(now, book, candle, nifty)
        if note and note.get("sold"):
            return note
        pos = self.position
        if pos is None:
            return note
        bid = self._sell_px(book, str(pos["symbol"]))
        fill = float(pos["fill"])
        why = None
        if self.opt_stop and bid is not None and bid <= fill * (1 - self.opt_stop):
            why = "opt_stop"
        tr = self.trail
        if why is None and self.nifty_stop and tr and tr.get("c0") is not None:
            if (nifty - tr["c0"]) * (1 if pos["leg"] == "ce" else -1) <= -self.nifty_stop:
                why = "nifty_stop"
        if why is None and self.timeout and bid is not None and bid <= fill:
            if _m(now.isoformat()) - _m(str(pos["opened_at"])) >= self.timeout:
                why = "time_stop"
        if why is None:
            return note
        leg = pos["leg"]
        ev = self._close(now, book, why)
        if ev is None:
            return note
        self.trail = None
        self.block = (leg, _m(now.isoformat()) + SAME_SIDE_BLOCK_MIN)
        return {**(note or {}), "sold": ev}

    def _log_vote(self, *a: Any, **k: Any) -> None:  # the per-minute vote lines are not needed here
        return None

    def _open_vote(self, now: datetime, feed: dict[str, Any], book: Any, v: dict[str, Any],
                   nifty: float | None = None) -> dict[str, Any] | None:
        if self.block and v["leg"] == self.block[0] and _m(now.isoformat()) < self.block[1]:
            return None
        return super()._open_vote(now, feed, book, v, nifty)


def day_data(day: str):
    c, dc = OUT / f"day_{day}.pkl", OUT / f"depth_{day}.pkl"
    if not c.exists():
        c.write_bytes(pickle.dumps(lrd.build_day(day)))
    if not dc.exists():
        dc.write_bytes(pickle.dumps(lrd.build_depth(day)))
    return pickle.loads(c.read_bytes()), pickle.loads(dc.read_bytes())


MODELS = VoteModels()


def run_day(day: str) -> dict[str, dict[str, tuple[float, int, list]]] | None:
    D, depth = day_data(day)
    feed, bars = D["feed"], D["bars"]
    if not bars or not feed:
        return None
    tmp = Path(tempfile.mkdtemp())
    books: dict[tuple[str, str], StopVote] = {}
    for var, kw in VARIANTS.items():
        books[("main", var)] = StopVote(path=tmp / f"m_{var}.jsonl", models=VoteModels(), **kw)
        books[("aggr", var)] = StopVote(path=tmp / f"a_{var}.jsonl", strategy=AGGR_STRATEGY, name=AGGR_NAME,
                                        conf_cut=AGGR_CONF_CUT, hurdle_min_share=None,
                                        flat_after_trail=AGGR_FLAT_AFTER_TRAIL, models=VoteModels(), **kw)
    q = lrd.ReplayQuotes(D["px"], feed, depth)
    reasons: dict[tuple[str, str], list[str]] = {k: [] for k in books}
    for hm in [f"{h:02d}:{m:02d}" for h in range(9, 16) for m in range(60)]:
        if not ("09:16" <= hm <= "15:14"):
            continue
        prev = lrd._minute(hm, -1)
        if prev not in feed:
            continue
        f = {**feed[prev], "bars_today": [x for x in bars if x["t"][11:16] < hm]}
        now = datetime.fromisoformat(f"{day}T{hm}:03+05:30")
        q.at = now.hour * 3600 + now.minute * 60 + 3
        for k, b in books.items():
            b.on_frame(now=now, feed=f, book=q)
    out: dict[str, dict[str, tuple[float, int, list]]] = {"main": {}, "aggr": {}}
    import json
    for (bk, var), b in books.items():
        ev = [json.loads(x) for x in b.path.read_text().splitlines()] if b.path.exists() else []
        closes = [e for e in ev if e.get("event") == "close"]
        out[bk][var] = (b.realized, sum(1 for e in ev if e.get("event") == "open"), [e.get("reason") for e in closes])
    return out


def main() -> None:
    days = sorted({p.name[6:16] for p in (ROOT / "data/recordings").glob("depth-2026-*.jsonl*")})
    res: dict[str, Any] = {}
    for d in days:
        try:
            r = run_day(d)
        except Exception as exc:  # noqa: BLE001
            print(d, "skipped:", type(exc).__name__, exc, flush=True)
            continue
        if r:
            res[d] = r
            print(d, " ".join(f"{bk}:{var}={r[bk][var][0]:+.0f}" for bk in ("main", "aggr") for var in ("base", "opt30", "nifty60", "time60")), flush=True)
    print(f"\n{len(res)} days ({min(res)} .. {max(res)})")
    for bk in ("main", "aggr"):
        base = [res[d][bk]["base"][0] for d in res]
        print(f"\n{bk}:")
        for var in VARIANTS:
            xs = [res[d][bk][var][0] for d in res]
            n = sum(res[d][bk][var][1] for d in res)
            stops = sum(1 for d in res for r in res[d][bk][var][2] if r in ("opt_stop", "nifty_stop", "time_stop"))
            diff = [a - b for a, b in zip(xs, base)]
            sd = statistics.pstdev(diff) if len(diff) > 1 else 0
            t = (statistics.mean(diff) / (sd / len(diff) ** 0.5)) if sd else 0.0
            print(f"  {var:8} total ₹{sum(xs):+9,.0f}  median day ₹{statistics.median(xs):+7,.0f}  worst ₹{min(xs):+8,.0f}  "
                  f"best ₹{max(xs):+8,.0f}  trades {n:3d}  stops {stops:3d}  vs base ₹{sum(diff):+8,.0f} (t {t:+.1f}), "
                  f"better on {sum(1 for x in diff if x > 1)} / worse on {sum(1 for x in diff if x < -1)} days")


if __name__ == "__main__":
    main()
