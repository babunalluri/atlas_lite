"""Darvas box + Supertrend paper book: 15-minute bars, box breaks with the day's trend 11:45-14:00, Supertrend exit."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from atlas_lite.paper_darvas_st import PaperDarvasST, bars_15, box_break, supertrend_up

DAY = "2026-12-03"
CE, PE = "NFO:NIFTY26D0825800CE", "NFO:NIFTY26D0825800PE"


class Book:
    def __init__(self, ce: float = 100.0, pe: float = 100.0) -> None:
        self.px = {CE: ce, PE: pe}

    def get(self, s: str):
        p = self.px.get(s)
        return None if p is None else {"last_price": p, "bid": p - 0.5, "ask": p + 0.5}


def hm_of(i: int) -> str:
    m = 9 * 60 + 15 + i
    return f"{m // 60:02d}:{m % 60:02d}"


def path_down_afternoon() -> list[float]:
    """Flat-ish morning drifting down 0.4%, a box 11:00-12:00, then a breakdown and a slide; 1-minute closes."""
    px = []
    for i in range(375):
        if i < 105:            # 09:15-11:00: drift from 25,900 down to ~25,800
            px.append(25900 - i * 0.95)
        elif i < 165:          # 11:00-12:00: box 25,780-25,820
            px.append(25800 + (20 if (i // 7) % 2 else -20))
        elif i < 300:          # 12:00-14:15: slide down 2 pts a minute
            px.append(25775 - (i - 165) * 2.0)
        else:                  # bounce up 3 pts a minute to the close
            px.append(25505 + (i - 300) * 3.0)
    return px


def one_min(px: list[float], upto_hm: str) -> list[dict]:
    out = []
    for i, c in enumerate(px):
        hm = hm_of(i)
        if hm >= upto_hm:
            break
        o = px[i - 1] if i else c
        out.append({"t": f"{DAY} {hm}", "o": o, "h": max(o, c) + 1, "l": min(o, c) - 1, "c": c})
    return out


def feed(px: list[float], hm: str) -> dict:
    return {"atm": 25800, "ce_symbol": CE, "pe_symbol": PE, "bars_today": one_min(px, hm)}


def t(hm: str, sec: int = 5) -> datetime:
    return datetime.fromisoformat(f"{DAY}T{hm}:{sec:02d}+05:30")


def ledger(b: PaperDarvasST) -> list[dict]:
    return [json.loads(x) for x in b.path.read_text().splitlines() if x.strip()]


def test_helpers_build_bars_box_and_supertrend() -> None:
    px = path_down_afternoon()
    bars = bars_15(one_min(px, "15:30"))
    assert bars[0]["end"] == "09:30" and bars[1]["end"] == "09:45" and all(b["n"] == 15 for b in bars)
    up = supertrend_up(bars)
    assert up[:9] == [None] * 9 and up[-6] is False  # down on the afternoon slide
    side, box = box_break([{"h": 10, "l": 9, "c": 9.5}, {"h": 9.8, "l": 9.2, "c": 9.4}, {"h": 9.9, "l": 9.1, "c": 9.5},
                           {"h": 9.7, "l": 9.3, "c": 9.6}, {"h": 9.6, "l": 9.4, "c": 9.5}, {"h": 9.6, "l": 9.4, "c": 9.5},
                           {"h": 9.6, "l": 9.4, "c": 9.5}, {"h": 9.5, "l": 8.5, "c": 8.8}])
    assert side == -1 and box == {"top": 10, "bottom": 9.1}


def test_buys_the_put_on_an_afternoon_breakdown_and_sells_on_the_supertrend_flip(tmp_path: Path) -> None:
    px = path_down_afternoon()
    b = PaperDarvasST(path=tmp_path / "d.jsonl")
    opened = closed = None
    for i in range(1, 375):
        hm = hm_of(i)
        if hm > "15:10":
            break
        ev = b.on_frame(now=t(hm), feed=feed(px, hm), book=Book())
        if ev and ev["event"] == "open":
            opened = ev
        if ev and ev["event"] == "close":
            closed = ev
            break
    assert opened and opened["leg"] == "pe" and opened["fill"] == 100.5 and "below the Darvas box" in opened["reason"]
    assert "11:45" <= opened["ts"][11:16] <= "14:15" and opened["move_pct"] <= -0.3
    assert closed and closed["reason"] in ("supertrend_flip", "time_exit")
    assert all(e.get("live_orders") is False for e in ledger(b))


def test_no_entry_against_the_trend_or_outside_the_window(tmp_path: Path) -> None:
    px = [25800 + (20 if (i // 7) % 2 else -20) for i in range(375)]  # flat day: breaks only inside the noise
    b = PaperDarvasST(path=tmp_path / "flat.jsonl")
    for i in range(1, 356):
        hm = hm_of(i)
        assert b.on_frame(now=t(hm), feed=feed(px, hm), book=Book()) is None or not ledger(b)
    assert not b.path.exists() or not [e for e in ledger(b) if e["event"] == "open"]


def test_time_exit_and_restart(tmp_path: Path) -> None:
    b = PaperDarvasST(path=tmp_path / "r.jsonl")
    b._new_day(DAY)
    b._append({"event": "open", "ts": f"{DAY}T13:00:05+05:30", "day": DAY, "leg": "pe", "symbol": PE, "strike": 25800,
               "qty": 65, "fill": 100.5})
    again = PaperDarvasST(path=tmp_path / "r.jsonl")
    again._new_day(DAY)
    assert again.position and again.position["leg"] == "pe"
    ev = again.on_frame(now=t("15:10", 1), feed={}, book=Book(pe=120.0))
    assert ev and ev["event"] == "close" and ev["reason"] == "time_exit" and ev["exit"] == 119.5
    snap = again.snapshot(Book())
    assert snap["book"] == "darvas_st" and "Supertrend(10, 3)" in snap["window"]
