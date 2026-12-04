"""Supertrend(7, 3) 1-minute stop-and-reverse paper book."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from atlas_lite.paper_supertrend_1m import PaperSupertrend1m

DAY = "2026-12-03"
CE, PE = "NFO:NIFTY26D0825800CE", "NFO:NIFTY26D0825800PE"


class Book:
    def get(self, s: str):
        return {"last_price": 100.0, "bid": 99.5, "ask": 100.5} if s in (CE, PE) else None


def hm_of(i: int) -> str:
    m = 9 * 60 + 15 + i
    return f"{m // 60:02d}:{m % 60:02d}"


def path() -> list[float]:
    """Up 3 pts a minute to 10:15, down 3 a minute to 11:30, then up again: two clear flips."""
    px = []
    for i in range(375):
        if i < 60:
            px.append(25800 + 3 * i)
        elif i < 135:
            px.append(25980 - 3 * (i - 60))
        else:
            px.append(25755 + 3 * (i - 135))
    return px


def feed(px: list[float], hm: str) -> dict:
    bars = []
    for i, c in enumerate(px):
        h = hm_of(i)
        if h >= hm:
            break
        o = px[i - 1] if i else c
        bars.append({"t": f"{DAY} {h}", "o": o, "h": max(o, c) + 1, "l": min(o, c) - 1, "c": c})
    return {"atm": 25800, "ce_symbol": CE, "pe_symbol": PE, "bars_today": bars}


def t(hm: str) -> datetime:
    return datetime.fromisoformat(f"{DAY}T{hm}:05+05:30")


def test_reverses_on_each_flip_and_squares_off(tmp_path: Path) -> None:
    px = path()
    b = PaperSupertrend1m(path=tmp_path / "st.jsonl")
    for i in range(1, 375):
        hm = hm_of(i)
        if hm > "15:10":
            break
        b.on_frame(now=t(hm), feed=feed(px, hm), book=Book())
    ev = [json.loads(x) for x in b.path.read_text().splitlines()]
    opens = [e for e in ev if e["event"] == "open"]
    closes = [e for e in ev if e["event"] == "close"]
    assert [e["leg"] for e in opens][:2] == ["pe", "ce"]  # down flip after the morning rise, then up again
    assert "flipped DOWN" in opens[0]["reason"] and "10:" in opens[0]["ts"][11:13] + ":"
    assert closes[0]["reason"] == "supertrend_flip" and closes[-1]["reason"] == "time_exit"
    assert len(opens) == len(closes) and b.position is None
    assert all(e.get("live_orders") is False for e in ev)


def test_no_entry_after_1500_and_restart_keeps_the_position(tmp_path: Path) -> None:
    b = PaperSupertrend1m(path=tmp_path / "r.jsonl")
    b._new_day(DAY)
    b._append({"event": "open", "ts": f"{DAY}T14:00:05+05:30", "day": DAY, "leg": "ce", "symbol": CE, "strike": 25800,
               "qty": 65, "fill": 100.5})
    again = PaperSupertrend1m(path=tmp_path / "r.jsonl")
    again._new_day(DAY)
    assert again.position and again.position["leg"] == "ce"
    px = [25900 - 3 * i for i in range(375)]  # straight down: the CE is against the trend
    ev = again.on_frame(now=t("15:05"), feed=feed(px, "15:05"), book=Book())
    assert ev and ev["event"] == "close" and again.position is None  # sold
    assert not [e for e in map(json.loads, again.path.read_text().splitlines())
                if e["event"] == "open" and e["ts"][11:16] > "15:00"]  # no new entry after 15:00
    assert "−₹2,000 a day" in again.snapshot(Book())["window"]


class GappyBook:
    """Quotes that can go missing for a symbol (4 Dec: a flip minute with no quote left the book flat)."""

    def __init__(self) -> None:
        self.missing: set[str] = set()

    def get(self, s: str):
        if s in self.missing or s not in (CE, PE):
            return None
        return {"last_price": 100.0, "bid": 99.5, "ask": 100.5}


def test_a_flip_with_a_missing_quote_is_bought_when_the_quote_returns(tmp_path: Path) -> None:
    px = path()
    b = PaperSupertrend1m(path=tmp_path / "gap.jsonl")
    book = GappyBook()
    book.missing = {PE}  # the first flip (DOWN, ~10:15) finds no PE quote
    for i in range(1, 200):
        hm = hm_of(i)
        b.on_frame(now=t(hm), feed=feed(px, hm), book=book)
        if b.last_reject == "no_quote":
            assert b.position is None and b.pending and b.pending[1] == "pe"
            ev = b.on_frame(now=t(hm).replace(second=40), feed=feed(px, hm), book=GappyBook())  # quote back
            assert ev and ev["event"] == "open" and ev["leg"] == "pe" and b.pending is None
            return
    raise AssertionError("no flip with a missing quote")


def test_a_missed_flip_minute_still_buys_the_next_minute(tmp_path: Path) -> None:
    """4 Dec 13:31: the flip minute passed without a trade; the next minute must still sell and buy."""
    px = path()
    b = PaperSupertrend1m(path=tmp_path / "late.jsonl")
    book = GappyBook()
    for i in range(1, 375):
        hm = hm_of(i)
        holding_pe = bool(b.position and b.position["leg"] == "pe")
        book.missing = {CE, PE} if holding_pe else set()  # no quotes at all while the PE is held
        prev_dir = b.last_dir
        b.on_frame(now=t(hm), feed=feed(px, hm), book=book)
        if holding_pe and prev_dir is False and b.last_dir is True:  # the UP flip minute, nothing could trade
            assert b.position and b.position["leg"] == "pe"
            hm2 = hm_of(i + 1)
            book.missing = set()
            b.on_frame(now=t(hm2), feed=feed(px, hm2), book=book)
            assert b.position and b.position["leg"] == "ce"  # sold the PE and bought the CE a minute late
            return
    raise AssertionError("no UP flip while holding the PE")
