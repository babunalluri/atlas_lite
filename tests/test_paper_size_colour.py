"""Size + colour paper book: OI writing flow (colour) + big-hour forecast (size), every 15 min."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from atlas_lite.paper_size_colour import BIG_CUT, SLOTS, PaperSizeColour, chain_symbol, size_forecast

ATM = 25700
CE = f"NFO:NIFTY26D08{ATM}CE"
PE = f"NFO:NIFTY26D08{ATM}PE"


class Book:
    """Quotes with OI for every strike; `pe_add` / `ce_add` raise the OI of the near strikes."""

    def __init__(self, pe_add: float = 0.0, ce_add: float = 0.0, px: float = 150.0) -> None:
        self.pe_add, self.ce_add, self.px = pe_add, ce_add, px

    def get(self, s: str):
        side = s[-2:]
        add = self.pe_add if side == "PE" else self.ce_add
        return {"last_price": self.px, "bid": self.px - 0.5, "ask": self.px + 0.5, "oi": 1_000_000.0 + add}


def t(day: str, hm: str, sec: int = 5) -> datetime:
    return datetime.fromisoformat(f"{day}T{hm}:{sec:02d}+05:30")


def feed(day: str, hm: str, wild: bool = True, vix: float = 15.0) -> dict:
    bars, m = [], 9 * 60 + 15
    while f"{m // 60:02d}:{m % 60:02d}" < hm:
        r = 30.0 if wild else 2.0
        bars.append({"t": f"{day} {m // 60:02d}:{m % 60:02d}", "o": 25700.0, "h": 25700 + r, "l": 25700 - r, "c": 25700.0})
        m += 1
    return {"atm": ATM, "ce_symbol": CE, "pe_symbol": PE, "spot": 25700.0, "vix": vix, "bars_today": bars,
            "prev_day": {"close": 25600.0}}


def seed_history(path: Path, days: int = 5) -> None:
    """Readings from earlier days: scores spread from -0.1 to +0.1, so +-0.06 sits at the 20th / 80th percentiles."""
    with path.open("a", encoding="utf-8") as f:
        for i in range(days):
            for k in range(19):
                f.write(json.dumps({"event": "slot", "day": f"2026-11-{10 + i:02d}", "colour_score": -0.1 + k * 0.2 / 18},
                                   separators=(",", ":")) + "\n")


def test_symbols_and_size_forecast() -> None:
    assert chain_symbol(CE, ATM, 25800, "PE") == "NFO:NIFTY26D0825800PE"
    wild = size_forecast(feed("2026-12-07", "11:00")["bars_today"], 25600.0, 18.0, 15.0, 16.0, "11:00", 0)
    calm = size_forecast(feed("2026-12-07", "11:00", wild=False)["bars_today"], 25600.0, 12.0, 12.0, 12.0, "11:00", 0)
    assert wild is not None and calm is not None and wild > BIG_CUT > calm
    assert SLOTS[0] == "10:00" and SLOTS[-1] == "14:30" and len(SLOTS) == 19


def test_warm_up_logs_only(tmp_path: Path) -> None:
    b = PaperSizeColour(path=tmp_path / "w.jsonl")
    day = "2026-12-07"
    b.on_frame(now=t(day, "09:20"), feed=feed(day, "09:20"), book=Book())
    assert b.base_oi and all(v == 1_000_000.0 for v in b.base_oi.values())
    assert b.on_frame(now=t(day, "10:00"), feed=feed(day, "10:00"), book=Book(pe_add=200_000)) is None
    assert b.position is None and "warming up (0/5" in b.last_slot["action"]
    ev = [json.loads(x) for x in b.path.read_text().splitlines()]
    assert [e["event"] for e in ev] == ["base", "slot"] and ev[1]["colour_score"] > 0


def test_lean_up_and_big_hour_buys_ce_then_sells_after_60_min(tmp_path: Path) -> None:
    path = tmp_path / "b.jsonl"
    seed_history(path)
    b = PaperSizeColour(path=path)
    day = "2026-12-07"
    b.on_frame(now=t(day, "09:20"), feed=feed(day, "09:20"), book=Book())
    ev = b.on_frame(now=t(day, "10:00"), feed=feed(day, "10:00"), book=Book(pe_add=200_000))
    assert ev and ev["event"] == "open" and ev["leg"] == "ce" and ev["size_forecast"] >= BIG_CUT
    assert b.last_slot["colour"] == 1 and b.last_slot["big"]
    assert b.on_frame(now=t(day, "10:30"), feed=feed(day, "10:30"), book=Book(px=160.0)) is None  # still holding
    out = b.on_frame(now=t(day, "11:00", 1), feed={}, book=Book(px=170.0))
    assert out and out["event"] == "close" and out["reason"] == "time_exit" and out["pnl"] > 0
    calm = PaperSizeColour(path=tmp_path / "c.jsonl")
    seed_history(calm.path)
    calm.on_frame(now=t(day, "09:20"), feed=feed(day, "09:20", wild=False, vix=12.0), book=Book())
    assert calm.on_frame(now=t(day, "10:00"), feed=feed(day, "10:00", wild=False, vix=12.0), book=Book(pe_add=200_000)) is None
    assert calm.last_slot["action"] == "colour, but a small hour expected"


def test_lean_down_buys_pe_and_restart_keeps_the_0920_base(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    seed_history(path)
    day = "2026-12-07"
    b = PaperSizeColour(path=path)
    b.on_frame(now=t(day, "09:20"), feed=feed(day, "09:20"), book=Book())
    again = PaperSizeColour(path=path)  # restart after 09:20: OI has moved since
    ev = again.on_frame(now=t(day, "10:15"), feed=feed(day, "10:15"), book=Book(ce_add=200_000))
    assert again.base_oi == b.base_oi
    assert ev and ev["leg"] == "pe" and again.last_slot["colour"] == -1
    assert all(e.get("live_orders") is not True for e in map(json.loads, path.read_text().splitlines()))


class PartialBook(Book):
    """Only the ATM strike has OI (the first seconds after the open)."""

    def get(self, s: str):
        q = super().get(s)
        return q if f"{ATM}" in s else {**q, "oi": None}


def test_base_waits_for_most_strikes_until_0925(tmp_path: Path) -> None:
    b = PaperSizeColour(path=tmp_path / "p.jsonl")
    day = "2026-12-07"
    b.on_frame(now=t(day, "09:20"), feed=feed(day, "09:20"), book=PartialBook())
    assert not b.base_oi and "09:20 OI base: 2/50" in str(b.last_reject)
    b.on_frame(now=t(day, "09:21"), feed=feed(day, "09:21"), book=Book())  # the chain has ticked: base taken
    assert len(b.base_oi) == 50
    late = PaperSizeColour(path=tmp_path / "l.jsonl")
    late.on_frame(now=t(day, "09:25"), feed=feed(day, "09:25"), book=PartialBook())  # 09:25: take what there is
    assert len(late.base_oi) == 2
