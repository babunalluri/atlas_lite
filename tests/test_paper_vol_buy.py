"""Vol-buy paper book: size model vs straddle price, ATM straddle, +50% / -25% / 15:10."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from atlas_lite.paper_vol_buy import PaperVolBuy, TreeModel, build_inputs, chain_symbol, trading_days_after

DAY, EXPIRY = "2026-12-03", "2026-12-08"  # Thursday; expiry the next Tuesday
ATM = 25700
CE0 = f"NFO:NIFTY26D08{ATM}CE"


class Book:
    def __init__(self, px: float = 10.0) -> None:
        self.px = px

    def get(self, s: str):
        return {"last_price": self.px, "bid": self.px - 0.5, "ask": self.px + 0.5}


def t(hm: str, sec: int = 5, day: str = DAY) -> datetime:
    return datetime.fromisoformat(f"{day}T{hm}:{sec:02d}+05:30")


def feed(hm: str, day: str = DAY, expiry: str = EXPIRY) -> dict:
    bars, m = [], 9 * 60 + 15
    while f"{m // 60:02d}:{m % 60:02d}" < hm:
        bars.append({"t": f"{day} {m // 60:02d}:{m % 60:02d}", "o": 25700.0, "h": 25720.0, "l": 25680.0, "c": 25700.0})
        m += 1
    return {"atm": ATM, "ce_symbol": CE0, "pe_symbol": CE0[:-2] + "PE", "expiry": expiry, "vix": 15.0, "vix_chg": 0.4,
            "bars_today": bars}


def seed(tmp: Path) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    d = {f"2026-11-{k:02d}": {"o": 25600.0, "h": 25800.0, "l": 25500.0, "c": 25650.0 + k, "vix_close": 14.5}
         for k in (24, 25, 26, 27, 30)}
    p = tmp / "vol_buy_daily.json"
    p.write_text(json.dumps(d))
    return p


def mk(tmp: Path) -> PaperVolBuy:
    return PaperVolBuy(path=tmp / "vb.jsonl", daily_path=seed(tmp))


def test_exported_model_matches_sklearn_and_helpers() -> None:
    m = TreeModel()
    assert len(m.trees) == 300 and len(m.features) == 19 and 1.0 < m.r_cut < 1.3
    for s in m.parity:
        assert abs(m.predict(s["x"]) - s["y"]) < 1e-6
    assert chain_symbol(CE0, ATM, 25650, "PE") == "NFO:NIFTY26D0825650PE"
    from datetime import date
    assert trading_days_after(date(2026, 12, 3), date(2026, 12, 8)) == 3  # Fri, Mon, Tue
    x = build_inputs(feed("10:00")["bars_today"], [{"o": 1.0, "h": 1.0, "l": 1.0, "c": 1.0, "vix_close": 1.0}] * 5,
                     15.0, 0.4, 15.2, "09:59", 3, 600)
    assert x is not None and len(x) == 19 and x[-1] == 310.0


def test_buys_the_straddle_when_the_price_is_cheap_and_takes_profit(tmp_path: Path) -> None:
    b = mk(tmp_path)
    assert b.on_frame(now=t("09:30"), feed=feed("09:30"), book=Book(10.0)) is not None  # tiny straddle: R far above the cut
    assert b.position and b.position["cost"] == 21.0 and b.last_slot["action"] == "buy straddle"
    assert b.last_slot["R"] >= b.last_slot["cut"]
    assert b.on_frame(now=t("09:31", 10), feed={}, book=Book(13.0)) is None  # value 25 < 31.5
    ev = b.on_frame(now=t("09:32", 10), feed={}, book=Book(16.5))  # bids 16 + 16 = 32 >= 1.5 x 21
    assert ev and ev["reason"] == "take_profit" and ev["pnl_trade"] > 0 and b.position is None
    b.on_frame(now=t("10:00"), feed=feed("10:00"), book=Book(10.0))
    assert b.position is None and b.last_slot["action"] == "already traded today"
    lines = [json.loads(x) for x in b.path.read_text().splitlines()]
    assert sum(1 for e in lines if e["event"] == "open") == 2 and sum(1 for e in lines if e["event"] == "close") == 2
    assert all(e.get("live_orders") is False for e in lines)


def test_no_trade_when_priced_rich_on_expiry_or_without_history(tmp_path: Path) -> None:
    rich = mk(tmp_path / "rich")
    rich.on_frame(now=t("09:30"), feed=feed("09:30"), book=Book(400.0))
    assert rich.position is None and rich.last_slot["action"].startswith("no trade: the price already covers")
    exp = mk(tmp_path / "exp")
    exp.on_frame(now=t("09:30"), feed=feed("09:30", expiry=DAY), book=Book(10.0))
    assert exp.position is None and exp.last_slot["action"] == "expiry day: no trade"
    bare = PaperVolBuy(path=tmp_path / "bare.jsonl", daily_path=tmp_path / "none.json")
    bare.on_frame(now=t("09:30"), feed=feed("09:30"), book=Book(10.0))
    assert bare.position is None and "not enough history (0/5" in bare.last_slot["action"]


def test_stop_restart_and_daily_record(tmp_path: Path) -> None:
    b = mk(tmp_path)
    b.on_frame(now=t("11:00"), feed=feed("11:00"), book=Book(10.0))
    again = PaperVolBuy(path=b.path, daily_path=b.daily_path)  # restart while holding
    again._new_day(DAY)
    assert again.position and again.position["cost"] == 21.0 and again.traded_today
    ev = again.on_frame(now=t("11:05", 10), feed={}, book=Book(8.0))  # bids 7.5 + 7.5 = 15 <= 0.75 x 21
    assert ev and ev["reason"] == "stop" and ev["pnl_trade"] < 0
    assert again.decision_due(t("15:29"))
    again.on_frame(now=t("15:29"), feed=feed("15:29"), book=Book())
    hist = json.loads(b.daily_path.read_text())
    assert DAY in hist and hist[DAY]["vix_close"] == 15.0 and hist[DAY]["c"] == 25700.0
    assert not again.decision_due(t("15:30"))
