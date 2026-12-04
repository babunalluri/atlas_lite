"""LLM Buy V3 (Gemini 3.1 Pro, all session): 5-minute asks, no daily trade cap, target exit, V2 left as it was."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import atlas_lite.paper_llm_buy_v2 as v2
from atlas_lite.paper_llm_buy_v3 import CHECK_TIMES, MODEL, STRATEGY, SYSTEM_PROMPT, PaperLlmBuyV3, parse_answer

DAY = "2026-11-30"
ATM = 25600
CE, PE = f"NFO:NIFTY26D01{ATM}CE", f"NFO:NIFTY26D01{ATM}PE"


class Book:
    def __init__(self, ce: float = 100.0, pe: float = 95.0) -> None:
        self.px = {CE: ce, PE: pe}

    def get(self, s: str):
        p = self.px.get(s)
        return None if p is None else {"last_price": p, "bid": p - 0.5, "ask": p + 0.5}


class Decider:
    def __init__(self, *answers: dict) -> None:
        self.answers, self.seen = list(answers), []

    def decide(self, state: dict) -> dict:
        self.seen.append(state)
        return self.answers.pop(0) if self.answers else {"action": "WAIT", "day_type": "range", "confidence": "low"}


def t(hm: str, sec: int = 5) -> datetime:
    return datetime.fromisoformat(f"{DAY}T{hm}:{sec:02d}+05:30")


def feed(hm: str, close: float = 25600.0) -> dict:
    out, m = [], 9 * 60 + 15
    while f"{m // 60:02d}:{m % 60:02d}" < hm:
        out.append({"t": f"{DAY} {m // 60:02d}:{m % 60:02d}", "o": close, "h": close + 2, "l": close - 2, "c": close})
        m += 1
    return {"atm": ATM, "ce_symbol": CE, "pe_symbol": PE, "ce": 100.0, "pe": 95.0, "vix": 13.0, "vix_chg": 0.1,
            "expiry": "2026-12-01", "bars_today": out,
            "prev_day": {"open": 25500.0, "high": 25650.0, "low": 25450.0, "close": 25590.0}}


def mk(tmp_path: Path, *answers: dict) -> PaperLlmBuyV3:
    return PaperLlmBuyV3(path=tmp_path / "v3.jsonl", decider=Decider(*answers), macro=lambda: {})


def settle(b: PaperLlmBuyV3, hm: str, book: Book) -> dict | None:
    for _ in range(200):
        if b.asking is None:
            return None
        ev = b.on_frame(now=t(hm, 30), feed={}, book=book)
        if ev is not None:
            return ev
        time.sleep(0.005)
    raise AssertionError("no answer")


BUY = {"action": "BUY_CE", "day_type": "trend_up", "confidence": "medium", "thesis": "holding above the average",
       "invalidation_nifty": 25570.0, "target_nifty": 25640.0, "horizon_min": 45}


def test_constants_model_and_v2_untouched() -> None:
    assert STRATEGY == "llm_buy_v3" and MODEL == "google/gemini-3.1-pro-preview"
    assert CHECK_TIMES[0] == "09:20" and CHECK_TIMES[-1] == "14:45" and len(CHECK_TIMES) == 66
    assert "target_nifty" in SYSTEM_PROMPT and "Most\n  days the right answer is WAIT" not in SYSTEM_PROMPT
    assert v2.MODEL == "anthropic/claude-sonnet-5.5" and v2.MAX_TRADES == 2 and v2.STRATEGY == "llm_buy_v2"
    assert parse_answer(json.dumps(BUY))["target_nifty"] == 25640.0


def test_asks_every_5_minutes_and_trades_again_after_a_target_exit(tmp_path: Path) -> None:
    b = mk(tmp_path, BUY, BUY, BUY)
    book = Book()
    assert b.on_frame(now=t("09:20"), feed=feed("09:20"), book=book) is None and b.asking is not None
    ev = settle(b, "09:20", book)
    assert ev and ev["event"] == "open" and ev["target"] == 25640.0 and ev["invalidation"] == 25570.0
    out = b.on_frame(now=t("09:21"), feed=feed("09:21", close=25645.0), book=Book(ce=112.0))  # close at the target
    assert out and out["event"] == "close" and out["reason"] == "target" and out["pnl"] > 0
    for k, hm in enumerate(("09:25", "09:30")):  # every 5 minutes, and no daily cap
        b.on_frame(now=t(hm), feed=feed(hm), book=book)
        ev = settle(b, hm, book)
        assert ev and ev["event"] == "open"
        b.position = None  # flat again for the next ask (exit paths are tested above)
    assert b.trades == 3
    asks = [json.loads(x) for x in b.path.read_text().splitlines() if '"event":"ask"' in x]
    assert [a["hm"] for a in asks] == ["09:20", "09:25", "09:30"] and asks[0]["inputs"]["today"]["trades_left"] == "no daily limit"


def test_average_price_cross_and_06pct_stretch_triggers(tmp_path: Path) -> None:
    b = mk(tmp_path)
    f = feed("10:02")
    f["bars_today"][-1].update({"o": 25620.0, "h": 25622.0, "l": 25618.0, "c": 25620.0})  # last close jumps above the average
    why = b._triggers("10:02", f["bars_today"], f)
    assert "avg_price_cross_up" in why
    b.last_extreme["au"] = 10 * 60 + 2
    assert "avg_price_cross_up" not in b._triggers("10:20", feed("10:20")["bars_today"][:-1] + [f["bars_today"][-1]], f)
    g = feed("11:00", close=25600.0)
    g["bars_today"][-1].update({"c": 25600.0 * 1.0061, "h": 25600.0 * 1.0062})
    assert "stretch_up_0.6pct" in b._triggers("11:00", g["bars_today"], g)


class Flag:
    def __init__(self, on: bool = True) -> None:
        self.on = on

    def is_enabled(self) -> bool:
        return self.on


def opened(tmp_path: Path, book: Book, answer: dict = BUY) -> PaperLlmBuyV3:
    b = mk(tmp_path, answer)
    b.on_frame(now=t("09:20"), feed=feed("09:20"), book=book)
    ev = settle(b, "09:20", book)
    assert ev and ev["event"] == "open"
    return b


def test_invalidation_hard_stop_and_trailing_stop(tmp_path: Path) -> None:
    b = opened(tmp_path / "inv", Book())
    ev = b.on_frame(now=t("09:22"), feed=feed("09:22", close=25560.0), book=Book(ce=90.0))  # close below 25570
    assert ev and ev["reason"] == "invalidated"
    b = opened(tmp_path / "hard", Book())
    ev = b.on_frame(now=t("09:21", 10), feed={}, book=Book(ce=70.0))  # bid 69.5 <= 100.5 x 0.70
    assert ev and ev["reason"] == "hard_stop"
    b = opened(tmp_path / "trail", Book())
    assert b.on_frame(now=t("09:21", 10), feed={}, book=Book(ce=126.0)) is None  # +25%: trail armed
    ev = b.on_frame(now=t("09:21", 20), feed={}, book=Book(ce=112.0))  # gave back more than half of the gain
    assert ev and ev["reason"] == "trail_stop" and ev["pnl"] > 0


def test_pause_after_a_loss_late_answer_and_off_switch(tmp_path: Path) -> None:
    b = opened(tmp_path / "pause", Book())
    b.on_frame(now=t("09:22"), feed=feed("09:22", close=25560.0), book=Book(ce=90.0))  # a losing exit at 09:22
    b.on_frame(now=t("09:25"), feed=feed("09:25"), book=Book())
    assert b.asking is None and b.last_reject == "pause after a loss"
    b.on_frame(now=t("09:30"), feed=feed("09:30"), book=Book())
    assert b.asking is not None  # 8 minutes later: asks again
    late = mk(tmp_path / "late", BUY)
    late.on_frame(now=t("09:20"), feed=feed("09:20"), book=Book())
    for _ in range(200):
        if late._answer is not None:
            break
        time.sleep(0.005)
    late.asking["at"] -= 200  # the answer arrived after ANSWER_MAX_AGE_S
    assert late.on_frame(now=t("09:23"), feed={}, book=Book()) is None and late.position is None
    assert late.last_reject == "answer too late"
    off = PaperLlmBuyV3(path=tmp_path / "off.jsonl", decider=Decider(BUY), macro=lambda: {}, paper_flag=Flag(False))
    assert off.on_frame(now=t("09:20"), feed=feed("09:20"), book=Book()) is None and off.asking is None
    assert off.last_reject == "switched off"


def test_would_have_log_and_target_on_the_card(tmp_path: Path) -> None:
    b = mk(tmp_path, {"action": "WAIT", "day_type": "range", "confidence": "low"})
    b.on_frame(now=t("09:20"), feed=feed("09:20"), book=Book())
    settle(b, "09:20", Book())
    lines = [json.loads(x) for x in b.path.read_text().splitlines()]
    assert [e["event"] for e in lines][-1] == "would_have_open"
    c = opened(tmp_path / "card", Book())
    pos = c.snapshot(Book())["position"]
    assert pos["target"] == 25640.0 and pos["invalidation"] == 25570.0
    assert "no daily trade cap" in c.snapshot(Book())["window"]


def test_a_buy_that_meets_no_quote_is_retried_while_fresh(tmp_path: Path) -> None:
    b = mk(tmp_path / "retry", BUY)
    gone = Book()
    gone.px.pop(CE)  # the CE quote is missing when the answer lands
    b.on_frame(now=t("09:20"), feed=feed("09:20"), book=gone)
    assert settle(b, "09:20", gone) is None and b.position is None
    assert b.last_reject == "no quote: retrying" and b.pending_entry is not None
    assert not [x for x in b.path.read_text().splitlines() if '"would_have_open"' in x]  # not logged as a WAIT
    ev = b.on_frame(now=t("09:20", 50), feed={}, book=Book())  # quote back
    assert ev and ev["event"] == "open" and ev["leg"] == "ce" and b.pending_entry is None
    late = mk(tmp_path / "expire", BUY)
    late.on_frame(now=t("09:20"), feed=feed("09:20"), book=gone)
    settle(late, "09:20", gone)
    late.pending_entry[0]["at"] -= 200  # older than ANSWER_MAX_AGE_S
    assert late.on_frame(now=t("09:23"), feed={}, book=Book()) is None and late.position is None
    assert late.pending_entry is None and late.last_reject == "no quote before the answer expired"


def test_an_invalidation_exit_with_no_bid_retries_next_second(tmp_path: Path) -> None:
    b = opened(tmp_path / "exit", Book())
    gone = Book(ce=90.0)
    gone.px.pop(CE)
    assert b.on_frame(now=t("09:22"), feed=feed("09:22", close=25560.0), book=gone) is None and b.position
    ev = b.on_frame(now=t("09:22", 6), feed=feed("09:22", close=25560.0), book=Book(ce=90.0))
    assert ev and ev["reason"] == "invalidated" and b.position is None


def test_invalidation_is_at_least_one_15min_atr_within_20_to_80(tmp_path: Path) -> None:
    from atlas_lite.paper_llm_buy_v3 import atr_15m, invalidation_floor
    quiet = feed("10:00")["bars_today"]  # 4-pt candles: ATR well under 20
    assert atr_15m(quiet, "10:00") is not None and invalidation_floor(atr_15m(quiet, "10:00")) == 20.0
    assert atr_15m(quiet[:10], "09:25") is None and invalidation_floor(None) == 30.0  # no closed 15-min bar yet
    f = feed("10:20")
    for b in f["bars_today"]:  # a wild morning: 60-pt one-minute candles
        b["h"], b["l"] = b["c"] + 30, b["c"] - 30
    assert atr_15m(f["bars_today"], "10:20") == 60.0 and invalidation_floor(200.0) == 80.0
    b = PaperLlmBuyV3(path=tmp_path / "atr.jsonl", decider=Decider(BUY), macro=lambda: {})
    b.on_frame(now=t("10:20"), feed=f, book=Book())
    ev = settle(b, "10:20", Book())
    assert ev and ev["event"] == "open" and ev["invalidation_asked"] == 25570.0
    assert ev["atr_15m"] == 60.0 and ev["invalidation"] == 25540.0  # 30 pts asked -> widened to one ATR (60)
    asks = [json.loads(x) for x in b.path.read_text().splitlines() if '"event":"ask"' in x]
    assert asks[-1]["inputs"]["nifty"]["atr_15m_pts"] == 60.0 and asks[-1]["prompt"] == "v3.2"
