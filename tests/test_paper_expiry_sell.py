"""Expiry-week selling paper books (expiry-eve strangle, expiry-day straddle)."""

from __future__ import annotations

import json
import math
from datetime import date, datetime
from pathlib import Path

from atlas_lite.paper_expiry_sell import PaperExpirySell, lots_for_vix, nearest

EXPIRY = date(2026, 11, 3)  # Tuesday
EVE = "2026-11-02"  # Monday: one session before expiry
F0 = 23000
STRIKES = list(range(20000, 26050, 50))


def sym(k: int, opt: str) -> str:
    return f"NFO:NIFTY26N03{k}{opt}"


def chain(F: float = F0, scale: float = 1.0, bump: dict[str, float] | None = None) -> dict[str, dict]:
    rows = {}
    for k in STRIKES:
        for opt in ("CE", "PE"):
            intrinsic = max(0.0, (F - k) if opt == "CE" else (k - F))
            px = max(0.05, round(intrinsic + scale * 120 * math.exp(-abs(k - F) / 200), 2))
            px = (bump or {}).get(sym(k, opt), px)
            rows[sym(k, opt)] = {"last_price": px, "bid": max(0.05, px - 0.5), "ask": px + 0.5}
    return rows


class Book:
    def __init__(self, rows: dict) -> None:
        self.rows = rows

    def get(self, s: str):
        return self.rows.get(s)


def t(day: str, hm: str) -> datetime:
    return datetime.fromisoformat(f"{day}T{hm}:00+05:30")


def eve(tmp_path: Path, wing: float | None = 0.05) -> PaperExpirySell:
    return PaperExpirySell(path=tmp_path / "eve.jsonl", strategy="expiry_eve_strangle", sessions=1, dist=0.005,
                           wing_pct=wing, stop=1.0)


def day(tmp_path: Path) -> PaperExpirySell:
    return PaperExpirySell(path=tmp_path / "day.jsonl", strategy="expiry_day_straddle", sessions=0, dist=0.0,
                           wing_pct=0.05, stop=0.5, min_vix=13.0)


def frame(b: PaperExpirySell, now: datetime, rows: dict, vix: float | None = 15.0, allow: bool = True):
    return b.on_frame(now=now, book=Book(rows), expiry=EXPIRY, strikes=STRIKES, option_symbol=sym, atm=F0,
                      vix=vix, allow_entry=allow)


def ledger(b: PaperExpirySell) -> list[dict]:
    return [json.loads(x) for x in b.path.read_text().splitlines() if x.strip()]


def test_helpers() -> None:
    assert nearest([22850, 22900, 22950], 22910) == 22900
    assert lots_for_vix(30.0) == 1 and lots_for_vix(None) == 1  # 1 lot always by default
    assert lots_for_vix(16.9, 17.0) == 1 and lots_for_vix(17.0, 17.0) == 2


def test_eve_strangle_enters_once_with_wings_first(tmp_path: Path) -> None:
    b = eve(tmp_path)
    assert frame(b, t("2026-10-30", "09:20"), chain()) is None  # two sessions before: not this book
    assert frame(b, t(EVE, "09:15"), chain()) is None  # before 09:16
    ev = frame(b, t(EVE, "09:17"), chain())
    assert ev and ev["event"] == "open" and ev["lots"] == 1 and ev["qty"] == 65
    legs = [(x["strike"], x["opt"], x["sign"]) for x in ev["legs"]]
    assert legs[:2] == [(24150, "CE", 1), (21850, "PE", 1)]  # wings first, nearest F +- 5%
    assert legs[2:] == [(23100, "CE", -1), (22900, "PE", -1)]  # nearest F +- 0.5%
    assert frame(b, t(EVE, "09:18"), chain()) is None  # one trade per expiry


def test_eve_strangle_1pct_book_sells_two_naked_legs_at_one_percent(tmp_path: Path) -> None:
    from atlas_lite.paper_expiry_sell import BOOKS

    cfg = BOOKS["expiry_eve_strangle_1pct"]
    assert (cfg["index"], cfg["sessions"], cfg["dist"], cfg["wing_pct"], cfg["stop"], cfg["min_vix"]) == \
        ("nifty", 1, 0.01, None, 1.0, None)
    b = PaperExpirySell(path=tmp_path / "eve1.jsonl", strategy="expiry_eve_strangle_1pct", sessions=cfg["sessions"],
                        dist=cfg["dist"], wing_pct=cfg["wing_pct"], stop=cfg["stop"], min_vix=cfg["min_vix"])
    ev = frame(b, t(EVE, "09:17"), chain(), vix=None)  # no VIX gate: enters without a VIX quote
    assert ev and ev["event"] == "open" and ev["qty"] == 65
    assert [(x["strike"], x["opt"], x["sign"]) for x in ev["legs"]] == [(23250, "CE", -1), (22750, "PE", -1)]


def test_eve_strangle_leg_stop_then_expiry_close(tmp_path: Path) -> None:
    b = eve(tmp_path, wing=None)
    frame(b, t(EVE, "09:17"), chain())
    ce = b.position.legs[0]
    assert ce.opt == "CE" and ce.sign < 0
    rows = chain(bump={ce.symbol: ce.entry * 2.05})
    ev = frame(b, t(EVE, "11:00"), rows)
    assert ev and ev["event"] == "leg_stop" and ev["leg"] == ce.symbol
    assert frame(b, t(EVE, "15:25"), rows) is None  # carried overnight
    b2 = eve(tmp_path, wing=None)  # restart restores the stopped leg
    assert b2.position is not None and b2.position.legs[0].exit is not None
    close = frame(b2, t("2026-11-03", "15:14"), chain(scale=0.1))
    assert close and close["event"] == "close" and close["reason"] == "expiry" and close["pnl_known"]
    stop_loss = (ce.fill - ev["exit"]) * 65
    assert close["pnl_gross"] > stop_loss  # the put decayed, recovering part of the call's stop loss


def test_expiry_day_straddle_skips_low_vix_and_stays_one_lot_at_high_vix(tmp_path: Path) -> None:
    b = day(tmp_path)
    assert frame(b, t(EVE, "09:17"), chain()) is None  # not expiry day
    assert frame(b, t("2026-11-03", "09:17"), chain(), vix=12.4) is None
    assert ledger(b)[-1]["event"] == "skip" and b.last_reject.startswith("vix_12.4")
    assert frame(b, t("2026-11-03", "09:18"), chain(), vix=20.0) is None  # decided for this expiry
    b2 = day(tmp_path / "x")
    ev = frame(b2, t("2026-11-03", "09:17"), chain(), vix=18.0)
    assert ev["event"] == "open" and ev["lots"] == 1 and ev["qty"] == 65
    assert [(x["strike"], x["sign"]) for x in ev["legs"] if x["sign"] < 0] == [(23000, -1), (23000, -1)]


def test_expiry_day_straddle_closes_when_both_legs_stop(tmp_path: Path) -> None:
    b = day(tmp_path)
    frame(b, t("2026-11-03", "09:17"), chain())
    shorts = [leg for leg in b.position.legs if leg.sign < 0]
    rows = chain(bump={leg.symbol: leg.entry * 1.6 for leg in shorts})
    ev = frame(b, t("2026-11-03", "10:00"), rows)
    assert ev and ev["event"] == "close" and ev["reason"] == "all_legs_stopped"
    assert sum(1 for e in ledger(b) if e["event"] == "leg_stop") == 2
    assert ev["pnl"] < 0


def test_missed_expiry_books_unknown_pnl(tmp_path: Path) -> None:
    b = eve(tmp_path)
    frame(b, t(EVE, "09:17"), chain())
    ev = frame(b, t("2026-11-04", "09:20"), chain())
    assert ev["reason"] == "expiry_missed" and ev["pnl"] is None


def test_vix_skip_survives_restart_and_missing_vix_is_retried(tmp_path: Path) -> None:
    b = day(tmp_path)
    assert frame(b, t("2026-11-03", "09:16"), chain(), vix=None) is None
    assert b.last_reject == "no_vix" and b.entered_for == ""  # retried, not skipped
    frame(b, t("2026-11-03", "09:17"), chain(), vix=12.0)
    b2 = day(tmp_path)  # restart inside the entry window
    assert frame(b2, t("2026-11-03", "09:18"), chain(), vix=14.0) is None


def test_no_stop_outside_market_hours(tmp_path: Path) -> None:
    b = eve(tmp_path)
    frame(b, t(EVE, "09:17"), chain())
    ce = next(leg for leg in b.position.legs if leg.sign < 0 and leg.opt == "CE")
    rows = chain(bump={ce.symbol: ce.entry * 3})
    assert frame(b, t(EVE, "15:40"), rows) is None and ce.exit is None
    ev = frame(b, t("2026-11-03", "09:15"), rows)  # gap at the next open
    assert ev and ev["event"] == "leg_stop"


def test_close_reports_entry_and_exit(tmp_path: Path) -> None:
    b = day(tmp_path)
    frame(b, t("2026-11-03", "09:17"), chain())
    ev = frame(b, t("2026-11-03", "15:14"), chain(scale=0.2))
    assert ev["entry"] > 0 and ev["exit"] is not None and ev["exit"] < ev["entry"]


def test_sensex_books_use_their_own_chain_and_lot(tmp_path: Path) -> None:
    from atlas_lite.instruments import option_lot_size
    from atlas_lite.paper_expiry_sell import BOOKS

    assert {BOOKS[n]["index"] for n in BOOKS} == {"nifty", "sensex"}
    nd = BOOKS["expiry_day_straddle"]  # the tested version from 21 Nov: plain ATM straddle, +50% leg stop
    assert (nd["dist"], nd["wing_pct"], nd["stop"], nd["min_vix"]) == (0.0, None, 0.5, None)
    fo_csv = ("name,instrument_type,expiry,lot_size\nSENSEX,CE,2026-11-12,20\nNIFTY,CE,2026-11-09,65\n")
    assert option_lot_size(fo_csv, "SENSEX", expiry=date(2026, 11, 12), default=1) == 20
    assert option_lot_size(fo_csv, "SENSEX", expiry=date(2026, 11, 19), default=1) == 1

    sx_exp, sx_f = date(2026, 11, 12), 76000  # Thursday expiry, 100-pt strikes
    sx_strikes = list(range(70000, 82100, 100))

    def sx_sym(k: int, opt: str) -> str:
        return f"BFO:SENSEX26N12{k}{opt}"

    rows = {}
    for k in sx_strikes:
        for opt in ("CE", "PE"):
            px = max(0.05, round(max(0.0, (sx_f - k) if opt == "CE" else (k - sx_f)) + 300 * math.exp(-abs(k - sx_f) / 600), 2))
            rows[sx_sym(k, opt)] = {"last_price": px, "bid": max(0.05, px - 1), "ask": px + 1}
    b = PaperExpirySell(path=tmp_path / "sx.jsonl", strategy="sensex_expiry_day_straddle", sessions=0, dist=0.0,
                        wing_pct=0.05, stop=0.5, min_vix=13.0, lot_size=20)
    assert b.on_frame(now=t("2026-11-11", "09:17"), book=Book(rows), expiry=sx_exp, strikes=sx_strikes,
                      option_symbol=sx_sym, atm=sx_f, vix=15.0) is None  # Wednesday: not expiry day
    ev = b.on_frame(now=t("2026-11-12", "09:17"), book=Book(rows), expiry=sx_exp, strikes=sx_strikes,
                    option_symbol=sx_sym, atm=sx_f, vix=15.0)
    assert ev["event"] == "open" and ev["qty"] == 20
    assert [(x["strike"], x["opt"], x["sign"]) for x in ev["legs"]] == [
        (79800, "CE", 1), (72200, "PE", 1), (76000, "CE", -1), (76000, "PE", -1)]

    cfg = BOOKS["sensex_expiry_day_strangle"]  # replaced the SENSEX eve strangle on 14 Nov 2026
    assert "sensex_expiry_eve_strangle" not in BOOKS
    assert (cfg["index"], cfg["sessions"], cfg["dist"], cfg["wing_pct"], cfg["stop"], cfg["min_vix"]) == \
        ("sensex", 0, 0.005, None, 0.5, None)
    sg = PaperExpirySell(path=tmp_path / "sxg.jsonl", strategy="sensex_expiry_day_strangle", sessions=0,
                         dist=cfg["dist"], wing_pct=None, stop=cfg["stop"], min_vix=None, lot_size=20)
    ev = sg.on_frame(now=t("2026-11-12", "09:17"), book=Book(rows), expiry=sx_exp, strikes=sx_strikes,
                     option_symbol=sx_sym, atm=sx_f, vix=None)
    assert ev["event"] == "open" and [(x["strike"], x["opt"], x["sign"]) for x in ev["legs"]] == [
        (76400, "CE", -1), (75600, "PE", -1)]  # nearest F +- 0.5%, no wings, no VIX needed


def test_missing_chain_is_reported_then_cleared(tmp_path: Path) -> None:
    b = day(tmp_path)
    assert b.on_frame(now=t("2026-11-03", "09:17"), book=Book(chain()), expiry=None, strikes=[], option_symbol=None,
                      atm=None, vix=15.0) is None
    assert b.last_reject == "no_chain"
    assert frame(b, t("2026-11-03", "09:17"), chain())["event"] == "open" and b.last_reject is None


def test_dry_run_builds_same_day_orders_and_never_sends(tmp_path: Path) -> None:
    from atlas_lite.expiry_dry_run import ExpiryDryRun

    calls = []
    dry = ExpiryDryRun(tmp_path / "dry.jsonl", margin_fn=lambda orders: calls.append(orders) or
                       {"required": 90000.0, "available": 250000.0})
    b = day(tmp_path)
    b.on_event = lambda ev: (lambda orders: ev.get("event") == "open" and dry.check_margin(
        "expiry_day_straddle", ev, orders))(dry.on_event("expiry_day_straddle", ev))
    ev = frame(b, t("2026-11-03", "09:17"), chain())
    assert ev and ev["event"] == "open"
    rows = [json.loads(x) for x in (tmp_path / "dry.jsonl").read_text().splitlines()]
    entry = [r["order"] for r in rows if r["action"] == "place_entry"]
    stops = [r["order"] for r in rows if r["action"] == "place_stop"]
    assert [o["transaction_type"] for o in entry] == ["BUY", "BUY", "SELL", "SELL"]  # wings first
    assert all(o["product"] == "MIS" and o["order_type"] == "LIMIT" and o["exchange"] == "NFO" for o in entry)
    assert len(stops) == 2 and all(o["order_type"] == "SL" and o["transaction_type"] == "BUY"
                                   and o["price"] > o["trigger_price"] for o in stops)
    short_ce = next(x for x in ev["legs"] if x["opt"] == "CE" and x["sign"] < 0)
    assert any(o["tradingsymbol"] == short_ce["symbol"].split(":")[1]
               and abs(o["trigger_price"] - ev["stops"][short_ce["symbol"]]) < 0.06 for o in stops)
    m = next(r for r in rows if r["action"] == "margin_check")
    assert m["fits"] is True and len(calls[0]) == 4  # entry basket only, no stop orders
    # the short call stops, then the rest closes at 15:14
    frame(b, t("2026-11-03", "11:00"), chain(bump={short_ce["symbol"]: short_ce["entry"] * 1.6}))
    frame(b, t("2026-11-03", "15:14"), chain(scale=0.3))
    rows = [json.loads(x) for x in (tmp_path / "dry.jsonl").read_text().splitlines()]
    acts = [r["action"] for r in rows]
    assert "stop_filled" in acts and acts.count("cancel_stop") == 1  # only the put's stop is still open
    exits = [r["order"] for r in rows if r["action"] == "place_exit"]
    assert sorted(o["transaction_type"] for o in exits) == ["BUY", "SELL", "SELL"]  # short put bought, wings sold
    assert all(r["sent"] is False for r in rows)


def test_dry_run_ignores_other_books(tmp_path: Path) -> None:
    from atlas_lite.expiry_dry_run import ExpiryDryRun

    dry = ExpiryDryRun(tmp_path / "dry.jsonl")
    assert dry.on_event("expiry_eve_strangle", {"event": "open", "legs": []}) == []
    assert not (tmp_path / "dry.jsonl").exists()


def test_dry_run_after_a_restart_still_cancels_stops_and_skips_a_missed_close(tmp_path: Path) -> None:
    from atlas_lite.expiry_dry_run import ExpiryDryRun

    close = {"event": "close", "ts": "2026-11-03T15:14:00+05:30", "day": "2026-11-03", "qty": 65, "reason": "expiry",
             "symbol": "NFO:W1CE,NFO:W1PE,NFO:S1CE,NFO:S1PE",
             "legs": [{"strike": 24150, "opt": "CE", "exit": 0.05}, {"strike": 21850, "opt": "PE", "exit": 0.05},
                      {"strike": 23000, "opt": "CE", "exit": 150.0, "stopped": True},
                      {"strike": 23000, "opt": "PE", "exit": 12.3}]}
    dry = ExpiryDryRun(tmp_path / "dry.jsonl")  # fresh object: nothing remembered from the open
    orders = dry.on_event("expiry_day_straddle", close)
    rows = [json.loads(x) for x in (tmp_path / "dry.jsonl").read_text().splitlines()]
    assert [r["symbol"] for r in rows if r["action"] == "cancel_stop"] == ["NFO:S1PE"]
    assert sorted((o["tradingsymbol"], o["transaction_type"]) for o in orders) == [
        ("S1PE", "BUY"), ("W1CE", "SELL"), ("W1PE", "SELL")]
    missed = ExpiryDryRun(tmp_path / "dry2.jsonl")
    assert missed.on_event("expiry_day_straddle", {**close, "reason": "expiry_missed", "day": "2026-11-04"}) == []
    assert [json.loads(x)["action"] for x in (tmp_path / "dry2.jsonl").read_text().splitlines()] == ["missed_close"]


def test_dry_run_has_an_off_switch(monkeypatch) -> None:
    from atlas_lite.expiry_dry_run import expiry_dry_run_enabled

    assert expiry_dry_run_enabled()
    monkeypatch.setenv("ATLAS_LITE_EXPIRY_DRY_RUN", "0")
    assert not expiry_dry_run_enabled()


def test_retired_book_opens_nothing_but_finishes_its_open_position(tmp_path: Path) -> None:
    from atlas_lite.paper_expiry_sell import BOOKS

    assert BOOKS["expiry_eve_strangle"].get("retired") and BOOKS["sensex_expiry_day_straddle"].get("retired")
    assert not BOOKS["expiry_eve_strangle_1pct"].get("retired") and not BOOKS["expiry_day_straddle"].get("retired")
    b = eve(tmp_path, wing=None)
    frame(b, t(EVE, "09:17"), chain())  # opened while still running (as on 20 Nov)
    r = PaperExpirySell(path=tmp_path / "eve.jsonl", strategy="expiry_eve_strangle", sessions=1, dist=0.005,
                        wing_pct=None, stop=1.0, retired=True)  # restart after retiring
    assert r.position is not None and r.snapshot()["retired"] is True
    close = frame(r, t("2026-11-03", "15:14"), chain(scale=0.1))
    assert close and close["event"] == "close" and close["reason"] == "expiry"
    fresh = PaperExpirySell(path=tmp_path / "eve2.jsonl", strategy="expiry_eve_strangle", sessions=1, dist=0.005,
                            wing_pct=None, stop=1.0, retired=True)
    assert frame(fresh, t(EVE, "09:17"), chain()) is None and fresh.position is None and fresh.last_reject == "retired"



def daily(tmp_path: Path, name: str):
    from atlas_lite.paper_expiry_sell import BOOKS, PaperDailySell

    c = BOOKS[name]
    return PaperDailySell(path=tmp_path / f"{name}.jsonl", strategy=name, sessions=c["sessions"], dist=c["dist"],
                          wing_pct=c["wing_pct"], stop=c["stop"], min_vix=c["min_vix"],
                          target_premium=c.get("target_premium"), day_stop_rs=c.get("day_stop_rs"))


def test_daily_strangle_trades_non_expiry_days_once_and_closes_the_same_day(tmp_path: Path) -> None:
    b = daily(tmp_path, "daily_strangle_05")
    assert frame(b, t(str(EXPIRY), "09:17"), chain()) is None and b.last_reject == "expiry_day"  # never on expiry day
    ev = frame(b, t(EVE, "09:17"), chain())
    assert ev["event"] == "open" and [(x["strike"], x["opt"], x["sign"]) for x in ev["legs"]] == [
        (23100, "CE", -1), (22900, "PE", -1)]  # F +- 0.5%, no wings
    assert "non-expiry day" in ev["reason"]
    assert frame(b, t(EVE, "15:13"), chain()) is None and b.position is not None
    close = frame(b, t(EVE, "15:14"), chain())
    assert close["event"] == "close" and close["reason"] == "day_close" and close["pnl_known"]
    assert frame(b, t(EVE, "09:20"), chain()) is None and b.position is None  # one trade a day
    r = daily(tmp_path, "daily_strangle_05")  # restart the same day: still done for the day
    assert r.entered_day == EVE and frame(r, t(EVE, "09:21"), chain()) is None


def test_daily_strangle_left_open_overnight_is_closed_with_unknown_pnl(tmp_path: Path) -> None:
    b = daily(tmp_path, "daily_strangle_05")
    frame(b, t(EVE, "09:17"), chain())
    r = daily(tmp_path, "daily_strangle_05")  # engine was down through 15:14
    close = frame(r, t("2026-11-04", "09:16"), chain())
    assert close["reason"] == "day_missed" and close["pnl"] is None


def test_daily_premium50_picks_otm_legs_near_fifty_and_day_stop_closes_everything(tmp_path: Path) -> None:
    from atlas_lite.paper_expiry_sell import BOOKS

    c = BOOKS["daily_premium50"]
    assert (c["target_premium"], c["stop"], c["day_stop_rs"], c["kind"]) == (50.0, 0.3, 2000.0, "daily")
    b = daily(tmp_path, "daily_premium50")
    rows = chain()
    ev = frame(b, t(EVE, "09:17"), rows)
    assert ev["event"] == "open"
    legs = {x["opt"]: x for x in ev["legs"]}
    for opt in ("CE", "PE"):
        px = {k: rows[sym(k, opt)]["last_price"] for k in STRIKES
              if (k > ev["forward"] if opt == "CE" else k < ev["forward"]) and rows[sym(k, opt)]["last_price"] > 0}
        best = min(px, key=lambda k: (abs(px[k] - 50), k))
        assert legs[opt]["strike"] == best and abs(legs[opt]["entry"] - 50) <= 20
    assert "premium ≈ ₹50" in ev["reason"] and "day stop −₹2,000" in ev["reason"]
    ce, pe = legs["CE"], legs["PE"]
    stop = frame(b, t(EVE, "10:00"), chain(bump={ce["symbol"]: ce["entry"] * 1.35}))  # call through its +30% stop
    assert stop["event"] == "leg_stop" and b.position is not None
    assert frame(b, t(EVE, "10:30"), chain(bump={pe["symbol"]: pe["entry"] * 1.10})) is None  # still above -Rs 2,000
    out = frame(b, t(EVE, "11:00"), chain(bump={pe["symbol"]: pe["entry"] * 1.29}))  # put +29%: under its leg stop
    assert out["event"] == "close" and out["reason"] == "day_stop" and b.position is None
    assert out["pnl"] <= -2000 + 200  # closed at the first frame past -Rs 2,000 (fills at bid/ask)


def afternoon(tmp_path: Path) -> PaperExpirySell:
    from atlas_lite.paper_expiry_sell import BOOKS

    cfg = BOOKS["expiry_afternoon_straddle"]
    return PaperExpirySell(path=tmp_path / "aft.jsonl", strategy="expiry_afternoon_straddle", sessions=cfg["sessions"],
                           dist=cfg["dist"], wing_pct=cfg["wing_pct"], stop=cfg["stop"], min_vix=cfg["min_vix"],
                           entry_at=cfg["entry_at"], entry_closed=cfg["entry_closed"], exit_at=cfg["exit_at"])


def test_expiry_afternoon_straddle_sells_atm_at_1300_and_buys_back_at_1510(tmp_path: Path) -> None:
    from atlas_lite.paper_expiry_sell import BOOKS

    cfg = BOOKS["expiry_afternoon_straddle"]
    assert (cfg["sessions"], cfg["dist"], cfg["wing_pct"], cfg["stop"], cfg["min_vix"]) == (0, 0.0, None, 1.0, None)
    b = afternoon(tmp_path)
    assert frame(b, t(EVE, "13:05"), chain()) is None  # not expiry day
    assert frame(b, t("2026-11-03", "09:17"), chain()) is None  # morning: not this book
    assert frame(b, t("2026-11-03", "12:59"), chain()) is None
    ev = frame(b, t("2026-11-03", "13:00"), chain(), vix=None)  # no VIX gate
    assert ev and ev["event"] == "open" and ev["qty"] == 65 and "13:00 entry" in ev["reason"]
    assert [(x["strike"], x["opt"], x["sign"]) for x in ev["legs"]] == [(23000, "CE", -1), (23000, "PE", -1)]
    assert ev["legs"][0]["fill"] == ev["legs"][0]["entry"] - 0.5  # sold at the bid
    assert frame(b, t("2026-11-03", "15:09"), chain(scale=0.5)) is None  # still held at 15:09
    close = frame(b, t("2026-11-03", "15:10"), chain(scale=0.5))
    assert close and close["event"] == "close" and close["reason"] == "expiry" and close["pnl"] > 0
    assert frame(b, t("2026-11-03", "15:11"), chain()) is None  # one trade per expiry
    snap = b.snapshot()
    assert snap["entry_at"] == "13:00" and snap["exit_at"] == "15:10"


def test_expiry_afternoon_straddle_entry_window_and_leg_stop_at_double(tmp_path: Path) -> None:
    late = afternoon(tmp_path / "late")
    assert frame(late, t("2026-11-03", "13:15"), chain()) is None  # window 13:00-13:15 closed
    b = afternoon(tmp_path)
    frame(b, t("2026-11-03", "13:02"), chain())
    ce = b.position.legs[0]
    assert frame(b, t("2026-11-03", "13:30"), chain(bump={ce.symbol: ce.entry * 1.6})) is None  # +60%: no stop
    ev = frame(b, t("2026-11-03", "14:00"), chain(bump={ce.symbol: ce.entry * 2.0}))
    assert ev and ev["event"] == "leg_stop" and ev["leg"] == ce.symbol
    again = afternoon(tmp_path)  # restart keeps the stopped leg and the open put
    assert again.position is not None and again.position.legs[0].exit is not None


def test_morning_books_keep_their_0916_and_1514_times(tmp_path: Path) -> None:
    b = day(tmp_path)
    assert (b.entry_at, b.entry_closed, b.exit_at) == ((9, 16), (9, 30), (15, 14))
    frame(b, t("2026-11-03", "09:17"), chain())
    assert frame(b, t("2026-11-03", "15:10"), chain()) is None  # not closed at 15:10
    assert frame(b, t("2026-11-03", "15:14"), chain())["reason"] == "expiry"


def sensex_eve(tmp_path: Path, skip: tuple[str, ...] = ()) -> PaperExpirySell:
    from atlas_lite.paper_expiry_sell import BOOKS

    cfg = BOOKS["sensex_eve_close_strangle"]
    return PaperExpirySell(path=tmp_path / "sxe.jsonl", strategy="sensex_eve_close_strangle", sessions=cfg["sessions"],
                           dist=cfg["dist"], wing_pct=cfg["wing_pct"], stop=cfg["stop"], min_vix=cfg["min_vix"],
                           lot_size=20, entry_at=cfg["entry_at"], entry_closed=cfg["entry_closed"],
                           exit_at=cfg["exit_at"], skip_expiries=skip)


def test_sensex_eve_close_strangle_sells_at_1525_holds_overnight_and_closes_at_1514(tmp_path: Path) -> None:
    from atlas_lite.paper_expiry_sell import BOOKS

    cfg = BOOKS["sensex_eve_close_strangle"]
    assert (cfg["index"], cfg["sessions"], cfg["dist"], cfg["wing_pct"], cfg["stop"], cfg["min_vix"]) == \
        ("sensex", 1, 0.005, None, 0.5, None)
    b = sensex_eve(tmp_path)
    assert frame(b, t(EVE, "09:17"), chain()) is None  # not a morning book
    assert frame(b, t(EVE, "15:24"), chain()) is None
    assert frame(b, t("2026-11-03", "15:25"), chain()) is None  # expiry day itself: not this book
    ev = frame(b, t(EVE, "15:25"), chain(), vix=None)
    assert ev and ev["event"] == "open" and ev["qty"] == 20 and "15:25 entry" in ev["reason"]
    assert [(x["strike"], x["opt"], x["sign"]) for x in ev["legs"]] == [(23100, "CE", -1), (23000 - 100, "PE", -1)]
    assert all(x["fill"] == x["entry"] - 0.5 for x in ev["legs"])  # sold at the bids
    pe = b.position.legs[1]
    again = sensex_eve(tmp_path)  # restart over the night keeps the position
    assert again.position is not None and again.position.legs[1].symbol == pe.symbol
    stop = frame(again, t("2026-11-03", "09:15"), chain(bump={pe.symbol: pe.entry * 1.5}))  # gap at the open: +50%
    assert stop and stop["event"] == "leg_stop" and stop["leg"] == pe.symbol
    assert frame(again, t("2026-11-03", "15:13"), chain()) is None
    close = frame(again, t("2026-11-03", "15:14"), chain())
    assert close and close["event"] == "close" and close["reason"] == "expiry"


def test_sensex_eve_close_strangle_entry_window_and_event_night_skip(tmp_path: Path) -> None:
    late = sensex_eve(tmp_path / "late")
    assert frame(late, t(EVE, "15:29"), chain()) is None  # window 15:25-15:29 closed
    skip = sensex_eve(tmp_path / "skip", skip=(EXPIRY.isoformat(),))
    assert frame(skip, t(EVE, "15:26"), chain()) is None and skip.last_reject == "event_night"
    assert [e["reason"] for e in ledger(skip)] == ["event_night"]
    assert frame(skip, t(EVE, "15:27"), chain()) is None and len(ledger(skip)) == 1  # decided once
