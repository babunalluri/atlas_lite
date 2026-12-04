"""Supertrend(7, 3) on 1-minute NIFTY candles, stop-and-reverse, all day: buys ATM options on paper. Never live.

Operator's call, 3 Dec 2026 ("build a book for this even if it is a loss"). Rule:
- Supertrend(7, 3) (Wilder ATR, hl2 bands, standard final-band rules) on today's closed 1-minute candles; first value
  after 7 candles (~09:22).
- On each flip: sell the option held (at the bid), then flip UP -> buy the ATM CE, flip DOWN -> buy the ATM PE (at the
  ask), 1 lot. No new entries after 15:00; anything held is sold at 15:10.
Backtest (NIFTY 2019-26, ATM option modelled, costs; scratchpad/st_grid_1m.py): about 10-12 trades a day, 36% won,
about -Rs 1,900 to -Rs 2,200 a DAY in every period. Built to watch real fills, expected to lose.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from atlas_lite.paper_darvas_st import supertrend_up
from atlas_lite.paper_g2t10 import PaperG2T10, QuoteSource

STRATEGY = "supertrend_1m"
LEDGER_NAME = "paper_supertrend_1m.jsonl"
NAME = "Supertrend(7, 3) · 1-min · stop-and-reverse"
ST_PERIOD, ST_MULT = 7, 3.0
LAST_ENTRY, EXIT_AT = "15:00", "15:10"


def paper_supertrend_1m_enabled() -> bool:
    return os.environ.get("ATLAS_LITE_PAPER_SUPERTREND_1M", "1").strip().lower() in ("1", "true", "yes")


@dataclass
class PaperSupertrend1m(PaperG2T10):
    strategy: str = STRATEGY
    name: str = NAME
    last_dir: bool | None = None
    last_candle: str = ""
    pending: tuple[str, str] | None = None  # (day, "ce" / "pe"): the last flip's side, until bought

    def decision_due(self, now: datetime) -> bool:
        hm = now.strftime("%H:%M")
        return hm != self.done_minute and now.second >= 3 and "09:16" <= hm <= EXIT_AT

    def on_frame(self, *, now: datetime, feed: dict[str, Any], book: QuoteSource) -> dict[str, Any] | None:
        today, hm = now.strftime("%Y-%m-%d"), now.strftime("%H:%M")
        self._new_day(today)
        if self.position is not None and hm >= EXIT_AT:
            return self._close(now, book, "time_exit")
        if not self.decision_due(now) or not feed or feed.get("error"):
            return None
        self.done_minute = hm
        bars = []
        for b in feed.get("bars_today") or []:
            t = str(b.get("t") or "") if isinstance(b, dict) else ""
            if t.startswith(today) and t[11:16] < hm and b.get("c") is not None:
                bars.append({"h": float(b["h"]), "l": float(b["l"]), "c": float(b["c"]), "t": t[11:16]})
        if len(bars) < ST_PERIOD + 1:
            return None
        up = supertrend_up(bars, ST_PERIOD, ST_MULT)
        d, prev = up[-1], up[-2]
        self.last_dir, self.last_candle = d, bars[-1]["t"]
        if d is None:
            return None
        want = "ce" if d else "pe"
        if prev is not None and d != prev:
            # A fresh flip: this side stays wanted until it is bought, so a missing quote at the flip minute (for
            # the sale or the buy) retries instead of leaving the book flat until the next flip (4 Dec, 13:31 flip).
            self.pending = (today, want)
        held = (self.position or {}).get("leg")
        wanted = self.pending == (today, want)
        if held == want or (held is None and not wanted):
            return None  # already on the trend's side, or flat with no flip to act on
        out = None
        if self.position is not None:
            out = self._close(now, book, "supertrend_flip")
            if out is None:
                self.done_minute = ""  # no quote to sell: retry next second
                return None
        if hm > LAST_ENTRY:
            self.last_reject = f"no new entries after {LAST_ENTRY}"
            return out
        if not wanted:
            return out  # held against the trend without a flip today (e.g. after a restart): sell only
        symbol, strike = feed.get(f"{want}_symbol"), int(feed.get("atm") or 0)
        px = self._buy_px(book, str(symbol)) if symbol else None
        if not symbol or not strike or not px:
            self.last_reject = "no_quote"
            self.done_minute = ""  # retry the buy next second
            return out
        qty = int(self.lot_size)
        ev = self._append({"event": "open", "ts": now.isoformat(), "day": self.day, "leg": want, "symbol": symbol,
                           "strike": strike, "qty": qty, "fill": round(px, 2), "entry": round(px, 2), "side": "long",
                           "nifty": bars[-1]["c"],
                           "reason": f"Supertrend({ST_PERIOD}, {ST_MULT:g}) flipped {'UP' if d else 'DOWN'} on the "
                                     f"{bars[-1]['t']} candle"})
        if ev is None:
            return out
        self.trades += 1
        self.position = {"leg": want, "symbol": symbol, "strike": strike, "qty": qty, "fill": round(px, 2),
                         "opened_at": now.isoformat()}
        self.pending = None
        self.last_reject = None
        return ev

    def snapshot(self, book: QuoteSource | None = None) -> dict[str, Any]:
        snap = super().snapshot(book)
        snap.pop("entries_stopped", None)
        snap.pop("losses_today", None)
        snap["last_dir"] = None if self.last_dir is None else ("UP" if self.last_dir else "DOWN")
        snap["last_candle"] = self.last_candle
        snap["window"] = (f"Supertrend({ST_PERIOD}, {ST_MULT:g}) on 1-min candles · each flip: sell the held option, buy "
                          f"1 lot ATM CE (up) / PE (down) · no entries after {LAST_ENTRY} · square-off {EXIT_AT} · "
                          f"backtest ≈ −₹2,000 a day")
        return snap
