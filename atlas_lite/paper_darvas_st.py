"""Darvas box + Supertrend, afternoon trend days only: buys a NIFTY ATM option on paper. Never live.

Operator's call, 3 Dec 2026 ("build an intelligent book" after a profitable manual PE on a box breakdown + Supertrend
'Sell'). Rule fixed before its backtest (scratchpad/darvas_st.py and the filtered run of 3 Dec), on 15-minute NIFTY
bars built from today's closed 1-minute candles (bars anchored at 09:15):

- Box (Darvas): a bar's high that the next 3 bars do not exceed = top; then the lowest low the next 3 bars do not
  undercut = bottom. A higher high before the bottom is set restarts the box; any close beyond a complete box resets it.
- Entry: a 15-minute bar ending 11:45-14:00 closes above the top while NIFTY is >= +0.3% from the day's open -> buy the
  ATM CE; closes below the bottom while NIFTY is <= -0.3% -> buy the ATM PE. At the ask, 1 lot, one trade at a time.
- Exit: the first 15-minute close on the wrong side of Supertrend(10, 3) (Wilder ATR on today's 15-minute bars, hl2
  bands), sold at the bid; or 15:10.
Backtest (NIFTY 2019-26, ATM option modelled, costs): about break-even, -Rs 70 / -Rs 248 / +Rs 2 a trade in 2019-22 /
2023-24 / 2025-26 (5-minute bars with a 0.6% filter looked better, but was picked after the fact). Built to measure
on real fills, not because it passed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from atlas_lite.paper_g2t10 import PaperG2T10, QuoteSource

STRATEGY = "darvas_st"
LEDGER_NAME = "paper_darvas_st.jsonl"
NAME = "Darvas box + Supertrend · afternoon trend days"
TF_MIN = 15
ENTRY_FROM, ENTRY_UNTIL = "11:45", "14:00"  # the 15-minute bar's END time
TREND_PCT = 0.003
ST_PERIOD, ST_MULT = 10, 3.0
EXIT_AT = "15:10"
BOX_CONFIRM = 3


def paper_darvas_st_enabled() -> bool:
    return os.environ.get("ATLAS_LITE_PAPER_DARVAS_ST", "1").strip().lower() in ("1", "true", "yes")


def _mins(hm: str) -> int:
    return int(hm[:2]) * 60 + int(hm[3:5])


def bars_15(one_min: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Closed 15-minute bars (09:15-09:29, 09:30-09:44, ...) from closed 1-minute candles; 'end' = the bar's end time."""
    out: dict[int, dict[str, Any]] = {}
    for b in one_min:
        hm = str(b.get("t") or "")[11:16]
        if not hm or b.get("c") is None:
            continue
        k = (_mins(hm) - (9 * 60 + 15)) // TF_MIN
        if k < 0:
            continue
        x = out.get(k)
        if x is None:
            out[k] = {"k": k, "o": float(b["o"]), "h": float(b["h"]), "l": float(b["l"]), "c": float(b["c"]), "n": 1}
        else:
            x["h"], x["l"], x["c"], x["n"] = max(x["h"], float(b["h"])), min(x["l"], float(b["l"])), float(b["c"]), x["n"] + 1
    res = []
    for k in sorted(out):
        end = 9 * 60 + 15 + (k + 1) * TF_MIN
        res.append({**out[k], "end": f"{end // 60:02d}:{end % 60:02d}"})
    return res


def supertrend_up(bars: list[dict[str, Any]], period: int = ST_PERIOD, mult: float = ST_MULT) -> list[bool | None]:
    """Supertrend direction per bar (True = up / buy, False = down / sell; None until ATR has `period` bars)."""
    n = len(bars)
    up: list[bool | None] = [None] * n
    if n < period:
        return up
    tr = [bars[0]["h"] - bars[0]["l"]] + [max(bars[i]["h"], bars[i - 1]["c"]) - min(bars[i]["l"], bars[i - 1]["c"])
                                         for i in range(1, n)]
    atr = sum(tr[:period]) / period
    fu = fl = 0.0
    d = True
    for i in range(period - 1, n):
        if i >= period:
            atr = (atr * (period - 1) + tr[i]) / period
        hl2 = (bars[i]["h"] + bars[i]["l"]) / 2
        bu, bl = hl2 + mult * atr, hl2 - mult * atr
        if i == period - 1:
            fu, fl, d = bu, bl, True
        else:
            pc = bars[i - 1]["c"]
            fu = bu if (bu < fu or pc > fu) else fu
            fl = bl if (bl > fl or pc < fl) else fl
            d = not (bars[i]["c"] < fl) if d else bars[i]["c"] > fu
        up[i] = d
    return up


def box_break(bars: list[dict[str, Any]]) -> tuple[int, dict[str, Any] | None]:
    """Replay today's boxes; return the side of a break on the LAST bar (+1 above, -1 below, 0 none) and the box."""
    top = bot = None
    i, n, side_last, box_last = 0, len(bars), 0, None
    while i < n:
        b = bars[i]
        if top is None:
            if i + BOX_CONFIRM < n and all(bars[j]["h"] <= b["h"] for j in range(i + 1, i + BOX_CONFIRM + 1)):
                top = b["h"]
            i += 1
            continue
        if bot is None:
            if b["h"] > top:
                top = None
                continue
            if i + BOX_CONFIRM < n and all(bars[j]["l"] >= b["l"] for j in range(i + 1, i + BOX_CONFIRM + 1)):
                bot = b["l"]
            i += 1
            continue
        side = 1 if b["c"] > top else (-1 if b["c"] < bot else 0)
        if side:
            if i == n - 1:
                side_last, box_last = side, {"top": top, "bottom": bot}
            top = bot = None
        i += 1
    return side_last, box_last


@dataclass
class PaperDarvasST(PaperG2T10):
    strategy: str = STRATEGY
    name: str = NAME
    last_bar: str = ""
    last_signal: dict[str, Any] | None = None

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
        one = [b for b in (feed.get("bars_today") or []) if isinstance(b, dict) and str(b.get("t") or "").startswith(today)
               and str(b.get("t"))[11:16] < hm]
        bars = [b for b in bars_15(one) if b["end"] <= hm and b["n"] >= 10]  # closed bars only
        if not bars or bars[-1]["end"] == self.last_bar:
            return None  # act once per new 15-minute bar
        self.last_bar = bars[-1]["end"]
        up = supertrend_up(bars)
        if self.position is not None:
            d = up[-1]
            leg = self.position.get("leg")
            if d is not None and ((leg == "ce" and d is False) or (leg == "pe" and d is True)):
                return self._close(now, book, "supertrend_flip")
            return None
        side, box = box_break(bars)
        day_open = bars[0]["o"]
        move = (bars[-1]["c"] - day_open) / day_open
        self.last_signal = {"bar": bars[-1]["end"], "side": side, "box": box, "move_pct": round(move * 100, 2)}
        if not side:
            return None
        if not (ENTRY_FROM <= bars[-1]["end"] <= ENTRY_UNTIL):
            self.last_reject = f"break at {bars[-1]['end']}: outside {ENTRY_FROM}-{ENTRY_UNTIL}"
            return None
        if (side > 0 and move < TREND_PCT) or (side < 0 and move > -TREND_PCT):
            self.last_reject = f"break against / without the day's trend ({move * 100:+.2f}% from the open)"
            return None
        leg = "ce" if side > 0 else "pe"
        symbol, strike = feed.get(f"{leg}_symbol"), int(feed.get("atm") or 0)
        px = self._buy_px(book, str(symbol)) if symbol else None
        if not symbol or not strike or not px:
            self.last_reject = "no_quote"
            return None
        qty = int(self.lot_size)
        ev = self._append({"event": "open", "ts": now.isoformat(), "day": self.day, "leg": leg, "symbol": symbol,
                           "strike": strike, "qty": qty, "fill": round(px, 2), "entry": round(px, 2), "side": "long",
                           "box": box, "nifty": round(bars[-1]["c"], 2), "move_pct": round(move * 100, 2),
                           "reason": f"15-min close {'above' if side > 0 else 'below'} the Darvas box at {bars[-1]['end']}, "
                                     f"NIFTY {move * 100:+.2f}% from the open"})
        if ev is None:
            return None
        self.trades += 1
        self.position = {"leg": leg, "symbol": symbol, "strike": strike, "qty": qty, "fill": round(px, 2),
                         "opened_at": now.isoformat()}
        self.last_reject = None
        return ev

    def snapshot(self, book: QuoteSource | None = None) -> dict[str, Any]:
        snap = super().snapshot(book)
        snap.pop("entries_stopped", None)
        snap.pop("losses_today", None)
        snap["last_signal"] = self.last_signal
        snap["window"] = (f"15-min Darvas box break, bars ending {ENTRY_FROM}-{ENTRY_UNTIL}, only with the day's trend "
                          f"(±{TREND_PCT:.1%} from the open) · buy 1 lot ATM CE / PE · out on a Supertrend({ST_PERIOD}, "
                          f"{ST_MULT:g}) flip or {EXIT_AT}")
        return snap
