"""Size + colour book: buy the ATM option in the direction option WRITERS lean (colour), only when a big next hour is
expected (size). Paper only, never live.

Operator's call, 4 Dec 2026 ("one book with leads on size and colour of candle"). From the buying deep-dive
(doc/research/buying-mindmap.md, studies 9-12):
- Colour = OI writing flow: within +-200 pts of NIFTY, (PE OI added since 09:20) - (CE OI added since 09:20), divided by
  the OI there at 09:20. >= the 70th percentile of the previous 20 trading days' readings -> UP (puts are being written =
  support), <= the 30th -> DOWN (was 80 / 20; widened the same night, operator: "make it some aggressive"). 2023-24: +4.6 NIFTY pts over the next 60 min (t 4.2, hit 56%). No out-of-sample test was
  possible (the history's OI is empty from 2025), so this book also LOGS every reading — the fresh data for that test.
- Size = a linear forecast of |NIFTY move over the next 60 min| (fitted 2019-22: recent 1-min ranges, the day's range,
  move from the open, gap, VIX level and changes, time, weekday); 'big' = >= 34.2 pts (top 30% of 2019-22).
- Every 15 min 10:00-14:30: colour UP/DOWN and size big -> buy 1 lot ATM CE / PE at the ask, sold at the bid 60 min
  later (or 15:10). One at a time, no daily cap. 2023-24 replay with one trade at a time: 80 / 20 bands 1.5 trades a day,
  -Rs 69 a trade; 70 / 30 bands ~2.0 a day, -Rs 44 a trade (loosening size or a 30-min hold was much worse, -Rs 230 to
  -Rs 570 a day). Expected to lose a little after costs; built to measure and to collect the OI readings.
- Warm-up: trades only after 5 trading days of logged readings (percentiles need them); until then it logs.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from atlas_lite.metrics import quote_oi
from atlas_lite.paper_g2t10 import PaperG2T10, QuoteSource

STRATEGY = "size_colour"
LEDGER_NAME = "paper_size_colour.jsonl"
NAME = "Size + colour · OI writing flow, big hours only"
SLOTS = tuple(f"{m // 60:02d}:{m % 60:02d}" for m in range(10 * 60, 14 * 60 + 31, 15))
BASE_AT, BASE_LATEST, EXIT_AT, HOLD_MIN = "09:20", "09:25", "15:10", 60
BASE_MIN_SHARE = 0.8  # the 09:20 base waits until 80% of the strikes in the band have OI (or 09:25)
NEAR_PTS, BASE_BAND_PTS = 200, 600
LOOKBACK_DAYS, MIN_DAYS = 20, 5
UP_PCT, DOWN_PCT = 0.7, 0.3  # operator 4 Dec "make it some aggressive": was 0.8 / 0.2
# OLS from scratchpad/size_colour.py (2019-05..2022-12): intercept, mean 1-min range over 5/15/30/60 min, day range,
# |move from open|, |gap|, VIX, VIX - VIX at 09:15, VIX - VIX 15 min ago, minute of day, weekday.
SIZE_COEF = (-26.3702, 0.7271, 1.5277, -1.6648, 1.8545, 0.0379, 0.0292, 0.024, 0.2527, -0.6011, -3.9032, 0.037, 0.5784)
BIG_CUT = 34.2


def paper_size_colour_enabled() -> bool:
    return os.environ.get("ATLAS_LITE_PAPER_SIZE_COLOUR", "1").strip().lower() in ("1", "true", "yes")


def _mins(hm: str) -> int:
    return int(hm[:2]) * 60 + int(hm[3:5])


def size_forecast(bars: list[dict[str, Any]], prev_close: float | None, vix_now: float | None, vix_open: float | None,
                  vix_15: float | None, hm: str, weekday: int) -> float | None:
    """Expected |NIFTY move| over the next 60 min, in points (closed 1-min candles of today)."""
    if len(bars) < 15 or None in (vix_now, vix_open, vix_15):
        return None
    rng = [float(b["h"]) - float(b["l"]) for b in bars]
    def m(k: int) -> float:
        xs = rng[-k:]
        return sum(xs) / len(xs)
    hi, lo = max(float(b["h"]) for b in bars), min(float(b["l"]) for b in bars)
    o, c = float(bars[0]["o"]), float(bars[-1]["c"])
    x = (1.0, m(5), m(15), m(30), m(60), hi - lo, abs(c - o), abs(o - prev_close) if prev_close else 0.0,
         float(vix_now), float(vix_now) - float(vix_open), float(vix_now) - float(vix_15), _mins(hm), weekday)
    return sum(a * b for a, b in zip(SIZE_COEF, x))


def chain_symbol(ce_symbol: str, atm: int, strike: int, side: str) -> str:
    """NFO:NIFTY26D0825650CE + 25700, PE -> NFO:NIFTY26D0825700PE (same expiry)."""
    root = ce_symbol[: -(len(str(atm)) + 2)]
    return f"{root}{int(strike)}{side}"


@dataclass
class PaperSizeColour(PaperG2T10):
    strategy: str = STRATEGY
    name: str = NAME
    wants_prev_day: bool = True
    base_oi: dict[str, float] = field(default_factory=dict)  # symbol -> OI at 09:20
    base_day: str = ""
    vix_by_min: dict[str, float] = field(default_factory=dict)
    last_slot: dict[str, Any] | None = None

    def decision_due(self, now: datetime) -> bool:
        hm = now.strftime("%H:%M")
        return hm != self.done_minute and now.second >= 3 and "09:16" <= hm <= EXIT_AT

    def _restore_base(self, today: str) -> dict[str, float]:
        """Today's 09:20 OI base from the ledger (after a restart), else empty."""
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines() if self.path.is_file() else []
        except OSError:
            return {}
        for line in reversed(lines):
            if '"event":"base"' in line and f'"day":"{today}"' in line:
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if ev.get("vix") is not None:
                    self.vix_by_min = {str(ev.get("hm") or BASE_AT): float(ev["vix"])}
                return {str(k): float(v) for k, v in (ev.get("oi") or {}).items()}
        return {}

    def _past_scores(self, today: str) -> list[list[float]]:
        """Readings logged on the previous LOOKBACK_DAYS trading days (one list per day)."""
        by_day: dict[str, list[float]] = {}
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines() if self.path.is_file() else []
        except OSError:
            return []
        for line in lines:
            if '"event":"slot"' not in line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            d, s = str(ev.get("day") or ""), ev.get("colour_score")
            if d < today and s is not None:
                by_day.setdefault(d, []).append(float(s))
        return [by_day[d] for d in sorted(by_day)[-LOOKBACK_DAYS:]]

    def on_frame(self, *, now: datetime, feed: dict[str, Any], book: QuoteSource) -> dict[str, Any] | None:
        today, hm = now.strftime("%Y-%m-%d"), now.strftime("%H:%M")
        self._new_day(today)
        if self.base_day != today:
            self.vix_by_min, self.last_slot = {}, None
            self.base_oi, self.base_day = self._restore_base(today), today
        pos = self.position
        if pos is not None and (hm >= EXIT_AT or _mins(hm) - _mins(str(pos.get("opened_at", ""))[11:16] or hm) >= HOLD_MIN):
            return self._close(now, book, "time_exit" if hm < EXIT_AT else "square_off")
        if not self.decision_due(now) or not feed or feed.get("error"):
            return None
        self.done_minute = hm
        if feed.get("vix") is not None:
            self.vix_by_min[hm] = float(feed["vix"])
        atm, ce_sym = int(feed.get("atm") or 0), str(feed.get("ce_symbol") or "")
        spot = feed.get("spot")
        if not atm or not ce_sym or spot is None:
            return None
        if not self.base_oi and hm >= BASE_AT:
            got: dict[str, float] = {}
            wanted = 0
            for k in range(atm - BASE_BAND_PTS, atm + BASE_BAND_PTS + 1, 50):
                for side in ("CE", "PE"):
                    wanted += 1
                    sym = chain_symbol(ce_sym, atm, k, side)
                    oi = quote_oi(book.get(sym))
                    if oi:
                        got[sym] = float(oi)
            if len(got) < BASE_MIN_SHARE * wanted and hm < BASE_LATEST:
                self.done_minute = ""  # too few strikes have ticked yet: try again next second (until 09:25)
                self.last_reject = f"09:20 OI base: {len(got)}/{wanted} strikes so far"
                return None
            self.base_oi = got
            if self.base_oi:  # kept in the ledger so a restart later in the day measures from the same 09:20 base
                self._append({"event": "base", "ts": now.isoformat(), "day": today, "hm": hm, "oi": self.base_oi,
                              "vix": feed.get("vix")})
            return None
        if hm not in SLOTS or not self.base_oi:
            return None
        spot = float(spot)
        d_pe = d_ce = base = 0.0
        k0 = int(round(spot / 50) * 50)
        for k in range(k0 - NEAR_PTS, k0 + NEAR_PTS + 1, 50):
            for side in ("CE", "PE"):
                sym = chain_symbol(ce_sym, atm, k, side)
                b0, now_oi = self.base_oi.get(sym), quote_oi(book.get(sym))
                if not b0 or now_oi is None:
                    continue
                base += b0
                if side == "PE":
                    d_pe += float(now_oi) - b0
                else:
                    d_ce += float(now_oi) - b0
        score = (d_pe - d_ce) / base if base > 0 else None
        bars = [b for b in (feed.get("bars_today") or []) if isinstance(b, dict) and str(b.get("t") or "").startswith(today)
                and str(b["t"])[11:16] < hm and b.get("c") is not None]
        m15 = f"{(_mins(hm) - 15) // 60:02d}:{(_mins(hm) - 15) % 60:02d}"
        vix_open = self.vix_by_min[min(self.vix_by_min)] if self.vix_by_min else None
        prev_close = (feed.get("prev_day") or {}).get("close")
        older = [k for k in self.vix_by_min if k <= m15]  # nearest reading at or before 15 min ago (gaps after a restart)
        vix_15 = self.vix_by_min[max(older)] if older else vix_open
        size = size_forecast(bars, float(prev_close) if prev_close else None, feed.get("vix"), vix_open,
                             vix_15, hm, now.weekday())
        past = self._past_scores(today)
        colour, up_cut, down_cut = 0, None, None
        if score is not None and len(past) >= MIN_DAYS:
            flat = sorted(x for day in past for x in day)
            up_cut, down_cut = flat[int(len(flat) * UP_PCT)], flat[int(len(flat) * DOWN_PCT)]
            colour = 1 if score >= up_cut else -1 if score <= down_cut else 0
        big = size is not None and size >= BIG_CUT
        action = "none"
        ev = None
        if len(past) < MIN_DAYS:
            action = f"warming up ({len(past)}/{MIN_DAYS} days of readings)"
        elif self.position is not None:
            action = "holding"
        elif colour and big and hm <= SLOTS[-1]:
            leg = "ce" if colour > 0 else "pe"
            symbol = feed.get(f"{leg}_symbol")
            px = self._buy_px(book, str(symbol)) if symbol else None
            if not symbol or not px:
                action = "no quote"
            else:
                qty = int(self.lot_size)
                ev = self._append({"event": "open", "ts": now.isoformat(), "day": self.day, "leg": leg, "symbol": symbol,
                                   "strike": atm, "qty": qty, "fill": round(px, 2), "entry": round(px, 2), "side": "long",
                                   "nifty": spot, "colour_score": score, "size_forecast": round(size, 1),
                                   "reason": f"writers lean {'UP' if colour > 0 else 'DOWN'} and a big hour expected "
                                             f"({size:.0f} pts)"})
                if ev is not None:
                    self.trades += 1
                    self.position = {"leg": leg, "symbol": symbol, "strike": atm, "qty": qty, "fill": round(px, 2),
                                     "opened_at": now.isoformat()}
                    action = f"buy {leg.upper()}"
        elif colour and not big:
            action = "colour, but a small hour expected"
        elif big and not colour:
            action = "big hour expected, no colour"
        self.last_slot = {"hm": hm, "colour_score": None if score is None else round(score, 5), "colour": colour,
                          "size_forecast": None if size is None else round(size, 1), "big": big, "action": action}
        self._append({"event": "slot", "ts": now.isoformat(), "day": today, "hm": hm, "nifty": spot,
                      "colour_score": score, "up_cut": up_cut, "down_cut": down_cut, "colour": colour,
                      "size_forecast": size, "big": big, "action": action, "strikes_used": base > 0})
        return ev

    def snapshot(self, book: QuoteSource | None = None) -> dict[str, Any]:
        snap = super().snapshot(book)
        snap.pop("entries_stopped", None)
        snap.pop("losses_today", None)
        snap["last_slot"] = self.last_slot
        snap["window"] = ("every 15 min 10:00-14:30 · option writers' lean (OI added within ±200 pts since 09:20, top / "
                          "bottom 30% of the last 20 days) + a big next hour expected (≥ 34 pts) → 1 lot ATM CE / PE, sold "
                          "60 min later · 2023-24 replay ≈ 2 trades a day, −₹44 a trade · logs every reading (fresh OI data)")
        return snap
