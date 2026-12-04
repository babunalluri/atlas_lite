"""LLM Buy V3: Gemini 3.1 Pro reads NIFTY all session and buys ATM options on paper. Never live.

Operator's call, 3 Dec 2026 night: V2 (Claude Sonnet 5.5, a few asks a day, a prompt that leans hard on WAIT) was
retired as too passive; V3 trades the whole session. Built from V2's code (V2's file is untouched; the history card,
hurdle block, implied vs realised, journal and would-have log are the same). Model: Gemini 3.1 Pro (preview) via
OpenRouter: best of four models on Sonnet's 10 hand-picked trades of 12-20 Nov (+Rs 7,070 vs Sonnet +Rs 6,480, Haiku
5.5 -Rs 590, Gemini 3.1 Flash-Lite -Rs 1,810; entries only, 10 trades: no evidence of an edge). Changes from V2:

- Window: asks 09:16-14:45 (CHECK_TIMES every 5 minutes from 09:20, plus the setup triggers: opening-range break,
  new day high / low, a close crossing the day's average price (stand-in for VWAP; from 09:45, each way at most every
  30 min), a 0.6% stretch from the open, a gap filling, a VIX jump); square-off 15:10.
- No daily trade cap (operator: paper); one position at a time; 5 minutes' pause after a losing trade only.
- A balanced prompt: take clear trend continuations and holding pullbacks, skip 1-5 candle bursts and range days; no
  "most days are WAIT" steer. The answer adds target_nifty (optional): a closed 1-min candle at or beyond it sells.
- Exits stay code-owned: invalidation (at least one 15-min ATR, 20-80 NIFTY pts; operator 4 Dec), target, horizon (15-90 min) passed while not in profit,
  trailing stop (armed at +20%, half the best gain kept), hard stop -30%, 15:10.
- Off switch: env ATLAS_LITE_PAPER_LLM_BUY_V3=0 (and the card's paper flag file llm_buy_v3_paper.json).
Cost: about 70-80 asks a day, ~$0.50-0.60 a day on OpenRouter.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from atlas_lite.metrics import quote_bid
from atlas_lite.kite_charges import kite_nfo_charges
from atlas_lite.paper_darvas_st import bars_15
from atlas_lite.paper_g2t10 import PaperG2T10, QuoteSource

STRATEGY = "llm_buy_v3"
# Prompt version, logged with every ask. v1 28 Nov; v2 30 Nov evening (operator's call): no burst chasing, but follow a
# day trend held for hours in the afternoon instead of waiting for a pullback (same change as the first buyer's v10).
PROMPT_VERSION = "v3.2"
LEDGER_NAME = "paper_llm_buy_v3.jsonl"
PAPER_FLAG_NAME = "llm_buy_v3_paper.json"  # the card's on/off switch: off = no LLM calls, no trades (ON if missing)
NAME = "LLM Buy V3 · Gemini 3.1 Pro · all day"
MODEL = "google/gemini-3.1-pro-preview"
HISTORY_FILE = Path(__file__).with_name("llm_buy_v2_history.json")

ENTRY_FROM, LAST_ENTRY, EXIT_AT = "09:16", "14:45", "15:10"
CHECK_TIMES = tuple(f"{m // 60:02d}:{m % 60:02d}" for m in range(9 * 60 + 20, 14 * 60 + 46, 5))  # every 5 min
MAX_CALLS_DAY = 100
ASK_COOLDOWN_MIN = 3
MAX_TRADES = 10_000  # no daily cap (operator, 3 Dec 2026: paper)
LOSS_PAUSE_MIN = 5
MAX_ERRORS_DAY = 3  # LLM errors in a row -> no more asks today (credits out, provider down)
ANSWER_MAX_AGE_S = 120.0  # an answer that comes later than this is not traded
STRETCH_PCT = 0.6  # V2 used 0.75 (operator, 3 Dec 2026: match the afternoon-stretch research)
AVG_CROSS_FROM, AVG_CROSS_GAP_MIN = "09:45", 30  # average-price cross trigger: from 09:45, each way at most every 30 min
GAP_PCT = 0.3
VIX_JUMP_PTS = 1.0
NEW_EXTREME_GAP_MIN = 45  # a new day high / low asks again only after this long
# Invalidation distance: at least one 15-minute ATR (today's closed 15-min bars, last ATR_15M_BARS), kept within 20-80
# NIFTY pts (operator, 4 Dec: a fixed 15-50 was stopped by normal noise on a 345-pt day, then the call went right).
INVALIDATION_MIN_PTS, INVALIDATION_MAX_PTS = 20.0, 80.0
INVALIDATION_NO_ATR_PTS = 30.0  # before the first 15-min bar closes
ATR_15M_BARS = 8
HORIZON_MIN, HORIZON_MAX, HORIZON_DEFAULT = 15, 90, 45
TRAIL_ARM_PCT, TRAIL_KEEP = 0.20, 0.5
HARD_STOP_PCT = 0.30
LLM_TIMEOUT_S = 60.0
MACRO_WAIT_S = 8.0  # the macro snapshot is skipped if Yahoo is slower than this (the ask goes on without it)
LLM_MAX_TOKENS = 4000  # Gemini 3.1 Pro thinks before answering
CHARGES_PTS = 66 / 65  # Kite charges for one lot round trip, per unit
ATM_DELTA = 0.5
HURDLE_HORIZONS = (15, 30, 60)
# "Would-have" shadow (operator's call, 2 Dec 2026): every answer that leaves the book flat (WAIT, low confidence,
# too late, DONE_FOR_DAY) records the ATM CE and PE asks it saw; the bids SHADOW_MARKS minutes later and at EXIT_AT
# give what buying either side would have made after Kite charges. Ledger lines only: no effect on any decision.
SHADOW_MARKS = (30, 60)
DAY_TYPES = ("trend_up", "trend_down", "range", "gap_and_go", "gap_fill", "expiry_day", "event_or_vix_spike",
             "late_stretch", "reversal", "unclear")

SYSTEM_PROMPT = """You are an experienced NIFTY intraday trader who only BUYS options: one lot (65) of the at-the-money CALL when
you expect NIFTY to rise, or the at-the-money PUT when you expect it to fall. You are asked every 5 minutes from 09:20
to 14:45 and also when a setup has just happened (the "trigger" field says which). You hold at most one trade; code
closes it by 15:10. Your job at each ask: read the day like a professional and decide whether there is a trade worth
taking NOW.

What matters (from years of NIFTY data and this desk's own records):
- A buy needs NIFTY to move about 10-15 points your way just to pay the spread, charges and time decay; the "hurdle"
  block gives the exact figure for 15 / 30 / 60 minutes and how often NIFTY moved that far (2024-26).
- Moves of the last 1-5 candles are usually already in the price: do not chase a burst. Buying a fresh breakout that
  immediately reverses is the most common loss.
- What pays: a trend that is holding (higher lows above the day's average price for calls, lower highs below it for
  puts) entered on a pullback that holds, or a clean break of the opening range / day high / day low that holds for a
  few candles; and, from about 13:30, following a day already 0.6%+ from the open (history_card.afternoon_stretch).
- What loses: range days (price crossing back and forth around the average price, small candles) - time decay wins;
  expiry-day buys that need hours to work; buying when implied volatility is far above realised (options_vs_realised)
  unless the move is strong.
- recent_trades is your own journal: learn from what lost before.

Read the day first and name its type (day_type): trend_up, trend_down, range, gap_and_go, gap_fill, expiry_day,
event_or_vix_spike, late_stretch, reversal, unclear.

How to decide:
- BUY only if you can say in one sentence why NIFTY should move your way enough, soon (within horizon_min), and name
  the NIFTY level that proves you wrong (invalidation_nifty: below the price for a CALL, above it for a PUT; code keeps
  it at least one 15-minute ATR away (nifty.atr_15m_pts) and at most 80 points away). Optionally give target_nifty where you would take the profit.
- Code sells when a 1-minute candle closes beyond invalidation_nifty, at or beyond target_nifty, when the trade is not
  in profit after horizon_min, at a trailing stop once the option is up 20% (half the best gain kept), at -30%, and at
  15:10. You are not asked while holding.
- WAIT when nothing is clean; there is no limit on trades a day, so do not force one and do not avoid a good one.
- confidence: "high" for a clean setup with the odds on your side, "medium" for a reasonable one, "low" = you would
  not risk money (code treats low as WAIT).

Reply with JSON only, no other text:
{"day_type": "<one of: trend_up, trend_down, range, gap_and_go, gap_fill, expiry_day, event_or_vix_spike, late_stretch, reversal, unclear>",
 "action": "<BUY_CE | BUY_PE | WAIT>",
 "confidence": "<low | medium | high>",
 "thesis": "<one short sentence>",
 "invalidation_nifty": <number or null>,
 "target_nifty": <number or null>,
 "horizon_min": <minutes, 15-90, or null>}"""


def paper_llm_buy_v3_enabled() -> bool:
    return os.environ.get("ATLAS_LITE_PAPER_LLM_BUY_V3", "1").strip().lower() in ("1", "true", "yes")


def _f(x: Any) -> float | None:
    try:
        return float(x) if x is not None else None
    except (TypeError, ValueError):
        return None


def _mins(hm: str) -> int:
    return int(hm[:2]) * 60 + int(hm[3:5])


def load_history(path: Path = HISTORY_FILE) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def history_card(hist: dict[str, Any], hm: str, move_pct: float, gap_pct: float | None, gap_open: bool,
                 nifty: float) -> dict[str, Any]:
    """The base rates for this half hour and this move from the open (plus gap-fill odds while a gap is open)."""
    if not hist or hm < "09:30":
        return {}
    slot = f"{hm[:2]}:{'30' if int(hm[3:5]) >= 30 else '00'}"
    trend = hist.get("trend", {})
    if slot not in trend:
        slot = max((s for s in trend if s <= slot), default="")
    buckets = [(-99, -1.0, "<= -1%"), (-1.0, -0.5, "-1% to -0.5%"), (-0.5, -0.25, "-0.5% to -0.25%"),
               (-0.25, 0.25, "flat (+-0.25%)"), (0.25, 0.5, "+0.25% to +0.5%"), (0.5, 1.0, "+0.5% to +1%"),
               (1.0, 99, ">= +1%")]
    name = next((n for lo, hi, n in buckets if lo <= move_pct < hi), None)
    row = trend.get(slot, {}).get(name or "")
    th = float(hist.get("move_threshold_pct") or 0.06)
    card: dict[str, Any] = {"source": hist.get("source"), "slot": slot, "move_from_open_bucket": name,
                            "move_threshold_pct": th, "move_threshold_pts_now": round(nifty * th / 100),
                            "typical_full_day_range_pct": hist.get("median_day_range_pct_2024_26")}
    if row:
        card["days"] = row.get("n")
        for k in ("next_30m", "next_60m", "to_1510"):
            v = row.get(k)
            if v:
                card[k] = {**v, "mean_pts_now": round(nifty * float(v["mean_pct"]) / 100, 1)}
    if hm >= "13:30" and abs(move_pct) >= 0.5 and hist.get("afternoon_stretch"):
        card["afternoon_stretch"] = hist["afternoon_stretch"]
    if gap_pct is not None and gap_open and abs(gap_pct) >= GAP_PCT:
        g = ("gap down >= 0.75%" if gap_pct <= -0.75 else "gap down 0.3-0.75%" if gap_pct < 0
             else "gap up 0.3-0.75%" if gap_pct < 0.75 else "gap up >= 0.75%")
        gf = hist.get("gap_fill", {})
        gs = max((s for s in gf if s <= slot), default="")
        if gs and g in gf[gs]:
            card["gap_not_filled_yet"] = {"bucket": g, "days": gf[gs][g]["n"],
                                          "share_filled_by_1510": gf[gs][g]["filled_by_1510"]}
    return card


def _odds(hist: dict[str, Any], hm: str, horizon: int, pct: float) -> float | None:
    """Share of 2024-26 checks where NIFTY ended `horizon` min later at least `pct`% away in one chosen direction.

    Linear between the table's steps (0.02% apart), so a 0.073% move reads between the 0.06 and 0.08 rows instead of
    being rounded up to 0.08; outside the table the nearest end row is used."""
    table = hist.get("move_odds") or {}
    part = "morning" if hm < "11:30" else "midday" if hm < "13:30" else "afternoon"
    row = (table.get(part) or {}).get(str(horizon)) or {}
    pts = sorted((float(k), float(v)) for k, v in row.items() if k != "n_checks")
    if not pts:
        return None
    if pct <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if pct <= x1:
            return round(y0 + (y1 - y0) * (pct - x0) / (x1 - x0), 3)
    return pts[-1][1]


def hurdle_block(hist: dict[str, Any], hm: str, nifty: float, call: tuple[float | None, float | None],
                 put: tuple[float | None, float | None], minutes_to_expiry: float | None,
                 minutes_left: int) -> dict[str, Any]:
    """What a buy must overcome: spread + charges + decay, in option and NIFTY points, for 15 / 30 / 60 min."""
    asks = [a for a, _ in (call, put) if a]
    if not asks or not minutes_to_expiry or minutes_to_expiry <= 0 or nifty <= 0:
        return {}
    price = sum(asks) / len(asks)
    spreads = [a - b for a, b in (call, put) if a and b and a > b]
    spread = sum(spreads) / len(spreads) if spreads else 0.5
    out: dict[str, Any] = {"atm_option_price": round(price, 1), "spread_pts": round(spread, 2),
                           "charges_pts": round(CHARGES_PTS, 2),
                           "decay_per_hour_rs_per_lot": round(price / (2 * minutes_to_expiry / 60) * 65)}
    rows = []
    for h in HURDLE_HORIZONS:
        if h > minutes_left:
            continue
        left = max(minutes_to_expiry - h, 0.0)
        decay = price * (1 - math.sqrt(left / minutes_to_expiry))  # ATM value ~ sqrt(time left)
        opt_pts = spread + CHARGES_PTS + decay
        need = opt_pts / ATM_DELTA
        share = _odds(hist, hm, h, need / nifty * 100)
        rows.append({"horizon_min": h, "option_pts_to_break_even": round(opt_pts, 1), "of_which_decay": round(decay, 1),
                     "nifty_pts_needed_your_way": round(need), "share_moved_that_far_your_way": share})
    out["by_horizon"] = rows
    return out


def options_vs_realised(bars: list[dict[str, Any]], prev: dict[str, Any] | None, straddle: float | None,
                        nifty: float, minutes_to_expiry: float | None) -> dict[str, Any]:
    """Implied vol from the ATM straddle vs NIFTY's realised vol today (1-min) and yesterday (high-low), annualised %."""
    out: dict[str, Any] = {}
    if straddle and minutes_to_expiry and minutes_to_expiry > 0 and nifty > 0:
        t_years = minutes_to_expiry / (365 * 24 * 60)
        out["implied_pct"] = round(straddle / (0.8 * nifty * math.sqrt(t_years)) * 100, 1)
    closes = [float(b["c"]) for b in bars if str(b.get("t") or "")[11:16] >= "09:20"]
    if len(closes) >= 30:
        r = [math.log(b / a) for a, b in zip(closes, closes[1:]) if a > 0 and b > 0]
        out["realised_today_pct"] = round(math.sqrt(sum(x * x for x in r) / len(r) * 375 * 252) * 100, 1)
    if prev and _f(prev.get("high")) and _f(prev.get("low")) and float(prev["low"]) > 0:
        hl = math.log(float(prev["high"]) / float(prev["low"]))
        out["realised_yesterday_pct"] = round(math.sqrt(hl * hl / (4 * math.log(2)) * 252) * 100, 1)
    ref = [out[k] for k in ("realised_today_pct", "realised_yesterday_pct") if out.get(k)]
    if out.get("implied_pct") and ref:
        ratio = out["implied_pct"] / (sum(ref) / len(ref))
        out["implied_over_realised"] = round(ratio, 2)
        out["reading"] = "options expensive" if ratio > 1.25 else "options cheap" if ratio < 0.85 else "fairly priced"
    return out


def _safe(fn: Callable[..., dict[str, Any]], *args: Any) -> dict[str, Any]:
    """A decision aid that fails is left out; it never stops an ask."""
    try:
        return fn(*args)
    except Exception:  # noqa: BLE001
        return {}


def calendar_flags(now: datetime, prev: dict[str, Any] | None) -> dict[str, Any]:
    flags: dict[str, Any] = {"sensex_expiry_day": now.weekday() == 3,
                             "closing_auction_from_1515": "index stops updating after 15:15; trades close by 15:10"}
    try:
        pd_ = date.fromisoformat(str((prev or {}).get("date") or "")[:10])
        gap = [pd_ + timedelta(days=k) for k in range(1, (now.date() - pd_).days)]
        flags["first_session_after_holiday"] = any(d.weekday() < 5 for d in gap)
    except ValueError:
        pass
    return flags


def candles_5m(bars: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    grp: list[dict[str, Any]] = []
    key = ""
    for b in bars:
        hm = str(b["t"])[11:16]
        k = f"{hm[:3]}{int(hm[3:5]) // 5 * 5:02d}"
        if k != key and grp:
            out.append(_fmt(key, grp))
            grp = []
        key = k
        grp.append(b)
    if grp:
        out.append(_fmt(key, grp))
    return out


def _fmt(key: str, grp: list[dict[str, Any]]) -> str:
    o, c = float(grp[0]["o"]), float(grp[-1]["c"])
    h, lo = max(float(b["h"]) for b in grp), min(float(b["l"]) for b in grp)
    return f"{key} {o:.0f}/{h:.0f}/{lo:.0f}/{c:.0f}"


def atr_15m(bars: list[dict[str, Any]], hm: str) -> float | None:
    """Mean true range of today's last ATR_15M_BARS closed 15-minute bars (from 1-min candles before `hm`)."""
    one = [b for b in bars if isinstance(b, dict) and b.get("c") is not None and str(b.get("t") or "")[11:16] < hm]
    closed = [b for b in bars_15(one) if b["end"] <= hm and b["n"] >= 10]
    if not closed:
        return None
    trs, prev = [], None
    for b in closed:
        trs.append(max(b["h"] - b["l"], abs(b["h"] - prev), abs(b["l"] - prev)) if prev is not None else b["h"] - b["l"])
        prev = b["c"]
    trs = trs[-ATR_15M_BARS:]
    return sum(trs) / len(trs)


def invalidation_floor(atr: float | None) -> float:
    """The closest the invalidation level may sit: one 15-min ATR, within 20-80 pts (30 before the first bar)."""
    return min(max(atr if atr is not None else INVALIDATION_NO_ATR_PTS, INVALIDATION_MIN_PTS), INVALIDATION_MAX_PTS)


def _target(leg: str, ref: float, tgt: Any) -> float | None:
    """The model's NIFTY target, kept only when it is on the right side of the price at the ask."""
    t = _f(tgt)
    if t is None:
        return None
    return round(t, 1) if (t > ref if leg == "ce" else t < ref) else None


def parse_answer(txt: str) -> dict[str, Any]:
    out = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
    act = str(out.get("action") or "").upper().strip()
    dt = str(out.get("day_type") or "").strip().lower()
    conf = str(out.get("confidence") or "").strip().lower()
    return {"action": act, "day_type": dt if dt in DAY_TYPES else "unclear",
            "confidence": conf if conf in ("low", "medium", "high") else "low",
            "thesis": str(out.get("thesis") or "")[:300], "invalidation_nifty": _f(out.get("invalidation_nifty")),
            "target_nifty": _f(out.get("target_nifty")),
            "horizon_min": _f(out.get("horizon_min"))}


class V3Decider:
    """One OpenRouter chat call with the V3 prompt. Never raises: an error comes back as {"error": ...}."""

    def __init__(self, credentials: Any, *, post: Callable[..., Any] | None = None, model: str = MODEL) -> None:
        self.credentials = credentials
        self.model = model
        if post is None:
            from atlas_lite.llm_buyer import post_with_deadline
            post = post_with_deadline
        self._post = post

    def decide(self, state: dict[str, Any]) -> dict[str, Any]:
        c = self.credentials
        key, base = getattr(c, "api_key", ""), str(getattr(c, "base_url", "") or "")
        if not key or "openrouter" not in base:
            return {"error": "no_openrouter_credentials"}
        body = {"model": self.model, "temperature": 0.2, "max_tokens": LLM_MAX_TOKENS, "reasoning": {"effort": "low"},
                "provider": {"sort": "latency"},
                "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": json.dumps(state, separators=(",", ":"))}]}
        try:
            r = self._post(f"{base.rstrip('/')}/chat/completions", json=body, timeout=LLM_TIMEOUT_S,
                           headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                    "HTTP-Referer": "https://atlas-lite.local", "X-Title": "Atlas Lite LLM Buy V3"})
            r.raise_for_status()
            j = r.json()
            out = parse_answer(str(j["choices"][0]["message"]["content"] or ""))
            out["model"] = self.model
            out["usage"] = j.get("usage")
            return out
        except Exception as exc:  # noqa: BLE001 - an error is a WAIT
            code = getattr(getattr(exc, "response", None), "status_code", "")
            return {"error": f"{type(exc).__name__}:{code}"}


def macro_context() -> dict[str, Any]:
    """US futures, crude and USD/INR % moves (and headlines when the host's news feed is on). Never raises."""
    try:
        from atlas_lite.macro_sentiment import fetch_macro_snapshot

        snap = fetch_macro_snapshot()
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, Any] = {}
    for k in ("es_futures", "nq_futures", "crude_brent", "usdinr", "gold"):
        v = snap.get(k) or {}
        if isinstance(v, dict) and v.get("day_pct") is not None and not v.get("error"):
            out[f"{k}_pct"] = round(float(v["day_pct"]), 2)
    heads = [str(h.get("title") or "")[:140] for h in (snap.get("headlines") or []) if isinstance(h, dict)]
    if heads:
        out["headlines"] = heads[:6]
    return out


@dataclass
class PaperLlmBuyV3(PaperG2T10):
    """G2T10's ledger, fills and charges; an LLM decides entries at a few asks a day; code exits. Paper only."""

    strategy: str = STRATEGY
    name: str = NAME
    decider: Any = None
    paper_flag: Any = None  # OnOffFlag; None = always on
    macro: Callable[[], dict[str, Any]] = field(default=macro_context, repr=False)
    history: dict[str, Any] = field(default_factory=load_history, repr=False)
    wants_prev_day: bool = True  # the engine adds yesterday's OHLC to the feed
    calls: int = 0
    errors_in_row: int = 0
    done_for_day: bool = False
    fired: set[str] = field(default_factory=set)
    last_ask_min: int = -999
    last_extreme: dict[str, int] = field(default_factory=dict)
    last_loss_min: int = -999
    asking: dict[str, Any] | None = None  # {"id", "hm", "trigger", "at", "feed", "nifty"} while a call runs
    _answer: tuple[int, dict[str, Any]] | None = field(default=None, repr=False)  # (ask id, answer)
    _ask_id: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    last_decision: dict[str, Any] | None = None
    peak_bid: float = 0.0
    pending_entry: tuple[dict[str, Any], dict[str, Any]] | None = None  # a BUY that met no quote: retried each second
    _flag_cache: tuple[float, bool] = (0.0, True)
    shadows: list[dict[str, Any]] = field(default_factory=list)  # open would-have records (see SHADOW_MARKS)

    def paper_enabled(self) -> bool:
        """The card's switch (re-read at most every 2 s: on_frame runs every second)."""
        if self.paper_flag is None:
            return True
        at, on = self._flag_cache
        if time.monotonic() - at >= 2.0:
            try:
                on = bool(self.paper_flag.is_enabled())
            except Exception:  # noqa: BLE001 - an unreadable flag keeps the last state
                pass
            self._flag_cache = (time.monotonic(), on)
        return on

    # ---- day state (restart-safe) ----

    def _new_day(self, today: str) -> None:
        fresh = self.day != today
        super()._new_day(today)
        if not fresh:
            return
        self.calls, self.errors_in_row, self.done_for_day = 0, 0, False
        self.fired, self.last_ask_min, self.last_extreme, self.last_loss_min = set(), -999, {}, -999
        self.asking, self._answer, self.peak_bid = None, None, 0.0
        self.shadows = []
        if not self.path.is_file():
            return
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for line in lines:
            if f'"day":"{today}"' not in line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind, hm = ev.get("event"), str(ev.get("ts") or "")[11:16]
            if kind == "ask":
                self.calls += 1
                self.fired.update(ev.get("fired") or [])
                if hm:
                    self.last_ask_min = _mins(hm)
            elif kind == "decision":
                self.errors_in_row = self.errors_in_row + 1 if ev.get("error") else 0
                if ev.get("action") == "DONE_FOR_DAY":
                    self.done_for_day = True
            elif kind == "open" and self.position is not None:
                for k in ("invalidation", "target", "horizon_min", "thesis", "day_type", "trigger"):
                    self.position[k] = ev.get(k)
            elif kind == "close" and float(ev.get("pnl") or 0) <= 0 and hm:
                self.last_loss_min = _mins(hm)
            elif kind == "would_have_open":
                self.shadows.append({**ev, "marks": {}})
            elif kind == "would_have":
                self.shadows = [x for x in self.shadows if x.get("ts") != ev.get("opened_ts")]
        if self.position is not None:
            self.peak_bid = float(self.position.get("fill") or 0.0)

    # ---- the engine asks once a minute for a feed ----

    def decision_due(self, now: datetime) -> bool:
        hm = now.strftime("%H:%M")
        return hm != self.done_minute and now.second >= 3 and "09:16" <= hm < EXIT_AT

    def on_frame(self, *, now: datetime, feed: dict[str, Any], book: QuoteSource) -> dict[str, Any] | None:
        today, hm = now.strftime("%Y-%m-%d"), now.strftime("%H:%M")
        self._new_day(today)
        if not self.paper_enabled():
            if self.asking is not None:  # an answer on its way is dropped
                self.asking = None
                with self._lock:
                    self._answer = None
            self.last_reject = "switched off"
            self.pending_entry = None
            if self.position is not None:
                return self._close(now, book, "switched_off")
            return None
        self._shadow_marks(now, hm, book)
        ev = self._take_answer(now, book)
        if ev is not None:
            return ev
        if self.pending_entry is not None and self.position is None:
            ask, out = self.pending_entry
            if time.monotonic() - ask["at"] > ANSWER_MAX_AGE_S or hm > LAST_ENTRY:
                self.pending_entry = None
                self.last_reject = "no quote before the answer expired"
            else:
                ev = self._enter(now, ask, out, book)  # sets pending_entry again if the quote is still missing
                if ev is not None:
                    return ev
        if self.position is not None:
            ev = self._code_exits(now, hm, book)
            if ev is not None or self.position is None:
                return ev
        if not self.decision_due(now) or not feed or feed.get("error"):
            return None
        self.done_minute = hm
        bars = [b for b in (feed.get("bars_today") or [])
                if isinstance(b, dict) and b.get("c") is not None and str(b.get("t") or "").startswith(today)
                and str(b["t"])[11:16] < hm]  # closed candles only
        if not bars:
            return None  # NIFTY has not traded today (holiday): never trade at stale quotes
        if self.position is not None:
            return self._thesis_exits(now, hm, bars, book)
        why = self._triggers(hm, bars, feed)
        if not why or not self._may_ask(hm):
            return None
        self._ask(now, hm, why, bars, feed, book)
        return None

    # ---- when to ask ----

    def _triggers(self, hm: str, bars: list[dict[str, Any]], feed: dict[str, Any]) -> list[str]:
        """Setups that fire this minute (each once a day; new extremes again after NEW_EXTREME_GAP_MIN)."""
        out: list[str] = []
        if hm in CHECK_TIMES:
            out.append(f"check_{hm}")
        if len(bars) < 2:
            return out
        o, c, pc = float(bars[0]["o"]), float(bars[-1]["c"]), float(bars[-2]["c"])
        orb = [b for b in bars if str(b["t"])[11:16] <= "09:29"]
        if hm >= "09:31" and len(orb) >= 10:
            orh, orl = max(float(b["h"]) for b in orb), min(float(b["l"]) for b in orb)
            if c > orh >= pc:
                out.append("or_high_break")
            if c < orl <= pc:
                out.append("or_low_break")
        if hm >= "10:00" and len(bars) >= 3:
            prior = bars[:-1]
            now_m = _mins(hm)
            if c > max(float(b["h"]) for b in prior) and now_m - self.last_extreme.get("hi", -999) >= NEW_EXTREME_GAP_MIN:
                out.append("new_day_high")
            if c < min(float(b["l"]) for b in prior) and now_m - self.last_extreme.get("lo", -999) >= NEW_EXTREME_GAP_MIN:
                out.append("new_day_low")
        if hm >= AVG_CROSS_FROM and len(bars) >= 3:  # NIFTY has no volume: the day's average typical price stands in for VWAP
            tp = [(float(b["h"]) + float(b["l"]) + float(b["c"])) / 3 for b in bars]
            avg_now, avg_prev = sum(tp) / len(tp), sum(tp[:-1]) / (len(tp) - 1)
            now_m = _mins(hm)
            if pc <= avg_prev and c > avg_now and now_m - self.last_extreme.get("au", -999) >= AVG_CROSS_GAP_MIN:
                out.append("avg_price_cross_up")
            if pc >= avg_prev and c < avg_now and now_m - self.last_extreme.get("ad", -999) >= AVG_CROSS_GAP_MIN:
                out.append("avg_price_cross_down")
        mv = (c / o - 1) * 100
        if mv >= STRETCH_PCT:
            out.append("stretch_up_0.6pct")
        if mv <= -STRETCH_PCT:
            out.append("stretch_down_0.6pct")
        prev = feed.get("prev_day") if isinstance(feed.get("prev_day"), dict) else None
        pcl = _f((prev or {}).get("close"))
        if pcl and abs(o / pcl - 1) * 100 >= GAP_PCT:
            last = bars[-1]
            if float(last["l"]) <= pcl <= float(last["h"]):
                out.append("gap_fill_touch")
        vchg = _f(feed.get("vix_chg"))
        if vchg is not None and vchg >= VIX_JUMP_PTS:
            out.append("vix_jump")
        repeat = ("new_day_high", "new_day_low", "avg_price_cross_up", "avg_price_cross_down")
        once = [t for t in out if t not in repeat]
        fresh = [t for t in once if t not in self.fired]
        fresh += [t for t in out if t in repeat]
        return fresh

    def _may_ask(self, hm: str) -> bool:
        if self.asking is not None or self.decider is None:
            return False
        if not (ENTRY_FROM <= hm <= LAST_ENTRY):
            self.last_reject = "outside the entry window"
            return False
        if self.done_for_day:
            self.last_reject = "LLM said DONE_FOR_DAY"
            return False
        if self.trades >= MAX_TRADES:
            self.last_reject = f"{MAX_TRADES} trades today"
            return False
        if self.calls >= MAX_CALLS_DAY:
            self.last_reject = f"{MAX_CALLS_DAY} asks today"
            return False
        if self.errors_in_row >= MAX_ERRORS_DAY:
            self.last_reject = "LLM unavailable today"
            return False
        now_m = _mins(hm)
        if now_m - self.last_ask_min < ASK_COOLDOWN_MIN:
            return False
        if now_m - self.last_loss_min < LOSS_PAUSE_MIN:
            self.last_reject = "pause after a loss"
            return False
        return True

    def _ask(self, now: datetime, hm: str, why: list[str], bars: list[dict[str, Any]], feed: dict[str, Any],
             book: QuoteSource) -> None:
        state = self.state(now, bars, feed, book, why)
        for t in why:
            if t == "new_day_high":
                self.last_extreme["hi"] = _mins(hm)
            elif t == "new_day_low":
                self.last_extreme["lo"] = _mins(hm)
            elif t == "avg_price_cross_up":
                self.last_extreme["au"] = _mins(hm)
            elif t == "avg_price_cross_down":
                self.last_extreme["ad"] = _mins(hm)
        self.fired.update(t for t in why if t not in ("new_day_high", "new_day_low", "avg_price_cross_up",
                                                       "avg_price_cross_down"))
        self.calls += 1
        self.last_ask_min = _mins(hm)
        self._append({"event": "ask", "ts": now.isoformat(), "day": self.day, "hm": hm, "trigger": why,
                      "prompt": PROMPT_VERSION,
                      "fired": [t for t in why if t not in ("new_day_high", "new_day_low", "avg_price_cross_up",
                                                            "avg_price_cross_down")], "inputs": state})
        self._ask_id += 1
        ask_id = self._ask_id
        self.asking = {"id": ask_id, "hm": hm, "trigger": why, "at": time.monotonic(), "feed": dict(feed),
                       "nifty": state["nifty"]["last"]}
        decider, macro = self.decider, self.macro

        def work() -> None:
            got: dict[str, Any] = {}

            def fetch() -> None:
                try:
                    got.update(macro() or {})
                except Exception:  # noqa: BLE001
                    pass

            mt = threading.Thread(target=fetch, name="llm-buy-v3-macro", daemon=True)
            mt.start()
            mt.join(MACRO_WAIT_S)
            if got and not mt.is_alive():
                state["overnight_and_macro"] = dict(got)
            out = decider.decide(state)
            with self._lock:
                self._answer = (ask_id, out)  # tagged: a late answer to an abandoned ask is never used for the next

        threading.Thread(target=work, name="llm-buy-v3", daemon=True).start()

    # ---- the answer ----

    def _take_answer(self, now: datetime, book: QuoteSource) -> dict[str, Any] | None:
        asking = self.asking
        ev = self._take_answer_inner(now, book)
        if asking is not None and self.asking is None and ev is None and self.position is None \
                and self.pending_entry is None:
            self._shadow_open(now, asking, book)
        return ev

    def _take_answer_inner(self, now: datetime, book: QuoteSource) -> dict[str, Any] | None:
        if self.asking is None:
            return None
        with self._lock:
            got, self._answer = self._answer, None
        out = got[1] if got is not None and got[0] == self.asking["id"] else None
        if out is None:
            if time.monotonic() - self.asking["at"] > LLM_TIMEOUT_S + 30:
                out = {"error": "llm_hung"}
            else:
                return None
        ask, self.asking = self.asking, None
        age = time.monotonic() - ask["at"]
        act = str(out.get("action") or "")
        self.errors_in_row = self.errors_in_row + 1 if out.get("error") else 0
        self.last_decision = {"hm": ask["hm"], "trigger": ask["trigger"], **{k: v for k, v in out.items() if k != "usage"}}
        self._append({"event": "decision", "ts": now.isoformat(), "day": self.day, "hm": ask["hm"],
                      "trigger": ask["trigger"], "action": act or "ERROR", "answer_s": round(age, 1), **out})
        if act == "DONE_FOR_DAY":
            self.done_for_day = True
            return None
        if act not in ("BUY_CE", "BUY_PE"):
            return None
        if out.get("confidence") == "low":
            self.last_reject = "low confidence: treated as WAIT"
            return None
        if age > ANSWER_MAX_AGE_S or now.strftime("%H:%M") > LAST_ENTRY or self.position is not None:
            self.last_reject = "answer too late"
            return None
        return self._enter(now, ask, out, book)

    def _enter(self, now: datetime, ask: dict[str, Any], out: dict[str, Any], book: QuoteSource) -> dict[str, Any] | None:
        leg = "ce" if out["action"] == "BUY_CE" else "pe"
        feed = ask["feed"]
        symbol, strike = feed.get(f"{leg}_symbol"), int(feed.get("atm") or 0)
        px = self._buy_px(book, str(symbol)) if symbol else None
        self.pending_entry = None
        if not symbol or not strike or not px:
            self.last_reject = "no quote: retrying"
            self.pending_entry = (ask, out)  # retried every second while the answer is fresh (ANSWER_MAX_AGE_S)
            return None
        ref = float(ask["nifty"])
        inv = _f(out.get("invalidation_nifty"))
        dist = (ref - inv) if (inv is not None and leg == "ce") else (inv - ref) if inv is not None else None
        atr = atr_15m(ask["feed"].get("bars_today") or [], str(ask["hm"]))
        floor = invalidation_floor(atr)
        if dist is None or dist <= 0:  # missing or on the wrong side: the floor
            dist = floor
        dist = min(max(dist, floor), INVALIDATION_MAX_PTS)
        level = round(ref - dist if leg == "ce" else ref + dist, 1)
        hz = _f(out.get("horizon_min"))
        horizon = int(min(max(hz if hz else HORIZON_DEFAULT, HORIZON_MIN), HORIZON_MAX))
        qty = int(self.lot_size)
        ev = self._append({"event": "open", "ts": now.isoformat(), "day": self.day, "leg": leg, "symbol": symbol,
                           "strike": strike, "qty": qty, "fill": round(px, 2), "entry": round(px, 2), "side": "long",
                           "nifty_at_ask": ref, "invalidation": level, "invalidation_asked": inv,
                           "atr_15m": None if atr is None else round(atr, 1), "invalidation_floor": round(floor, 1), "target": _target(leg, ref, out.get("target_nifty")),
                           "horizon_min": horizon, "thesis": out.get("thesis"), "day_type": out.get("day_type"),
                           "confidence": out.get("confidence"), "trigger": ask["trigger"],
                           "reason": f"{out.get('day_type')}: {out.get('thesis')}"})
        if ev is None:
            return None
        self.trades += 1
        self.peak_bid = round(px, 2)
        self.position = {"leg": leg, "symbol": symbol, "strike": strike, "qty": qty, "fill": round(px, 2),
                         "opened_at": now.isoformat(), "invalidation": level, "horizon_min": horizon, "target": _target(leg, ref, out.get("target_nifty")),
                         "thesis": out.get("thesis"), "day_type": out.get("day_type"), "trigger": ask["trigger"]}
        self.last_reject = None
        return ev

    # ---- would-have shadow (ledger only) ----

    def _shadow_open(self, now: datetime, ask: dict[str, Any], book: QuoteSource) -> None:
        """An answer that left the book flat: note both ATM asks it saw, to price buying either side later."""
        d = self.last_decision or {}
        if d.get("error") or now.strftime("%H:%M") >= EXIT_AT:
            return
        feed, legs = ask.get("feed") or {}, {}
        for leg in ("ce", "pe"):
            sym = feed.get(f"{leg}_symbol")
            px = self._buy_px(book, str(sym)) if sym else None
            if sym and px:
                legs[leg] = {"symbol": sym, "ask": round(px, 2)}
        if not legs:
            return
        ev = self._append({"event": "would_have_open", "ts": now.isoformat(), "day": self.day, "hm": ask.get("hm"),
                           "trigger": ask.get("trigger"), "action": d.get("action"), "day_type": d.get("day_type"),
                           "confidence": d.get("confidence"), "nifty": ask.get("nifty"), "qty": int(self.lot_size),
                           "legs": legs})
        if ev is not None:
            self.shadows.append({**ev, "marks": {}})

    def _shadow_marks(self, now: datetime, hm: str, book: QuoteSource) -> None:
        """Bids SHADOW_MARKS minutes after each flat answer and at EXIT_AT; then one 'shadow' line with the P&L."""
        if not self.shadows:
            return
        for sh in list(self.shadows):
            try:
                age = (now - datetime.fromisoformat(str(sh["ts"]))).total_seconds() / 60
            except (TypeError, ValueError):
                self.shadows.remove(sh)
                continue
            for m in SHADOW_MARKS:  # a mark more than 5 min late (engine restart) is skipped, never priced late
                if age >= m + 5 and f"{m}m" not in sh["marks"]:
                    sh["marks"][f"{m}m"] = None
            due = [f"{m}m" for m in SHADOW_MARKS if m <= age < m + 5 and hm < EXIT_AT and f"{m}m" not in sh["marks"]]
            if hm >= EXIT_AT:
                due.append("exit")
            for key in due:
                bids = {leg: self._sell_px(book, str(x["symbol"])) for leg, x in sh["legs"].items()}
                if any(v is None for v in bids.values()):
                    continue  # no quote this second: try again
                sh["marks"][key] = {"hm": hm, **{leg: round(v, 2) for leg, v in bids.items()}}
            if "exit" not in sh["marks"]:
                continue
            qty, out = int(sh.get("qty") or self.lot_size), {}
            for key, mk in sh["marks"].items():
                if mk is None:
                    continue
                row = {"hm": mk["hm"]}
                for leg, x in sh["legs"].items():
                    a, b = float(x["ask"]), float(mk[leg])
                    ch = float(kite_nfo_charges([(a, qty, "buy"), (b, qty, "sell")])["total"])
                    row[leg] = {"bid": b, "pnl": round((b - a) * qty - ch, 2)}
                out[key] = row
            self._append({"event": "would_have", "ts": now.isoformat(), "day": self.day, "opened_ts": sh["ts"],
                          "hm": sh.get("hm"), "action": sh.get("action"), "day_type": sh.get("day_type"),
                          "confidence": sh.get("confidence"), "nifty": sh.get("nifty"),
                          "legs": sh["legs"], "would_have": out})
            self.shadows.remove(sh)

    # ---- code exits ----

    def _close(self, now: datetime, book: QuoteSource, why: str) -> dict[str, Any] | None:
        ev = super()._close(now, book, why)
        if ev is not None and float(ev.get("pnl") or 0) <= 0:
            self.last_loss_min = _mins(now.strftime("%H:%M"))
        if ev is not None:
            self.peak_bid = 0.0
        return ev

    def _code_exits(self, now: datetime, hm: str, book: QuoteSource) -> dict[str, Any] | None:
        """Every second: 15:10, the hard stop and the trailing stop (option bid)."""
        if hm >= EXIT_AT:
            return self._close(now, book, "exit_1510")
        pos = self.position
        bid = self._sell_px(book, str(pos["symbol"]))
        if bid is None:
            return None
        fill = float(pos["fill"])
        self.peak_bid = max(self.peak_bid, bid)
        if bid <= fill * (1 - HARD_STOP_PCT):
            return self._close(now, book, "hard_stop")
        if self.peak_bid >= fill * (1 + TRAIL_ARM_PCT) and bid <= fill + (self.peak_bid - fill) * (1 - TRAIL_KEEP):
            return self._close(now, book, "trail_stop")
        return None

    def _thesis_exits(self, now: datetime, hm: str, bars: list[dict[str, Any]], book: QuoteSource) -> dict[str, Any] | None:
        """Once a minute: a closed candle beyond the invalidation level; the horizon passed while not in profit."""
        pos = self.position
        c = float(bars[-1]["c"])
        lvl = _f(pos.get("invalidation"))
        if lvl is not None and (c < lvl if pos["leg"] == "ce" else c > lvl):
            return self._exit_or_retry(now, book, "invalidated")
        tgt = _f(pos.get("target"))
        if tgt is not None and (c >= tgt if pos["leg"] == "ce" else c <= tgt):
            return self._exit_or_retry(now, book, "target")
        try:
            held = (now - datetime.fromisoformat(str(pos["opened_at"]))).total_seconds() / 60
        except (TypeError, ValueError):
            held = 0
        bid = self._sell_px(book, str(pos["symbol"]))
        if held >= float(pos.get("horizon_min") or HORIZON_DEFAULT) and bid is not None and bid <= float(pos["fill"]):
            return self._exit_or_retry(now, book, "thesis_timeout")
        return None

    def _exit_or_retry(self, now: datetime, book: QuoteSource, why: str) -> dict[str, Any] | None:
        """A once-a-minute exit that finds no bid is tried again next second, not next minute."""
        ev = self._close(now, book, why)
        if ev is None and self.position is not None:
            self.done_minute = ""
        return ev

    # ---- what the LLM sees ----

    def _journal(self, limit: int = 8) -> list[dict[str, Any]]:
        """Its own last closed trades (before today), newest last."""
        if not self.path.is_file():
            return []
        opens: dict[str, dict[str, Any]] = {}
        out: list[dict[str, Any]] = []
        try:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if '"event":"open"' not in line and '"event":"close"' not in line:
                    continue
                ev = json.loads(line)
                if ev.get("day") == self.day:
                    continue
                if ev.get("event") == "open":
                    opens[str(ev.get("symbol"))] = ev
                elif ev.get("event") == "close" and ev.get("pnl") is not None:
                    o = opens.pop(str(ev.get("symbol")), {})
                    out.append({"day": ev.get("day"), "time": str(o.get("ts") or "")[11:16], "option": str(ev.get("leg") or "").upper(),
                                "day_type": o.get("day_type"), "trigger": o.get("trigger"), "thesis": o.get("thesis"),
                                "exit": ev.get("reason"), "pnl_rs": round(float(ev["pnl"]))})
        except (OSError, json.JSONDecodeError, ValueError):
            return out[-limit:]
        return out[-limit:]

    def state(self, now: datetime, bars: list[dict[str, Any]], feed: dict[str, Any], book: QuoteSource,
              why: list[str]) -> dict[str, Any]:
        hm = now.strftime("%H:%M")
        o, c = float(bars[0]["o"]), float(bars[-1]["c"])
        hi_b = max(bars, key=lambda b: float(b["h"]))
        lo_b = min(bars, key=lambda b: float(b["l"]))
        hi, lo = float(hi_b["h"]), float(lo_b["l"])
        closes = [float(b["c"]) for b in bars]

        def back(k: int) -> float | None:
            return round(c - closes[-1 - k], 1) if len(closes) > k else None

        avg = sum((float(b["h"]) + float(b["l"]) + float(b["c"])) / 3 for b in bars) / len(bars)
        orb = [b for b in bars if str(b["t"])[11:16] <= "09:29"]
        prev = feed.get("prev_day") if isinstance(feed.get("prev_day"), dict) else None
        pcl = _f((prev or {}).get("close"))
        gap = round((o / pcl - 1) * 100, 2) if pcl else None
        gap_open = bool(pcl) and not (lo <= pcl <= hi)
        exp = str(feed.get("expiry") or "")[:10]
        try:
            dte = (date.fromisoformat(exp) - now.date()).days if exp else None
        except ValueError:
            dte = None
        ce, pe = _f(feed.get("ce")), _f(feed.get("pe"))
        ce_sym, pe_sym = feed.get("ce_symbol"), feed.get("pe_symbol")
        ce_ask = self._buy_px(book, str(ce_sym)) if ce_sym else None
        pe_ask = self._buy_px(book, str(pe_sym)) if pe_sym else None
        move = round((c / o - 1) * 100, 2)
        try:
            mte = ((datetime.fromisoformat(f"{exp}T15:30:00").replace(tzinfo=now.tzinfo) - now).total_seconds() / 60
                   if exp else None)
        except ValueError:
            mte = None
        ce_bid = quote_bid(book.get(str(ce_sym))) if ce_sym else None  # plain bid or top of Kite depth
        pe_bid = quote_bid(book.get(str(pe_sym))) if pe_sym else None
        s: dict[str, Any] = {
            "time": hm, "weekday": now.strftime("%A"), "trigger": why,
            "minutes_to_forced_exit": _mins(EXIT_AT) - _mins(hm),
            "calendar": {"expiry": exp or None, "days_to_expiry": dte, "expiry_day": dte == 0,
                         **_safe(calendar_flags, now, prev)},
            "nifty": {"last": round(c, 1), "open_0915": round(o, 1), "move_from_open_pct": move,
                      "gap_at_open_pct": gap, "gap_still_open": gap_open if gap is not None else None,
                      "day_high": round(hi, 1), "day_high_at": str(hi_b["t"])[11:16],
                      "day_low": round(lo, 1), "day_low_at": str(lo_b["t"])[11:16],
                      "day_range_pct": round((hi - lo) / o * 100, 2), "average_price_today": round(avg, 1),
                      "atr_15m_pts": None if (a15 := atr_15m(bars, hm)) is None else round(a15, 1),
                      "move_5m_pts": back(5), "move_15m_pts": back(15), "move_30m_pts": back(30)},
            "candles_5m_today": candles_5m(bars)[-78:],
            "last_10_candles_1m": [f"{str(b['t'])[11:16]} {float(b['o']):.0f}/{float(b['h']):.0f}/{float(b['l']):.0f}/{float(b['c']):.0f}"
                                   for b in bars[-10:]],
            "vix": {"now": feed.get("vix"), "change_since_open_pts": feed.get("vix_chg")},
            "options": {k: v for k, v in {
                "atm_strike": feed.get("atm"), "atm_call_ask": ce_ask or ce, "atm_put_ask": pe_ask or pe,
                "atm_straddle": round(ce + pe, 1) if ce and pe else None, "atm_iv": feed.get("iv"),
                "iv_percentile_1y": feed.get("ivp"), "put_call_ratio": feed.get("pcr")}.items() if v is not None},
            "hurdle": _safe(hurdle_block, self.history, hm, c, (ce_ask or ce, ce_bid), (pe_ask or pe, pe_bid), mte,
                            _mins(EXIT_AT) - _mins(hm)),
            "options_vs_realised": _safe(options_vs_realised, bars, prev, (ce + pe) if ce and pe else None, c, mte),
            "history_card": history_card(self.history, hm, move, gap, gap_open, c),
            "today": {"asks_so_far": self.calls, "asks_left": MAX_CALLS_DAY - self.calls - 1,
                      "trades": self.trades, "trades_left": "no daily limit",
                      "realized_rs": round(self.realized)},
            "recent_trades": self._journal(),
        }
        if len(orb) >= 10:
            s["nifty"]["opening_range_0915_0929"] = {"high": round(max(float(b["h"]) for b in orb), 1),
                                                     "low": round(min(float(b["l"]) for b in orb), 1)}
        if prev:
            s["previous_day"] = {k: round(float(prev[k]), 1) for k in ("open", "high", "low", "close") if prev.get(k) is not None}
        return s

    # ---- dashboard ----

    def snapshot(self, book: QuoteSource | None = None) -> dict[str, Any]:
        snap = super().snapshot(book)
        snap.pop("entries_stopped", None)
        snap.pop("losses_today", None)
        snap["model"] = MODEL
        snap["paper_on"] = self.paper_enabled()
        snap["asks_today"] = self.calls
        snap["max_asks"] = MAX_CALLS_DAY
        snap["asking"] = bool(self.asking)
        snap["done_for_day"] = self.done_for_day
        snap["last_decision"] = self.last_decision
        if snap.get("position") is not None:
            p = self.position or {}
            snap["position"].update({k: p.get(k) for k in ("invalidation", "target", "horizon_min", "thesis", "day_type")})
        snap["window"] = (f"asks every 5 min {CHECK_TIMES[0]}-{CHECK_TIMES[-1]} and on setups (max {MAX_CALLS_DAY}/day) · "
                          f"entries {ENTRY_FROM}-{LAST_ENTRY}, no daily trade cap, one at a time · code exits: "
                          f"invalidation level, target, horizon, trail +{int(TRAIL_ARM_PCT * 100)}%/half back, "
                          f"-{int(HARD_STOP_PCT * 100)}%, {EXIT_AT}")
        return snap
