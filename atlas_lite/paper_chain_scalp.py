"""Chain-mispricing scalp: a paper-only research book (operator's call, 29 Nov 2026). Never live, no LLM, no orders.

Idea (scratchpad chain_mispricing.py, 47 recorded days): each strike's call and put imply a forward for NIFTY
(K + mid(CE) - mid(PE)); all strikes should agree. A leg whose mid sits THRESHOLD_PTS or more below the price implied by
the chain's median forward is "cheap" and snaps back within seconds. Buying it at the ask the same second and selling at
the bid 5 s later made +0.41 pts a unit at >= 1.5 pts; entering 1 s later lost -0.16 (Kite's feed is ~0.8 s behind
the exchange, so the cheap quote is usually gone before an order could land).

This book measures that gap on live quotes. Every signal records TWO paper fills, side by side:
- instant: bought at the ask seen with the signal (what a naive backtest assumes),
- delayed: bought at the ask seen 0.25 / 0.5 / 1 s later (VARIANTS; when a real order might arrive; a faster broker
  would sit nearer the short delays);
each sold at the bid HOLD_S after its own entry, 1 lot, Kite charges. Legs: NIFTY ATM-1 / ATM / ATM+1, CE and PE, the
nearest expiry; every 0.25 s, 09:20-15:10; one signal per leg per COOLDOWN_S; at most MAX_SIGNALS_DAY a day.
Ledger: paper_chain_scalp.jsonl, one 'trade' line per finished signal.
"""

from __future__ import annotations

import json
import os
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from atlas_lite.kite_charges import kite_nfo_charges

STRATEGY = "chain_scalp"
LEDGER_NAME = "paper_chain_scalp.jsonl"
NAME = "Chain-mispricing scalp · research · paper"
THRESHOLD_PTS = 1.5
HOLD_S = 5.0
LATENCY_S = 1.0
# Fills recorded per signal: the ask seen with the signal, and the ask seen this many seconds later (when a real order
# might land); a faster broker feed / order path would move us toward the shorter delays.
VARIANTS = (("instant", 0.0), ("+0.25s", 0.25), ("+0.5s", 0.5), ("+1s", 1.0))
COOLDOWN_S = 10.0
MAX_SIGNALS_DAY = 300
START, STOP = "09:20", "15:10"


def paper_chain_scalp_enabled() -> bool:
    return os.environ.get("ATLAS_LITE_PAPER_CHAIN_SCALP", "1").strip().lower() in ("1", "true", "yes")


def chain_deviations(legs: dict[tuple[int, str], tuple[float, float]]) -> dict[tuple[int, str], float]:
    """Mid minus the price implied by the chain's median forward, per leg. Needs CE and PE at 3+ strikes."""
    ks = sorted({k for k, side in legs if (k, "CE") in legs and (k, "PE") in legs})
    if len(ks) < 3:
        return {}
    mid = {key: (b + a) / 2 for key, (b, a) in legs.items()}
    fwd = statistics.median(k + mid[(k, "CE")] - mid[(k, "PE")] for k in ks)
    out = {}
    for k in ks:
        out[(k, "CE")] = mid[(k, "CE")] - (fwd - k + mid[(k, "PE")])
        out[(k, "PE")] = mid[(k, "PE")] - (k - fwd + mid[(k, "CE")])
    return out


def _pnl(entry: float, exit_: float, qty: int) -> tuple[float, float]:
    ch = kite_nfo_charges([(entry, qty, "buy"), (exit_, qty, "sell")]).get("total", 0.0)
    return round((exit_ - entry) * qty - ch, 2), round(ch, 2)


@dataclass
class PaperChainScalp:
    path: Path
    lot_size: int = 65
    threshold: float = THRESHOLD_PTS
    strategy: str = STRATEGY
    name: str = NAME
    day: str = ""
    signals_today: int = 0
    totals: dict[str, float] = field(default_factory=lambda: {v: 0.0 for v, _ in VARIANTS})
    wins: dict[str, int] = field(default_factory=lambda: {v: 0 for v, _ in VARIANTS})
    done_today: int = 0
    open: list[dict[str, Any]] = field(default_factory=list)
    last_signal_at: dict[str, float] = field(default_factory=dict)
    last_trade: dict[str, Any] | None = None

    def _new_day(self, today: str) -> None:
        if self.day == today:
            return
        self.day, self.signals_today, self.done_today, self.open, self.last_signal_at = today, 0, 0, [], {}
        self.totals, self.wins = {v: 0.0 for v, _ in VARIANTS}, {v: 0 for v, _ in VARIANTS}
        if self.path.is_file():  # a restart keeps today's tally
            try:
                for line in self.path.read_text(encoding="utf-8").splitlines():
                    if f'"day":"{today}"' not in line:
                        continue
                    ev = json.loads(line)
                    self.signals_today += 1
                    self.done_today += 1
                    for v, _ in VARIANTS:
                        p = float(ev[v]["pnl"])
                        self.totals[v] += p
                        self.wins[v] += p > 0
                    self.last_trade = ev
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                pass

    def step(self, now: datetime, legs: dict[tuple[int, str], tuple[float, float, str]],
             quote: Callable[[str], tuple[float, float] | None]) -> list[dict[str, Any]]:
        """One check. legs: (strike, 'CE'/'PE') -> (bid, ask, symbol) for ATM-1..ATM+1. quote(symbol) -> (bid, ask)."""
        today, hm = now.strftime("%Y-%m-%d"), now.strftime("%H:%M")
        self._new_day(today)
        t = now.timestamp()
        finished = self._advance(t, now, quote)
        if not (START <= hm < STOP) or self.signals_today >= MAX_SIGNALS_DAY:
            return finished
        dev = chain_deviations({k: (v[0], v[1]) for k, v in legs.items() if v[0] and v[1] and v[1] > v[0]})
        for key, d in dev.items():
            if d > -self.threshold:
                continue
            bid, ask, sym = legs[key]
            if t - self.last_signal_at.get(sym, -1e18) < COOLDOWN_S:
                continue
            self.last_signal_at[sym] = t
            self.signals_today += 1
            tr: dict[str, Any] = {"symbol": sym, "strike": key[0], "leg": key[1], "dev": round(d, 2), "t0": t,
                                  "ts": now.isoformat()}
            for v, lag in VARIANTS:
                tr[v] = {"entry": ask, "t": t} if lag == 0 else {}
            self.open.append(tr)
        return finished

    def _advance(self, t: float, now: datetime, quote: Callable[[str], tuple[float, float] | None]) -> list[dict[str, Any]]:
        done = []
        for tr in list(self.open):
            q = quote(tr["symbol"])
            if q is None:
                if t - tr["t0"] > 120:  # quote lost: drop the signal unrecorded
                    self.open.remove(tr)
                continue
            bid, ask = q
            for v, lag in VARIANTS:
                x = tr[v]
                if "entry" not in x and t >= tr["t0"] + lag:
                    x["entry"], x["t"] = ask, t
                if "entry" in x and "exit" not in x and t >= x["t"] + HOLD_S:
                    x["exit"] = bid
            if all("exit" in tr[v] for v, _ in VARIANTS):
                qty = int(self.lot_size)
                ev = {"event": "trade", "ts": tr["ts"], "day": self.day, "symbol": tr["symbol"], "strike": tr["strike"],
                      "leg": tr["leg"], "dev": tr["dev"], "qty": qty}
                for v, _ in VARIANTS:
                    p, ch = _pnl(tr[v]["entry"], tr[v]["exit"], qty)
                    ev[v] = {"entry": tr[v]["entry"], "exit": tr[v]["exit"], "pnl": p, "charges": ch}
                    self.totals[v] += p
                    self.wins[v] += p > 0
                self.open.remove(tr)
                self.done_today += 1
                self.last_trade = ev
                try:
                    with self.path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(ev, separators=(",", ":")) + "\n")
                except OSError:
                    pass
                done.append(ev)
        return done

    def snapshot(self) -> dict[str, Any]:
        n = self.done_today
        return {"ok": True, "mode": "paper", "enabled": True, "live_orders": False, "book": self.strategy, "name": self.name,
                "day": self.day, "signals_today": self.signals_today, "trades_today": n, "open_signals": len(self.open),
                "pnl_today": {v: round(self.totals[v]) for v, _ in VARIANTS},
                "won_today": {v: self.wins[v] for v, _ in VARIANTS},
                "instant_pnl_today": round(self.totals["instant"]), "realistic_pnl_today": round(self.totals["+1s"]),
                "instant_won": self.wins["instant"], "realistic_won": self.wins["+1s"], "last_trade": self.last_trade,
                "window": (f"{START}-{STOP} every 0.25 s · NIFTY ATM±1 CE/PE · a leg >= {self.threshold} pts below the chain's "
                           f"implied price -> paper buy at the ask: instant vs +0.25 / +0.5 / +1 s "
                           f"later; each sold at the bid {HOLD_S:.0f} s after entry · 1 lot, Kite charges · research only")}
