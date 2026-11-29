"""Chain-mispricing research book: the deviation maths, the signal, fills at each delay, cooldown, restart tally."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

from atlas_lite.paper_chain_scalp import VARIANTS, PaperChainScalp, chain_deviations

T0 = datetime.fromisoformat("2026-12-01T10:00:00+05:30")
K = (25550, 25600, 25650)


def legs(cheap_ce_600: float = 0.0, mids: dict | None = None) -> dict:
    # forward 25,600 everywhere: CE - PE = 25600 - K; the 25,600 CE marked down by `cheap_ce_600`
    base = {25550: (80.0, 30.0), 25600: (55.0, 55.0), 25650: (30.0, 80.0)}
    out = {}
    for k in K:
        ce, pe = base[k]
        if k == 25600:
            ce -= cheap_ce_600
        out[(k, "CE")] = (ce - 0.15, ce + 0.15, f"NFO:NIFTY26D01{k}CE")
        out[(k, "PE")] = (pe - 0.15, pe + 0.15, f"NFO:NIFTY26D01{k}PE")
    return out


def test_deviation_maths() -> None:
    d = chain_deviations({k: (v[0], v[1]) for k, v in legs().items()})
    assert all(abs(x) < 1e-9 for x in d.values())
    d = chain_deviations({k: (v[0], v[1]) for k, v in legs(2.0).items()})
    assert round(d[(25600, "CE")], 2) == -2.0 and round(d[(25600, "PE")], 2) == 2.0
    assert chain_deviations({(25600, "CE"): (1, 2), (25600, "PE"): (1, 2)}) == {}


def test_signal_records_every_delay_and_writes_one_trade(tmp_path: Path) -> None:
    b = PaperChainScalp(path=tmp_path / "c.jsonl")
    px = {"NFO:NIFTY26D0125600CE": [(52.85, 53.15)]}  # what the quote function returns over time

    def quote(sym: str):
        return px.get(sym, [(10.0, 10.3)])[-1]

    assert b.step(T0, legs(2.0), quote) == []  # signal: 25,600 CE 2 pts cheap
    assert b.signals_today == 1 and len(b.open) == 1 and b.open[0]["dev"] == -2.0
    assert b.step(T0 + timedelta(seconds=2), legs(2.0), quote) == []  # cooldown: no second signal on the same leg
    px["NFO:NIFTY26D0125600CE"].append((54.85, 55.15))  # after the first second the leg is back at fair
    out = []
    for s in range(3, 12):
        out += b.step(T0 + timedelta(seconds=s), legs(0.0), quote)
    assert len(out) == 1
    ev = out[0]
    assert set(v for v, _ in VARIANTS) <= set(ev)
    assert ev["instant"]["entry"] == 53.15 and ev["instant"]["exit"] == 54.85  # bought cheap, sold after the snap-back
    assert ev["+1s"]["entry"] == 53.15  # still the old ask: the test feed only changed at second 2
    assert ev["instant"]["pnl"] > 0 and ev["instant"]["charges"] > 0
    lines = [json.loads(x) for x in (tmp_path / "c.jsonl").read_text().splitlines()]
    assert len(lines) == 1 and lines[0]["leg"] == "CE"
    again = PaperChainScalp(path=tmp_path / "c.jsonl")
    again._new_day("2026-12-01")
    assert again.done_today == 1 and round(again.totals["instant"], 2) == ev["instant"]["pnl"]
    snap = again.snapshot()
    assert snap["live_orders"] is False and set(snap["pnl_today"]) == {v for v, _ in VARIANTS}


def test_no_signals_outside_the_window_or_without_a_full_chain(tmp_path: Path) -> None:
    b = PaperChainScalp(path=tmp_path / "c.jsonl")
    early = datetime.fromisoformat("2026-12-01T09:16:00+05:30")
    assert b.step(early, legs(3.0), lambda s: (1.0, 1.1)) == [] and b.signals_today == 0
    partial = {k: v for k, v in legs(3.0).items() if k[0] != 25650}
    assert b.step(T0, partial, lambda s: (1.0, 1.1)) == [] and b.signals_today == 0
