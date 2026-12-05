"""Track three lines from existing ledgers — no book code changes.

  1. Sonnet as is          (paper_llm_buyer.jsonl closes)
  2. Sonnet + G2T10 guards (offline: no entry before 10:00; no new entry after 2 losses that day)
  3. G2T10                 (paper_g2t10.jsonl closes)

Guards only drop whole trades; exits stay as recorded. Default days: Sonnet from 11 Nov 2026
onward (9 Nov was GPT-4.1 live). Pull ledgers from OCI first if needed:

  scp opc@…:~/atlas_lite/data/paper_{llm_buyer,g2t10}.jsonl data/oci/

  python3 research/scripts/llm_g2t10_guards_track.py
  python3 research/scripts/llm_g2t10_guards_track.py --llm data/oci/paper_llm_buyer.jsonl \\
      --g2t10 data/oci/paper_g2t10.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIRST_ENTRY = "10:00"
MAX_LOSSES = 2
SONNET_FROM = "2026-11-11"  # 9 Nov was GPT-4.1 live


def _load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # skip a corrupted line; same caution as the server summary
    return rows


def _trades(rows: list[dict]) -> list[dict]:
    """Pair open→close in order (one position at a time)."""
    out, pending = [], None
    for ev in rows:
        kind = ev.get("event")
        if kind == "open":
            pending = ev
        elif kind == "close" and pending is not None:
            out.append({
                "day": str(ev.get("day") or pending.get("day") or "")[:10],
                "open_hm": str(pending.get("ts") or "")[11:16],
                "close_hm": str(ev.get("ts") or "")[11:16],
                "leg": pending.get("leg") or ev.get("leg"),
                "pnl": float(ev.get("pnl") or 0.0),
                "live": bool(pending.get("live") or ev.get("live")),
            })
            pending = None
    return out


def _by_day(trades: list[dict], *, since: str | None = None) -> dict[str, list[dict]]:
    days: dict[str, list[dict]] = defaultdict(list)
    for t in trades:
        if since and t["day"] < since:
            continue
        days[t["day"]].append(t)
    return dict(sorted(days.items()))


def apply_guards(day_trades: list[dict], *, first_entry: str = FIRST_ENTRY,
                 max_losses: int = MAX_LOSSES) -> list[dict]:
    kept, losses = [], 0
    for t in day_trades:
        if t["open_hm"] < first_entry:
            continue
        if losses >= max_losses:
            continue
        kept.append(t)
        if t["pnl"] <= 0:
            losses += 1
    return kept


def _fmt(n: float) -> str:
    return f"{n:+,.0f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--llm", type=Path, default=ROOT / "data/oci/paper_llm_buyer.jsonl")
    ap.add_argument("--g2t10", type=Path, default=ROOT / "data/oci/paper_g2t10.jsonl")
    ap.add_argument("--since", default=SONNET_FROM, help="First Sonnet day (YYYY-MM-DD)")
    args = ap.parse_args()

    if not args.llm.is_file():
        raise SystemExit(f"missing LLM ledger: {args.llm}")
    sonnet = _by_day(_trades(_load(args.llm)), since=args.since)
    g2 = _by_day(_trades(_load(args.g2t10))) if args.g2t10.is_file() else {}

    days = sorted(set(sonnet) | set(g2))
    print(f"Tracking from {args.since} · guards: entry ≥ {FIRST_ENTRY}, stop after {MAX_LOSSES} losses\n")
    print(f"{'day':<12} {'Sonnet':>10} {'+guards':>10} {'G2T10':>10}  notes")
    print("-" * 64)
    tot_s = tot_g = tot_b = 0.0
    n_s = n_g = n_b = 0
    for day in days:
        raw = sonnet.get(day, [])
        guarded = apply_guards(raw)
        g2_day = g2.get(day, [])
        s = sum(t["pnl"] for t in raw)
        g = sum(t["pnl"] for t in guarded)
        b = sum(t["pnl"] for t in g2_day)
        tot_s += s
        tot_g += g
        tot_b += b
        n_s += len(raw)
        n_g += len(guarded)
        n_b += len(g2_day)
        skipped = len(raw) - len(guarded)
        note = f"{len(raw)}→{len(guarded)} trades" + (f", skipped {skipped}" if skipped else "")
        if g2_day:
            note += f"; G2T10 {len(g2_day)}"
        print(f"{day:<12} {_fmt(s):>10} {_fmt(g):>10} {_fmt(b):>10}  {note}")
    print("-" * 64)
    print(f"{'TOTAL':<12} {_fmt(tot_s):>10} {_fmt(tot_g):>10} {_fmt(tot_b):>10}  "
          f"{n_s} / {n_g} / {n_b} trades")
    print("\nNo llm_buyer / g2t10 code changes — scoreboard only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
