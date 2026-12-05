#!/usr/bin/env python3
"""Today's short ATM straddle 09:30 -> 15:00 from depth tape (scratchpad only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402

DAY = "2026-12-02"
DEPTH = ROOT / f"data/recordings/depth-{DAY}.jsonl"
STRUCT = ROOT / f"data/recordings/structure-{DAY}.jsonl"
QTY = 65


def scan(path: Path, want_start: str, want_end: str, strike: int | None = None):
    out: dict[str, dict] = {}
    with path.open() as f:
        for line in f:
            o = json.loads(line)
            if o.get("index") != "nifty":
                continue
            hm = o["ts"][11:16]
            if hm < want_start:
                continue
            if hm > want_end:
                break
            leg = o.get("leg") or ""
            if o.get("bid") is None or o.get("ask") is None:
                continue
            sk = int(o["strike"])
            if strike is None:
                if not leg.startswith("+0"):
                    continue
            elif sk != strike:
                continue
            key = "CE" if "CE" in leg else ("PE" if "PE" in leg else "")
            if key not in ("CE", "PE") or key in out:
                continue
            out[key] = {
                "bid": float(o["bid"]),
                "ask": float(o["ask"]),
                "strike": sk,
                "symbol": o["symbol"],
                "ts": o["ts"],
                "spot": o.get("spot"),
                "atm": o.get("atm"),
            }
            if len(out) == 2:
                break
    return out


def main() -> None:
    depth = DEPTH if DEPTH.exists() else Path(f"/home/opc/atlas_lite/data/recordings/depth-{DAY}.jsonl")
    struct = STRUCT if STRUCT.exists() else Path(f"/home/opc/atlas_lite/data/recordings/structure-{DAY}.jsonl")

    entry = scan(depth, "09:30", "09:32")
    if len(entry) < 2:
        entry = scan(depth, "09:30", "09:35")
    strike = entry["CE"]["strike"]
    exitq = scan(depth, "15:00", "15:02", strike=strike)
    if len(exitq) < 2:
        exitq = scan(depth, "14:58", "15:05", strike=strike)

    print("ENTRY", {k: {x: entry[k][x] for x in ("bid", "ask", "strike", "ts", "spot")} for k in entry})
    print("EXIT ", {k: {x: exitq[k][x] for x in ("bid", "ask", "strike", "ts", "spot")} for k in exitq})

    sell_ce, sell_pe = entry["CE"]["bid"], entry["PE"]["bid"]
    buy_ce, buy_pe = exitq["CE"]["ask"], exitq["PE"]["ask"]
    pnl = (sell_ce - buy_ce + sell_pe - buy_pe) * QTY
    charges = kite_nfo_charges(
        [(sell_ce, QTY, "sell"), (sell_pe, QTY, "sell"), (buy_ce, QTY, "buy"), (buy_pe, QTY, "buy")]
    )["total"]
    net = pnl - charges
    print()
    print(f"=== {DAY} short ATM straddle 09:30→15:00 (1 lot {QTY}) ===")
    print(f"strike {strike}  CE {entry['CE']['symbol']}  PE {entry['PE']['symbol']}")
    print(f"SELL bids CE {sell_ce} + PE {sell_pe} = {sell_ce + sell_pe:.2f}")
    print(f"BUY  asks CE {buy_ce} + PE {buy_pe} = {buy_ce + buy_pe:.2f}")
    print(f"straddle pts {(buy_ce + buy_pe) - (sell_ce + sell_pe):+.2f}")
    print(f"gross ₹{pnl:.0f}  charges ₹{charges:.0f}  NET ₹{net:.0f}")

    s930 = s1500 = None
    if struct.exists():
        with struct.open() as f:
            for line in f:
                o = json.loads(line)
                if o.get("hm") == "09:30":
                    s930 = o
                if o.get("hm") == "15:00":
                    s1500 = o
    if s930 and s1500:
        move = s1500["spot"] - s930["spot"]
        print(
            f"NIFTY {s930['spot']} → {s1500['spot']}  {move:+.2f} pts "
            f"({(s1500['spot'] / s930['spot'] - 1) * 100:+.2f}%)"
        )


if __name__ == "__main__":
    main()
