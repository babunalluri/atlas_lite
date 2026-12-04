#!/usr/bin/env python3
"""Seed data/vol_buy_daily.json for the Vol-buy paper book: the last ~15 trading days' NIFTY 50 OHLC and India VIX
close from Kite daily candles. Run once on the server after deploy (the book appends each day itself afterwards):
    docker exec atlas-lite python scripts/seed_vol_buy_daily.py
Existing days in the file are kept; seeded days fill the gaps."""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NIFTY_TOKEN, VIX_TOKEN = 256265, 264969


async def main() -> None:
    from atlas_lite.config import load_settings
    from atlas_lite.kite_rest import KiteRest

    s = load_settings()
    k = KiteRest(s.api_key, s.access_token)
    to, frm = date.today(), date.today() - timedelta(days=30)
    nifty = await k.historical(NIFTY_TOKEN, "day", from_date=frm.isoformat(), to_date=to.isoformat())
    vix = await k.historical(VIX_TOKEN, "day", from_date=frm.isoformat(), to_date=to.isoformat())
    vclose = {str(r[0])[:10]: float(r[4]) for r in vix}
    path = ROOT / "data" / "vol_buy_daily.json"
    out = json.loads(path.read_text()) if path.is_file() else {}
    added = 0
    from datetime import datetime, timezone
    ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    last_ok = ist.date().isoformat() if ist.strftime("%H:%M") >= "15:35" else (ist.date() - timedelta(days=1)).isoformat()
    for r in nifty:
        d = str(r[0])[:10]
        if d > last_ok or d not in vclose or d in out:
            continue  # today only after the close (else the book writes it at 15:29-15:40)
        out[d] = {"o": float(r[1]), "h": float(r[2]), "l": float(r[3]), "c": float(r[4]), "vix_close": vclose[d]}
        added += 1
    out = dict(sorted(out.items())[-30:])
    path.write_text(json.dumps(out, indent=0))
    print(f"{path}: {len(out)} days ({min(out)} .. {max(out)}), {added} added")


if __name__ == "__main__":
    asyncio.run(main())
