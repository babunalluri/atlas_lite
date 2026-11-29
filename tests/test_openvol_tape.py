"""Opening option volume snapshots (read-only research tape, 29 Nov 2026)."""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from atlas_lite.feed_engine import OPENVOL_RANGE_PTS, OPENVOL_TIMES, FeedEngine
from atlas_lite.instruments import IndexOptionUniverse
from atlas_lite.recorder import (
    OPENVOL_NAME_RE,
    SheetRecorder,
    list_recording_files,
    maintain_recordings,
    openvol_day_path,
    safe_recording_path,
    write_day_archive,
)

IST = ZoneInfo("Asia/Kolkata")


def test_openvol_file_name_listing_archive_and_maintenance(tmp_path: Path) -> None:
    now = datetime(2026, 12, 1, 9, 30, tzinfo=IST)
    path = openvol_day_path(tmp_path, now=now)
    assert path.name == "openvol-2026-12-01.jsonl" and OPENVOL_NAME_RE.match(path.name)
    assert safe_recording_path(tmp_path, path.name) == path.resolve()
    path.write_text("{}\n", encoding="utf-8")
    old = tmp_path / "openvol-2026-11-30.jsonl"
    old.write_text("{}\n", encoding="utf-8")
    stats = maintain_recordings(tmp_path, now=now)
    assert path.is_file() and not (tmp_path / "openvol-2026-12-01.jsonl.gz").exists()  # today's file stays open
    assert stats["gzipped"] == 1 and (tmp_path / "openvol-2026-11-30.jsonl.gz").is_file()
    assert {r["name"] for r in list_recording_files(tmp_path)} >= {path.name, "openvol-2026-11-30.jsonl.gz"}
    (tmp_path / "2026-12-01_09-30.jsonl").write_text("{}\n", encoding="utf-8")
    import zipfile
    zp, _ = write_day_archive(tmp_path, "2026-12-01")
    try:
        assert path.name in zipfile.ZipFile(zp).namelist()
    finally:
        zp.unlink(missing_ok=True)


def test_append_openvol_writes_one_line_in_session(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ATLAS_LITE_RECORD", "1")
    rec = SheetRecorder(tmp_path)
    now = datetime(2026, 12, 1, 9, 30, 6, tzinfo=IST)
    asyncio.run(rec.append_openvol({"hm": "09:30", "strikes": {}}, now=now))
    asyncio.run(rec.append_openvol({"hm": "08:00"}, now=datetime(2026, 12, 1, 8, 0, tzinfo=IST)))  # outside session
    lines = openvol_day_path(tmp_path, now=now).read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["hm"] == "09:30"


def test_snapshot_collects_every_strike_in_range() -> None:
    u = IndexOptionUniverse(name="NIFTY", fut_symbol="NFO:NIFTY26DECFUT", fut_token=1, expiry=date(2026, 12, 1),
                            prefix="NIFTY26D01", exchange="NFO")
    seen: list[list[str]] = []

    class Rest:
        async def quote(self, symbols: list[str]) -> dict:
            seen.append(symbols)
            return {s: {"last_price": 100.0, "volume": 6500 if s.endswith("CE") else 13000, "oi": 1000,
                        "buy_quantity": 650, "sell_quantity": 1300} for s in symbols}

    nb = SimpleNamespace(universe=u, config=SimpleNamespace(symbol="NSE:NIFTY 50"))
    fake = SimpleNamespace(notebooks={"nifty": nb}, _spot=lambda _nb=None: 25612.0, rest=Rest())
    row = asyncio.run(FeedEngine._openvol_snapshot(fake, datetime(2026, 12, 1, 9, 30, 6, tzinfo=IST)))
    n_strikes = 2 * OPENVOL_RANGE_PTS // 50 + 1
    assert row and row["atm"] == 25600 and row["hm"] == "09:30" and row["expiry"] == "2026-12-01"
    assert len(row["strikes"]) == n_strikes and len(seen[0]) == 2 * n_strikes + 2
    assert row["strikes"]["25600"]["ce"] == [6500.0, 1000.0, 100.0, 650.0, 1300.0]
    assert row["strikes"]["25600"]["pe"][0] == 13000.0 and row["fut"][0] is not None
    assert "09:30" in OPENVOL_TIMES and OPENVOL_TIMES[0] == "09:20"
