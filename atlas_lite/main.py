"""Atlas Lite — FastAPI entrypoint (single-page NIFTY sheet).

Mutating agent endpoints honor optional ``ATLAS_LITE_API_TOKEN`` via header
``X-Atlas-Token`` or ``Authorization: Bearer``. When unset, local/dev stays open.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field

from atlas_lite.config import STREAM_INTERVAL_MS, load_settings
from atlas_lite.feed_engine import FeedEngine
from atlas_lite.frame_util import frame_revision
from atlas_lite.kite_rest import KiteRest
from atlas_lite.log_util import setup_logging
from atlas_lite.metrics import evaluate_sheet
from atlas_lite.notebook import notebook_list, parse_notebook
from atlas_lite.recorder import (
    list_recording_files,
    read_recording_day,
    read_recording_file,
    record_dir,
    record_enabled,
    safe_recording_path,
    write_day_archive,
)
from atlas_lite.ui_auth import (
    COOKIE_NAME,
    SESSION_TTL_S,
    issue_session,
    session_from_request,
    ui_auth_configured,
    ui_email,
    verify_login,
)

setup_logging()

STATIC_DIR = Path(__file__).resolve().parents[1] / "static"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_engine: FeedEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    settings = load_settings()
    rest = KiteRest(settings.api_key, settings.access_token)
    _engine = FeedEngine(
        rest=rest,
        data_dir=DATA_DIR,
        credentials_path=settings.credentials_path,
    )
    await _engine.start()
    yield
    if _engine:
        await _engine.stop()
    _engine = None


app = FastAPI(title="Atlas Lite", version="0.1.0", lifespan=lifespan)


def _agent_write_authorized(
    request: Request,
    *,
    x_atlas_token: str | None = None,
) -> None:
    """Require ATLAS_LITE_API_TOKEN when set; no-op when unset (local default).

    Token must arrive via ``X-Atlas-Token`` or ``Authorization: Bearer`` — never
    as a query string (access logs).
    """
    expected = os.environ.get("ATLAS_LITE_API_TOKEN", "").strip()
    if not expected:
        return
    got = (x_atlas_token or "").strip()
    if not got:
        auth = request.headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            got = auth[7:].strip()
    if not got or len(got) != len(expected) or not secrets.compare_digest(got, expected):
        raise HTTPException(status_code=401, detail="invalid_or_missing_token")


def _ui_session_required(request: Request) -> dict[str, Any]:
    """Require a valid UI login cookie (Live agent and other operator actions)."""
    sess = session_from_request(
        request.headers.get("cookie"),
        cookie_value=request.cookies.get(COOKIE_NAME),
    )
    if sess is None:
        raise HTTPException(status_code=401, detail="login_required")
    return sess


class LoginBody(BaseModel):
    email: str = Field(default="")
    password: str = Field(default="")


@app.get("/api/auth/session")
async def api_auth_session(request: Request) -> dict[str, Any]:
    sess = session_from_request(
        request.headers.get("cookie"),
        cookie_value=request.cookies.get(COOKIE_NAME),
    )
    return {
        "ok": True,
        "authenticated": sess is not None,
        "email": (sess or {}).get("email") if sess is not None else None,
        "auth_configured": ui_auth_configured(),
    }


@app.post("/api/auth/login")
async def api_auth_login(body: LoginBody, response: Response) -> dict[str, Any]:
    if not ui_auth_configured():
        raise HTTPException(status_code=503, detail="ui_auth_not_configured")
    if not verify_login(body.email, body.password):
        raise HTTPException(status_code=401, detail="invalid_credentials")
    token = issue_session(body.email)
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_S,
        httponly=True,
        samesite="strict",
        path="/",
    )
    return {"ok": True, "email": ui_email(), "authenticated": True}


@app.post("/api/auth/logout")
async def api_auth_logout(response: Response) -> dict[str, Any]:
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"ok": True, "authenticated": False}


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/pred30.js")
async def pred30_js() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "pred30.js",
        media_type="text/javascript",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/orderflow.js")
async def orderflow_js() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "orderflow.js",
        media_type="text/javascript",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/levels.js")
async def levels_js() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "levels.js",
        media_type="text/javascript",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/health")
async def health() -> JSONResponse:
    if _engine is None:
        return JSONResponse(
            {"ok": False, "error": "engine not started"},
            status_code=503,
        )
    body = _engine.health_status()
    if not body.get("ok"):
        return JSONResponse(body, status_code=503)
    return JSONResponse(body)


@app.get("/api/notebooks")
async def api_notebooks() -> dict[str, Any]:
    """Available notebook underlyings (NIFTY / SENSEX). No global active switch."""
    return {"ok": True, "default": "nifty", "available": notebook_list()}


@app.get("/stream")
async def stream(
    nb: str = Query(default="nifty", description="Notebook: nifty | sensex"),
) -> StreamingResponse:
    notebook = parse_notebook(nb)

    async def event_gen():
        last_revision: tuple[Any, ...] | None = None
        interval = STREAM_INTERVAL_MS / 1000.0
        while True:
            if _engine is None:
                payload = {"ok": False, "error": "engine not started"}
                yield f"data: {json.dumps(payload)}\n\n"
                await asyncio.sleep(1.0)
                continue
            frame = _engine.build_frame(notebook)
            frame["evaluation"] = evaluate_sheet(frame.get("feed") or {})
            rev = frame_revision(frame)
            if rev != last_revision:
                last_revision = rev
                yield f"data: {json.dumps(frame, default=str)}\n\n"
            else:
                yield ": keepalive\n\n"
            seen_seq = _engine.book.tick_seq
            await _engine.book.wait_for_update(seen_seq, interval)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/chain")
async def api_option_chain(
    wings: int = Query(default=0, ge=0, le=50),
    extras: int = Query(default=0, ge=0, le=1),
    nb: str = Query(default="nifty", description="Notebook: nifty | sensex"),
) -> dict[str, Any]:
    """Live option chain (Kite WS). wings=0 returns full listed chain.

    extras=1 shows Vol/Bid/Ask/IV/greeks and refreshes REST greeks for ATM±wings.
    """
    if _engine is None:
        raise HTTPException(status_code=503, detail="engine not started")
    wing_strikes = None if wings == 0 else wings
    show_extras = extras == 1
    notebook = parse_notebook(nb)
    if show_extras:
        try:
            await _engine.ensure_chain_greeks(notebook)
        except Exception:  # noqa: BLE001
            pass
    return _engine.build_option_chain(
        notebook,
        wing_strikes=wing_strikes,
        extras=show_extras,
    )


@app.get("/api/paper")
async def api_paper() -> dict[str, Any]:
    """Paper books (iron fly + optional VWAP long). Never sends live orders."""
    if _engine is None:
        raise HTTPException(status_code=503, detail="engine not started")
    return _engine.paper_snapshot()


_DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _arb_latest_day() -> str | None:
    """Latest day with any gap-watcher file, shared by /api/arb and /api/arb/trades."""
    arb = DATA_DIR / "arb"
    names = [*arb.glob("summary-*.json"), *arb.glob("live-*.json"), *arb.glob("paper-*.jsonl")]
    return _latest_report_day(names)


def _latest_report_day(names: list[Path]) -> str | None:
    """Latest YYYY-MM-DD among report files named <kind>-<day>. Other names that share a prefix
    (live-state-2026-11-05.json, live-open-...) are skipped: 'state-...' sorts after every date."""
    days = (p.stem.split("-", 1)[1] for p in names)
    return max((d for d in days if _DAY_RE.fullmatch(d)), default=None)


@app.get("/api/arb")
async def api_arb() -> dict[str, Any]:
    """NSE vs BSE gap watcher report (scripts/nse_bse_gap_watch.py; read-only, paper only).

    The latest day: its final summary when written, else the live snapshot.
    """

    def latest() -> dict[str, Any]:
        arb = DATA_DIR / "arb"
        day = _arb_latest_day()
        if day is None:
            return {"ok": True, "available": False}
        for path in (arb / f"summary-{day}.json", arb / f"live-{day}.json"):  # final first; live if unreadable
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            return {"ok": True, "available": True, **report}
        return {"ok": True, "available": False, "day": day}

    return await asyncio.to_thread(latest)


def _latest_watcher_report(folder: str, log_prefix: str) -> dict[str, Any]:
    """A watcher's latest day: its final summary when written, else the live snapshot."""
    root = DATA_DIR / folder
    names = [*root.glob("summary-*.json"), *root.glob("live-*.json"), *root.glob(f"{log_prefix}-*.jsonl")]
    day = _latest_report_day(names)
    if day is None:
        return {"ok": True, "available": False}
    for path in (root / f"summary-{day}.json", root / f"live-{day}.json"):  # final first; live if unreadable
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        return {"ok": True, "available": True, **report}
    return {"ok": True, "available": False, "day": day}


@app.get("/api/pob")
async def api_pob() -> dict[str, Any]:
    """Pre-open cash–futures dislocation report (hosted by cf-watch; paper only)."""
    return await asyncio.to_thread(_latest_watcher_report, "pob", "pob")


@app.get("/api/cf")
async def api_cf() -> dict[str, Any]:
    """Cash–futures spread watcher report (scripts/cash_futures_watch.py; paper only)."""
    return await asyncio.to_thread(_latest_watcher_report, "cf", "cf")


@app.get("/api/arb/trades")
async def api_arb_trades(
    latency_ms: int = Query(default=300, description="simulated order delay: 100, 300 or 600"),
    limit: int = Query(default=300, ge=1, le=2000),
    day: Optional[str] = Query(default=None, description="YYYY-MM-DD; default: the same day /api/arb shows"),
    track: Optional[float] = Query(default=None, description="₹ threshold track; default: the main (₹500) track"),
    confirmed: bool = Query(default=False, description="attempts fired once the crossing was seen twice"),
) -> dict[str, Any]:
    """The gap watcher's paper trades for one day, newest first (paper only, no orders)."""

    def read() -> dict[str, Any]:
        want = day or _arb_latest_day()
        path = DATA_DIR / "arb" / f"paper-{want}.jsonl"
        if not want or len(want) != 10 or not path.is_file():
            return {"ok": True, "day": want, "latency_ms": latency_ms, "track": track, "confirmed": confirmed,
                    "count": 0, "shown": 0, "net": 0.0, "trades": []}
        rows: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("latency_ms") == latency_ms \
                    and bool(row.get("confirmed")) == confirmed:
                rows.append(row)
        # The main track is the day's min_net (from its summary or live report), else ₹500. Rows written
        # before research tracks existed carry no track: they belong to the main track.
        main_track = 500.0
        for name in (f"summary-{want}.json", f"live-{want}.json"):
            try:
                main_track = float(json.loads((DATA_DIR / "arb" / name).read_text(encoding="utf-8"))["min_net"])
                break
            except (OSError, ValueError, KeyError, TypeError):
                continue
        tracks = sorted({float(r["track"]) if r.get("track") is not None else main_track for r in rows})
        want_track = float(track) if track is not None else main_track
        rows = [r for r in rows if (float(r["track"]) if r.get("track") is not None else main_track) == want_track]
        rows.sort(key=lambda r: str(r.get("seen") or ""), reverse=True)
        return {"ok": True, "day": want, "latency_ms": latency_ms, "track": want_track, "tracks": tracks,
                "confirmed": confirmed,
                "count": len(rows), "shown": min(len(rows), limit),
                "net": round(sum(float(r.get("net") or 0) for r in rows), 2),
                "trades": rows[:limit]}

    return await asyncio.to_thread(read)


@app.get("/api/paper/marks")
async def api_paper_marks(nb: str = Query(default="nifty")) -> dict[str, Any]:
    """Open paper option legs and today's paper trades for one index (option chain tags, chart markers)."""
    if _engine is None:
        raise HTTPException(status_code=503, detail="engine not started")
    return await asyncio.to_thread(_engine.paper_marks, nb)


@app.get("/api/paper/trades")
async def api_paper_trades(
    limit: int = Query(default=200, ge=1, le=1000),
    day: Optional[str] = Query(default=None, description="IST day YYYY-MM-DD; omit for all"),
    book: Optional[str] = Query(default=None, description="Strategy / book name; omit for all"),
    retired: bool = Query(default=False, description="Include retired books' ledgers"),
) -> dict[str, Any]:
    """Paper fills across books (open/close). Latest first. Never live orders."""
    if _engine is None:
        raise HTTPException(status_code=503, detail="engine not started")
    return await asyncio.to_thread(
        _engine.list_paper_trades, limit=limit, day=day, book=book, hide_retired=not retired
    )


@app.post("/api/paper/short_ic/flatten")
async def api_paper_short_ic_flatten(
    request: Request,
    x_atlas_token: Optional[str] = Header(default=None, alias="X-Atlas-Token"),
) -> dict[str, Any]:
    """Manual flatten of the short iron condor at live quotes; no new opens today."""
    _agent_write_authorized(request, x_atlas_token=x_atlas_token)
    if _engine is None:
        raise HTTPException(status_code=503, detail="engine not started")
    # On the event loop, like the book's own loop, so the two never interleave.
    out = _engine.flatten_short_ic()
    if not out.get("ok"):
        raise HTTPException(status_code=400, detail=out.get("error") or "flatten_failed")
    return out


@app.post("/api/paper/ai_agent/approve")
async def api_paper_ai_agent_approve(
    request: Request,
    x_atlas_token: Optional[str] = Header(default=None, alias="X-Atlas-Token"),
) -> dict[str, Any]:
    """Accept the current promoted AI-agent model so paper opens (not only shadow) run."""
    _agent_write_authorized(request, x_atlas_token=x_atlas_token)
    if _engine is None:
        raise HTTPException(status_code=503, detail="engine not started")
    out = await asyncio.to_thread(_engine.approve_ai_agent)
    if not out.get("ok"):
        raise HTTPException(status_code=400, detail=out.get("error") or "approve_failed")
    return out


@app.get("/api/agent")
async def api_agent_status() -> dict[str, Any]:
    """Agent status, gates, last decision, and live-orders flag."""
    if _engine is None:
        raise HTTPException(status_code=503, detail="engine not started")
    return _engine.agent_status()


@app.post("/api/agent/advise")
async def api_agent_advise(
    request: Request,
    dry_run: bool = Query(default=False, description="If true, do not apply gates/intents"),
    force: bool = Query(
        default=False,
        description="If true, call LLM even when sparse gate would skip",
    ),
    x_atlas_token: Optional[str] = Header(default=None, alias="X-Atlas-Token"),
) -> dict[str, Any]:
    """Run one advise cycle (scorecard or LLM). Live fills only if the live flag is on."""
    _agent_write_authorized(request, x_atlas_token=x_atlas_token)
    if _engine is None:
        raise HTTPException(status_code=503, detail="engine not started")
    return await asyncio.to_thread(_engine.agent_advise, dry_run=dry_run, force=force)


@app.post("/api/agent/gates")
async def api_agent_gates(
    request: Request,
    book: str = Query(...),
    mode: str = Query(..., description="allow | pause | skip_entries"),
    until: Optional[str] = Query(default=None),
    reason: Optional[str] = Query(default=None),
    x_atlas_token: Optional[str] = Header(default=None, alias="X-Atlas-Token"),
) -> dict[str, Any]:
    """Manual gate override (wins over agent until cleared/expired)."""
    _agent_write_authorized(request, x_atlas_token=x_atlas_token)
    if _engine is None:
        raise HTTPException(status_code=503, detail="engine not started")
    try:
        row = _engine.set_agent_gate(
            book, mode, until=until, reason=reason, source="manual"
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "gate": row}


@app.post("/api/agent/live")
async def api_agent_live(
    request: Request,
    enabled: bool = Query(..., description="true = real Kite orders for agent_paper"),
) -> dict[str, Any]:
    """Toggle live Kite orders. Sign-in required to enable; disable is always allowed."""
    if enabled:
        _ui_session_required(request)
    if _engine is None:
        raise HTTPException(status_code=503, detail="engine not started")
    try:
        live = await asyncio.to_thread(_engine.set_agent_live, enabled)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "live": live}


def _arb_live_flag():
    from atlas_lite.arb_live import LIVE_FLAG_NAME, ArbLiveFlag

    return ArbLiveFlag(DATA_DIR / LIVE_FLAG_NAME)


@app.get("/api/arb/live")
async def api_arb_live_get() -> dict[str, Any]:
    """Arb live gate + today's day-stop state (file under data/)."""

    def read() -> dict[str, Any]:
        from atlas_lite.arb_live import ArbLiveDayState, day_loss_stop_rs

        flag = _arb_live_flag().snapshot()
        day = _arb_latest_day() or datetime_today()
        state_path = DATA_DIR / "arb" / f"live-state-{day}.json"
        state = ArbLiveDayState(state_path, day=day, stop_rs=day_loss_stop_rs()).snapshot()
        return {"ok": True, "live": flag, "day_state": state}

    return await asyncio.to_thread(read)


@app.post("/api/arb/live")
async def api_arb_live_set(
    request: Request,
    enabled: bool = Query(..., description="true = real Kite IOC orders for NSE–BSE arb"),
) -> dict[str, Any]:
    """Toggle arb live orders. Sign-in required to enable; disable always allowed."""
    if enabled:
        _ui_session_required(request)

    def write() -> dict[str, Any]:
        return _arb_live_flag().set_enabled(enabled, source="api")

    try:
        live = await asyncio.to_thread(write)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "live": live}


def datetime_today() -> str:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    return datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d")


def _straddle_live_flag():
    from atlas_lite.day_live_flag import DayLiveFlag
    from atlas_lite.paper_long_straddle import LIVE_ENV, LIVE_FLAG_NAME

    return DayLiveFlag(DATA_DIR / LIVE_FLAG_NAME, LIVE_ENV)


@app.get("/api/straddle/live")
async def api_straddle_live_get() -> dict[str, Any]:
    """Long-straddle live switch: allowed on this host, and enabled for today."""
    return {"ok": True, "live": await asyncio.to_thread(lambda: _straddle_live_flag().snapshot())}


@app.post("/api/straddle/live")
async def api_straddle_live_set(
    request: Request,
    enabled: bool = Query(..., description="true = real Kite orders for today's long straddle"),
) -> dict[str, Any]:
    """Toggle long-straddle live orders for today. Sign-in required to enable; disable always allowed."""
    if enabled:
        _ui_session_required(request)
    try:
        live = await asyncio.to_thread(lambda: _straddle_live_flag().set_enabled(enabled, source="ui"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "live": live}


def _llm_buyer_live_flag():
    from atlas_lite.day_live_flag import DayLiveFlag
    from atlas_lite.llm_buyer import LIVE_ENV, LIVE_FLAG_NAME

    return DayLiveFlag(DATA_DIR / LIVE_FLAG_NAME, LIVE_ENV)


def _llm_buyer_paper_flag():
    from atlas_lite.day_live_flag import OnOffFlag
    from atlas_lite.llm_buyer import PAPER_FLAG_NAME

    return OnOffFlag(DATA_DIR / PAPER_FLAG_NAME)


@app.get("/api/llm_buyer/paper")
async def api_llm_buyer_paper_get() -> dict[str, Any]:
    """LLM option buyer "Paper" box: on = LLM decisions every minute and paper trades; off = no LLM calls."""
    return {"ok": True, "paper": await asyncio.to_thread(lambda: _llm_buyer_paper_flag().snapshot())}


@app.post("/api/llm_buyer/paper")
async def api_llm_buyer_paper_set(
    request: Request,
    enabled: bool = Query(..., description="true = the LLM buyer runs (paper); false = no LLM calls, no trades"),
) -> dict[str, Any]:
    """Turn the LLM buyer on (sign-in required: it spends LLM credit) or off (always allowed; also turns live off,
    and the book closes whatever is open)."""
    if enabled:
        _ui_session_required(request)

    def _set() -> dict[str, Any]:
        paper = _llm_buyer_paper_flag().set_enabled(enabled, source="ui")
        if not enabled:
            _llm_buyer_live_flag().set_enabled(False, source="paper_off")
        return paper

    paper = await asyncio.to_thread(_set)
    return {"ok": True, "paper": paper, "live": await asyncio.to_thread(lambda: _llm_buyer_live_flag().snapshot())}


def _llm_buy_v2_paper_flag():
    from atlas_lite.day_live_flag import OnOffFlag
    from atlas_lite.paper_llm_buy_v2 import PAPER_FLAG_NAME

    return OnOffFlag(DATA_DIR / PAPER_FLAG_NAME)


@app.get("/api/llm_buy_v2/paper")
async def api_llm_buy_v2_paper_get() -> dict[str, Any]:
    """LLM Buy V2 on/off switch: on = asks the LLM and paper trades; off = no LLM calls, no trades."""
    return {"ok": True, "paper": await asyncio.to_thread(lambda: _llm_buy_v2_paper_flag().snapshot())}


@app.post("/api/llm_buy_v2/paper")
async def api_llm_buy_v2_paper_set(
    request: Request,
    enabled: bool = Query(..., description="true = LLM Buy V2 runs (paper only); false = no LLM calls, no trades"),
) -> dict[str, Any]:
    """Turn LLM Buy V2 on (sign-in required: it spends LLM credit) or off (always allowed; an open paper trade is
    sold by the book within seconds). Paper only: this book never sends orders."""
    if enabled:
        _ui_session_required(request)
    paper = await asyncio.to_thread(lambda: _llm_buy_v2_paper_flag().set_enabled(enabled, source="ui"))
    return {"ok": True, "paper": paper}


def _llm_buy_v3_paper_flag():
    from atlas_lite.day_live_flag import OnOffFlag
    from atlas_lite.paper_llm_buy_v3 import PAPER_FLAG_NAME

    return OnOffFlag(DATA_DIR / PAPER_FLAG_NAME)


@app.get("/api/llm_buy_v3/paper")
async def api_llm_buy_v3_paper_get() -> dict[str, Any]:
    """LLM Buy V3 on/off switch: on = asks Gemini and paper trades; off = no LLM calls, no trades."""
    return {"ok": True, "paper": await asyncio.to_thread(lambda: _llm_buy_v3_paper_flag().snapshot())}


@app.post("/api/llm_buy_v3/paper")
async def api_llm_buy_v3_paper_set(
    request: Request,
    enabled: bool = Query(..., description="true = LLM Buy V3 runs (paper only); false = no LLM calls, no trades"),
) -> dict[str, Any]:
    """Turn LLM Buy V3 on (sign-in required: it spends LLM credit) or off (always allowed; an open paper trade is
    sold by the book within seconds). Paper only: this book never sends orders."""
    if enabled:
        _ui_session_required(request)
    paper = await asyncio.to_thread(lambda: _llm_buy_v3_paper_flag().set_enabled(enabled, source="ui"))
    return {"ok": True, "paper": paper}


@app.get("/api/llm_buyer/live")
async def api_llm_buyer_live_get() -> dict[str, Any]:
    """LLM option buyer live switch: allowed on this host, and enabled for today."""
    return {"ok": True, "live": await asyncio.to_thread(lambda: _llm_buyer_live_flag().snapshot())}


@app.post("/api/llm_buyer/live")
async def api_llm_buyer_live_set(
    request: Request,
    enabled: bool = Query(..., description="true = real Kite orders for today's LLM option buyer"),
) -> dict[str, Any]:
    """Toggle LLM-buyer live orders for today. Sign-in required to enable; disable always allowed. Live needs the
    "Paper" box on (the book runs only while it is on)."""
    if enabled:
        _ui_session_required(request)
        if not await asyncio.to_thread(lambda: _llm_buyer_paper_flag().is_enabled()):
            raise HTTPException(status_code=400, detail="paper_off: turn the LLM buyer's Paper box on first")
    try:
        live = await asyncio.to_thread(lambda: _llm_buyer_live_flag().set_enabled(enabled, source="ui"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "live": live}


@app.get("/api/agent/macro")
async def api_agent_macro() -> dict[str, Any]:
    """Timestamped macro/sentiment snapshot used by the agent."""
    from atlas_lite.macro_sentiment import fetch_macro_snapshot

    return await asyncio.to_thread(fetch_macro_snapshot)


@app.get("/api/candles")
async def api_candles(
    limit: int = Query(default=800, ge=50, le=2000),
    since: Optional[int] = Query(
        default=None,
        ge=0,
        description="Unix seconds of last bar; returns bars with time >= since",
    ),
    nb: str = Query(default="nifty", description="Notebook: nifty | sensex"),
) -> dict[str, Any]:
    """Index 1m candles from Kite (NIFTY or SENSEX)."""
    if _engine is None:
        raise HTTPException(status_code=503, detail="engine not started")
    return _engine.candles(parse_notebook(nb), limit=limit, since=since)


@app.get("/api/recordings")
async def api_recordings_list() -> dict[str, Any]:
    files = await asyncio.to_thread(list_recording_files, record_dir(DATA_DIR))
    return {"ok": True, "enabled": record_enabled(), "files": files}


@app.get("/api/recordings/archive/{day}")
async def api_recordings_archive(day: str) -> FileResponse:
    """Zip all JSONL slots for an IST day (YYYY-MM-DD)."""
    try:
        zip_path, filename = await asyncio.to_thread(
            write_day_archive,
            record_dir(DATA_DIR),
            day,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=filename,
        background=BackgroundTask(_unlink_quiet, zip_path),
    )


@app.get("/api/recordings/{name}/download")
async def api_recordings_download(name: str) -> FileResponse:
    try:
        path = safe_recording_path(record_dir(DATA_DIR), name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"recording not found: {name}")
    media = "application/gzip" if name.endswith(".gz") else "application/x-ndjson"
    return FileResponse(
        path,
        media_type=media,
        filename=name,
    )


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


@app.get("/api/recordings/day/{day}")
async def api_recordings_day(
    day: str,
    limit: int = Query(default=1000, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
    entry: str = Query(default="all"),
    gates: str = Query(default="all"),
    failing: str = Query(default=""),
) -> dict[str, Any]:
    """Filter every 30-minute slot on an IST day (YYYY-MM-DD)."""
    try:
        payload = await asyncio.to_thread(
            read_recording_day,
            record_dir(DATA_DIR),
            day,
            limit=limit,
            offset=offset,
            entry=entry,
            gates=gates,
            failing=failing,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"no recordings for {day}") from exc
    return {"ok": True, **payload}


@app.get("/api/recordings/{name}")
async def api_recordings_read(
    name: str,
    limit: int = Query(default=1000, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
    entry: str = Query(default="all"),
    gates: str = Query(default="all"),
    failing: str = Query(default=""),
) -> dict[str, Any]:
    try:
        payload = await asyncio.to_thread(
            read_recording_file,
            record_dir(DATA_DIR),
            name,
            limit=limit,
            offset=offset,
            entry=entry,
            gates=gates,
            failing=failing,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"recording not found: {name}") from exc
    return {"ok": True, **payload}
