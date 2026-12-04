"""Build dual-notebook (NIFTY + SENSEX) sheet feed from Kite WS ticks.

Both notebooks stay warm; per-client selection via nb= argument to build_frame,
build_feed, candles, build_option_chain. Paper trading stays NIFTY-only.
"""

from __future__ import annotations

import asyncio
import threading
import json
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from atlas_lite.config import STREAM_INTERVAL_MS, read_kite_credentials, read_llm_credentials
from atlas_lite.frame_util import frame_revision
from atlas_lite.strategy_hint import suggest_strategy
from atlas_lite.agent_gates import AgentGateStore
from atlas_lite.agent_live import AgentLiveFlag, LIVE_FLAG_NAME
from atlas_lite.agent_policy import ADX_RANGE, ADX_TREND, apply_book_policy
from atlas_lite.agent_advisor import AgentAdvisor, agent_enabled
from atlas_lite.expiry_dry_run import (
    DRY_RUN_BOOKS,
    LEDGER_NAME as EXPIRY_DRY_RUN_LEDGER,
    ExpiryDryRun,
    expiry_dry_run_enabled,
)
from atlas_lite.kite_orders import KiteOrderClient
import atlas_lite.llm_buyer as llm_buyer_mod
from atlas_lite.llm_buyer import (
    DAY_LOSS_LIMIT as LLM_BUYER_DAY_LOSS,
    EXIT_AT as LLM_BUYER_EXIT_AT,
    LAST_ENTRY as LLM_BUYER_LAST_ENTRY,
    LEDGER_NAME as LLM_BUYER_LEDGER,
    LIVE_ENV as LLM_BUYER_LIVE_ENV,
    LIVE_FLAG_NAME as LLM_BUYER_LIVE_FLAG,
    PAPER_FLAG_NAME as LLM_BUYER_PAPER_FLAG,
    LlmBuyer,
    LlmDecider,
    paper_llm_buyer_enabled,
    prev_day_ohlc,
)

LLM_BUYER_HUNG_S = 90.0  # last resort: the call itself ends by its 25 s deadline (llm_buyer.post_with_deadline);
# past this the answer is ignored and the next minute asks again (a worker thread can't be cancelled, only ignored)
from atlas_lite.paper_agent import (
    STRATEGY as AGENT_STRATEGY,
    DEFAULT_LOT_SIZE as AGENT_LOT,
    PaperAgent,
    paper_agent_enabled,
)
from atlas_lite.ai_agent_learn import learn_due, read_learn_day, run_daily_learn
from atlas_lite.paper_ai_agent import (
    STRATEGY as AI_AGENT_STRATEGY,
    DEFAULT_LOT_SIZE as AI_AGENT_LOT,
    PaperAiAgent,
    paper_ai_agent_enabled,
)
from atlas_lite.gamma_regime import GammaOi, previous_trading_day
from atlas_lite.paper_long_straddle import (
    LEDGER_NAME as LONG_STRADDLE_LEDGER,
    LIVE_ENV as LONG_STRADDLE_LIVE_ENV,
    LIVE_FLAG_NAME as LONG_STRADDLE_LIVE_FLAG,
    STRATEGY as LONG_STRADDLE_STRATEGY,
    TP20_LEDGER_NAME as LONG_STRADDLE_TP20_LEDGER,
    TP20_STRATEGY as LONG_STRADDLE_TP20_STRATEGY,
    TP20_TAKE_PROFIT as LONG_STRADDLE_TP20_TP,
    VARIANTS as LONG_STRADDLE_VARIANTS,
    paper_long_straddle_tp20_enabled,
    paper_long_straddle_variant_enabled,
    PaperLongStraddle,
    paper_long_straddle_enabled,
)
from atlas_lite.paper_scalper_v3 import (
    LEDGER_NAME as SCALPER_V3_LEDGER,
    STRATEGY as SCALPER_V3_STRATEGY,
    VARIANTS as SCALPER_V3_VARIANTS,
    PaperScalperV3,
    paper_scalper_v3_enabled,
    paper_scalper_v3_variant_enabled,
)
from atlas_lite.risk_manager import RiskManager
from atlas_lite.paper_weekly_sell import (
    BOOKS as WEEKLY_SELL_BOOKS,
    SESSIONS as WEEKLY_SELL_SESSIONS,
    PaperWeeklySell,
    paper_weekly_sell_enabled,
)
from atlas_lite.paper_expiry_sell import (
    BOOKS as EXPIRY_SELL_BOOKS,
    PaperDailySell,
    PaperExpirySell,
    paper_expiry_sell_enabled,
)
from atlas_lite.paper_g2t10 import PaperG2T10  # retired 25 Nov 2026; the type stays for the dead-safe paths
from atlas_lite.paper_model_vote import LEDGER_NAME as MODEL_VOTE_LEDGER, PaperModelVote, paper_model_vote_enabled
from atlas_lite.paper_model_vote import (
    AGGR_CONF_CUT as MODEL_VOTE_AGGR_CUT,
    AGGR_FLAT_AFTER_TRAIL as MODEL_VOTE_AGGR_FLAT_AFTER_TRAIL,
    AGGR_LEDGER_NAME as MODEL_VOTE_AGGR_LEDGER,
    AGGR_NAME as MODEL_VOTE_AGGR_NAME,
    AGGR_STRATEGY as MODEL_VOTE_AGGR_STRATEGY,
    paper_model_vote_aggr_enabled,
)
from atlas_lite.paper_darvas_st import (
    LEDGER_NAME as DARVAS_ST_LEDGER,
    NAME as DARVAS_ST_NAME,
    PaperDarvasST,
    paper_darvas_st_enabled,
)
from atlas_lite.paper_vol_buy import (
    LEDGER_NAME as VOL_BUY_LEDGER,
    NAME as VOL_BUY_NAME,
    PaperVolBuy,
    paper_vol_buy_enabled,
)
from atlas_lite.paper_size_colour import (
    LEDGER_NAME as SIZE_COLOUR_LEDGER,
    NAME as SIZE_COLOUR_NAME,
    PaperSizeColour,
    paper_size_colour_enabled,
)
from atlas_lite.paper_supertrend_1m import (
    LEDGER_NAME as SUPERTREND_1M_LEDGER,
    NAME as SUPERTREND_1M_NAME,
    PaperSupertrend1m,
    paper_supertrend_1m_enabled,
)
from atlas_lite.paper_us_fade import LEDGER_NAME as US_FADE_LEDGER, PaperUsFade, paper_us_fade_enabled
from atlas_lite.paper_chain_scalp import (
    LEDGER_NAME as CHAIN_SCALP_LEDGER,
    PaperChainScalp,
    paper_chain_scalp_enabled,
)
from atlas_lite.paper_stretch import (
    LEDGER_NAME as STRETCH_LEDGER,
    LEDGER_NAME_060 as STRETCH_060_LEDGER,
    PaperStretch,
    PaperStretch060,
    paper_stretch_060_enabled,
    paper_stretch_enabled,
)
from atlas_lite.paper_llm_buy_v2 import (
    LEDGER_NAME as LLM_BUY_V2_LEDGER,
    PAPER_FLAG_NAME as LLM_BUY_V2_PAPER_FLAG,
    PaperLlmBuyV2,
    V2Decider,
    paper_llm_buy_v2_enabled,
)
from atlas_lite.paper_llm_buy_v3 import (
    LEDGER_NAME as LLM_BUY_V3_LEDGER,
    NAME as LLM_BUY_V3_NAME,
    PAPER_FLAG_NAME as LLM_BUY_V3_PAPER_FLAG,
    PaperLlmBuyV3,
    V3Decider,
    paper_llm_buy_v3_enabled,
)
from atlas_lite.paper_factor import (
    LEDGER_NAME as FACTOR_LEDGER,
    STRATEGY as FACTOR_STRATEGY,
    PaperFactor,
    paper_factor_enabled,
)
from atlas_lite.notebook import NotebookConfig, get_notebook, NOTEBOOK_IDS, parse_notebook
from atlas_lite.notebook_runtime import NotebookRuntime, NotebookSession
from atlas_lite.instruments import (
    AtmLegs,
    IndexOptionUniverse,
    NiftyUniverse,
    build_symbol_token_index,
    full_chain_symbols,
    lookup_token,
    nifty_option_lot_size,
    option_lot_size,
    parse_fo_csv,
    parse_next_option_universe,
    resolve_atm_legs,
    round_atm_strike,
    resolve_header_watch,
    token_map_for_symbols,
)
from atlas_lite.kite_rest import KiteRest, normalize_quote_map

OPENVOL_TIMES = ("09:20", "09:25", "09:30", "09:45", "10:00", "10:30")  # opening option volume snapshots (read-only)
OPENVOL_RANGE_PTS = 1000
from atlas_lite.kite_ws import KiteTicker, QuoteBook
from atlas_lite.log_util import get_logger, log_feed_snapshot
from atlas_lite.metrics import (
    atm_greeks_iv,
    pick_float,
    chain_accumulated_totals,
    chain_pcr_max_pain,
    compute_adx,
    compute_atr,
    evaluate_sheet,
    iv_pct_of_day_low,
    oi_pct_of_day_high,
    option_chain_rows,
    quote_change_pct,
    quote_change_from_open_pct,
    quote_change_pts,
    quote_ask,
    quote_bid,
    quote_ltp,
    quote_oi,
    quote_oi_day_high,
    quote_session_open,
    session_open_baseline,
    quote_volume,
    resolve_atm_iv,
    atm_ref_price,
    option_carry_from_fut,
    top_of_book,
    update_oi_day_high,
)
from atlas_lite.iv_history import (
    IVP_HISTORY_FILE,
    IVP_MIN_SAMPLES,
    compute_ivp,
    ensure_iv_history,
    iv_change_n_days,
    iv_sample_count,
    ivp_history_stats,
    ivp_sample_values,
    load_iv_history,
    needs_iv_history_rebuild,
    prune_weekend_iv_samples,
    record_eod_atm_iv_if_due,
)
from atlas_lite.agent_structure import build_structure_expert
from atlas_lite.minute_bars import (
    MinuteBarBuilder,
    bars_from_kite_candles,
    in_adx_seed_window,
    kite_adx_window_start,
    load_bars,
    ohlc_from_bar_dicts,
    save_bars,
)
from atlas_lite.recorder import (
    SheetRecorder,
    is_record_session,
    maintain_recordings,
    record_dir,
    record_enabled,
)
from atlas_lite.paper_straddle import (
    FLY_WING_PTS,
    PaperStraddle,
    evaluate_paper_regime,
    in_paper_entry_window,
    iron_fly_strikes,
    paper_enabled,
)
from atlas_lite.paper_vwap_long import STRATEGY as VWAP_STRATEGY
from atlas_lite.paper_vwap_long import PaperVwapLong, paper_vwap_enabled
from atlas_lite.paper_short_straddle import STRATEGY as SHORT_STR_STRATEGY
from atlas_lite.paper_short_straddle import (
    DEFAULT_LOT_SIZE as SHORT_STR_LOT,
    PaperShortStraddle,
    paper_short_str_enabled,
)
from atlas_lite.paper_skew_fade import STRATEGY as SKEW_FADE_STRATEGY
from atlas_lite.paper_skew_fade import (
    DEFAULT_LOT_SIZE as SKEW_FADE_LOT,
    PaperSkewFade,
    paper_skew_fade_enabled,
)
from atlas_lite.paper_long_iron_condor import STRATEGY as LONG_IC_STRATEGY
from atlas_lite.paper_long_iron_condor import (
    DEFAULT_LOT_SIZE as LONG_IC_LOT,
    PaperLongIronCondor,
    long_iron_condor_strikes,
    paper_long_ic_enabled,
)
from atlas_lite.paper_theta_cliff import STRATEGY as THETA_CLIFF_STRATEGY
from atlas_lite.paper_theta_cliff import (
    DEFAULT_LOT_SIZE as THETA_CLIFF_LOT,
    VIX_PREV_FILE,
    PaperThetaCliff,
    load_vix_prev,
    paper_theta_cliff_enabled,
    save_vix_prev,
)
from atlas_lite.paper_short_iron_condor import STRATEGY as SHORT_IC_STRATEGY
from atlas_lite.paper_short_iron_condor import (
    DEFAULT_LOT_SIZE as SHORT_IC_LOT,
    PaperShortIronCondor,
    paper_short_ic_enabled,
)
from atlas_lite.paper_impulse_fade import STRATEGY as IMPULSE_FADE_STRATEGY
from atlas_lite.paper_impulse_fade import (
    DEFAULT_LOT_SIZE as IMPULSE_FADE_LOT,
    PaperImpulseFade,
    last_session_bar_minute,
    paper_impulse_fade_enabled,
    session_spot_closes,
)
from atlas_lite.paper_combo import STRATEGY as COMBO_STRATEGY
from atlas_lite.paper_combo import (
    DEFAULT_LOT_SIZE as COMBO_LOT,
    PaperCombo,
    paper_combo_enabled,
)
from atlas_lite.paper_ict import STRATEGY as ICT_STRATEGY
from atlas_lite.paper_ict import (
    DEFAULT_LOT_SIZE as ICT_LOT,
    PaperICT,
    paper_ict_enabled,
)
from atlas_lite.specs import (
    HEADER_WATCHLIST,
    INDEX_SYMBOLS,
    NIFTY_SYMBOL,
    SENSEX_SYMBOL,
    SHEET_SPECS,
    VIX_SYMBOLS,
)

IST = ZoneInfo("Asia/Kolkata")


def _num(v: Any) -> float | None:
    """A ledger number as float, or None."""
    try:
        return None if v is None else round(float(v), 2)
    except (TypeError, ValueError):
        return None


# Short labels for the chain tags and chart markers (paper books that hold options).
MARK_LABELS: dict[str, str] = {
    "llm_buyer": "LLM", "g2t10": "G2T10", "model_vote": "Vote", "model_vote_aggr": "Vote+", "darvas_st": "Darvas+ST", "supertrend_1m": "ST 1m", "size_colour": "Size+colour", "vol_buy": "Vol-buy", "us_fade": "US-fade", "stretch_1400": "14:00 stretch", "stretch_060_1510": "Stretch 0.6%", "llm_buy_v2": "LLM V2", "llm_buy_v3": "LLM V3", "expiry_eve_strangle_1pct": "Eve ±1%", "expiry_eve_strangle": "Eve ±0.5%",
    "expiry_day_straddle": "Exp-day straddle", "sensex_expiry_day_strangle": "SX exp-day ±0.5%",
    "sensex_expiry_day_straddle": "SX exp-day straddle", "daily_strangle_05": "Daily ±0.5%",
    "daily_premium50": "Daily ₹50", "expiry_afternoon_straddle": "Exp 13:00 straddle",
    "sensex_eve_close_strangle": "SX eve 15:25 ±0.5%",
}
MARK_EVENTS = frozenset({"open", "close", "partial_close", "leg_stop"})
_MARKS_LOCK = threading.Lock()  # /api/paper/marks runs in worker threads: one ledger reader at a time
MAINTENANCE_LOOP_S = 60.0
STRUCTURE_CHAIN_PCT = 0.03  # the structure tape's "chain": every strike within 3% of spot, each minute (from 30 Nov 2026)
STRUCTURE_CHAIN_COLS = ["strike", "ce", "ce_bid", "ce_ask", "pe", "pe_bid", "pe_ask"]
IV_GREEKS_REFRESH_S = 2.0
CHAIN_GREEKS_REFRESH_S = 5.0
CHAIN_GREEKS_WINGS = 12
# Pause 403 recoveries so a dead token does not hit Kite refresh on every 2s quote.
AUTH_RECOVER_COOLDOWN_S = 30.0
# ADX/DMI parity with Kite (verified Sep 2026): Kite REST closed 1m bars + WS forming
# minute, Wilder DMI(14) in metrics.wilder_dmi_series. Do not change bar source,
# refresh cadence, or compute path without re-verifying against Kite 1m DMI.
# Calendar lookback (not trading days): 5 covers weekend + a mid-week holiday so
# Wilder(14) still has prior-session bars (3 calendar days collapsed to "today only"
# after Sat–Mon off, e.g. 2026-09-15).
ADX_REST_DAYS = 5
NFO_INSTRUMENTS_FILE = "nfo_instruments.csv"
NSE_INSTRUMENTS_FILE = "nse_instruments.csv"
BSE_INSTRUMENTS_FILE = "bse_instruments.csv"
BFO_INSTRUMENTS_FILE = "bfo_instruments.csv"
MCX_INSTRUMENTS_FILE = "mcx_instruments.csv"  # display-only commodity futures in the header strip
# Long straddle books retired (operator's call, 13 Nov 2026): open paper straddles are sold at the bids on the next
# frame and the books never open again; their cards and the Live straddle switch are off the dashboard.
LONG_STRADDLE_RETIRED = True
# Retired 14 Nov 2026 (operator's call, after the selling head-to-head): the scalper v3 books (13:00 / 14:15 / wings)
# are no longer built (intraday only, nothing carried); the weekly strangle / condor / strangle-1000 open no new
# trades, and the positions already open run to their stop or expiry close (Tue 17 Nov). All six are off the
# dashboard.
SCALPER_V3_RETIRED = True
# Retired 15 Nov 2026 (operator's call): the agent book (scalper v2 scorecard autopilot) is no longer built. Its main
# trigger (NIFTY >= 100 pts from the open, 09:30-12:00) continued only 49% of the time over 30 min in 7.5 years
# (mean -1.7 pts) and broke even on the 29 recorded days; G2T10 is the coded baseline for the LLM buyer instead.
AGENT_RETIRED = True
WEEKLY_SELL_RETIRED = True
NFO_INSTRUMENTS_META = "instruments.meta.json"
MIN_BARS_FOR_ADX = 29
# Overwrite tick-built OHLC with Kite REST for ~1 session+ of 1m bars.
ADX_TAIL_BARS = 500
# Recompute ADX/ATR from the forming 1m bar at the SSE cadence.
ADX_LIVE_REFRESH_S = STREAM_INTERVAL_MS / 1000.0
# Refresh Kite REST ADX bars (3-day window) often enough to track the forming minute.
ADX_KITE_FETCH_S = 5.0
# WS ticks this fresh count as healthy even if REST auth is sticky-failed.
HEALTH_TICK_MAX_AGE_S = 90.0

# Ledger strategies of retired books. Their ledgers stay on disk; /api/paper/trades leaves
# them out unless asked (retired=1), so the UI shows only books still running.
RETIRED_PAPER_STRATEGIES = frozenset(
    {
        "g2t10",  # the LLM buyer's coded yardstick, retired 25 Nov 2026 (operator's call)
        "coin_buyer",  # LLM buyer's coin-flip control, 25 Nov 2026 only (removed the same day, operator's call)
        "short_atm_straddle",
        "theta_cliff_fence",
        "theta_cliff",
        "ict",
        "atm_skew_fade",
        "atm_impulse_fade",
        "combo_confluence",
        "long_iron_condor",
        "nifty_vwap_long",
        "factor_paper",
        "ai_agent",
        "short_iron_condor",
        "short_iron_fly",
        "llm_buy_v2",  # retired 3 Dec 2026 (operator's call), ledger kept
        # retired 13 Nov 2026 (LONG_STRADDLE_RETIRED)
        "long_straddle",
        "long_straddle_tp20",
        "long_straddle_trail",
        "long_straddle_leg50",
        # retired 14 Nov 2026 (SCALPER_V3_RETIRED)
        "scalper_v3",
        "scalper_v3_1415",
        "scalper_v3_wings",
        # retired 14 Nov 2026 (WEEKLY_SELL_RETIRED); positions open on that day still settle in their ledgers
        "weekly_strangle",
        "weekly_condor5",
        "weekly_strangle1000",
        "sensex_expiry_eve_strangle",  # retired 14 Nov 2026 (weakest SENSEX variant on BSE prices)
        "sensex_expiry_day_straddle",  # retired 21 Nov 2026 (not proven on BSE prices)
        "expiry_eve_strangle",  # retired 21 Nov 2026; its last position closed 23 Nov
        "agent_paper",  # retired 15 Nov 2026 (AGENT_RETIRED)
        # retired 1-2 Dec 2026 (operator's call, shrink to the expiry-selling core)
        "chain_scalp",
        "llm_buyer",
        "us_fade",
        "stretch_1400",
        "stretch_060_1510",
        "sensex_expiry_day_strangle",
        "daily_strangle_05",
        "daily_premium50",
    }
)

# Book playbook legend for trades hover (Entry / Exit gates).
PAPER_BOOK_GATES: dict[str, tuple[str, str]] = {
    "short_iron_condor": (
        "09:20–14:30 · fit CE+PE credit verticals sell@bid−buy@ask ∈ [4, 5] · "
        "Sensibull wings 100–400 (prefer 300–400) · 6 lots · max 1/day · hold to weekly expiry",
        "book TP ≥₹2,000 on ask/bid MTM · per-set SL at 4× mid/LTP (3s, fill@ask/bid) · "
        "re-entry after stop only before expiry 12:00 · flatten expiry 15:20 "
        "(ledger expiry-spot intrinsic / unknown if no print)",
    ),
    "long_iron_condor": (
        "09:15–09:25 · long ATM CE+PE + sell ATM±hedge (POP ~55%) · 1 lot · max 1/day",
        "validate 2m · close red vertical first · leftover flat/red ≤30m · "
        "green may run to giveback / turn-red / 15:14",
    ),
    "short_iron_fly": (
        "09:20–13:00 · short ATM CE+PE + 250pt wings · credit ≥100 · |NIFTY chg| ≤0.75% · "
        "IV rich vs RV · max 5/day",
        "½ credit target / ½ defined-loss stop on premium PnL · flat 15:14",
    ),
    "long_straddle_tp20": (
        "RETIRED 13 Nov 2026 · was: 09:16 · buy the balanced strike (ATM±50 where CE≈PE) at ask · 1 lot · max 1/day · "
        "no entries after −₹15k in the month · paper only",
        "resting take-profit at +20% of the price paid (fills when the bids reach it) · "
        "stop when bids fall 30% below cost · else sell 13:00 at bid",
    ),
    "long_straddle_trail": (
        "RETIRED 13 Nov 2026 · was: 09:16 · buy the balanced strike (ATM±50 where CE≈PE) at ask · 1 lot · max 1/day · paper only",
        "once bids are +10% over cost, sell when they fall 15% below their peak · "
        "stop when bids fall 30% below cost · else sell 13:00 at bid",
    ),
    "long_straddle_leg50": (
        "RETIRED 13 Nov 2026 · was: 09:16 · buy the balanced strike (ATM±50 where CE≈PE) at ask · 1 lot · max 1/day · paper only",
        "sell a leg once its bid is 50% below its own cost (first leg only) · other leg sells 13:00 at bid",
    ),
    "long_straddle": (
        "RETIRED 13 Nov 2026 · was: 09:16 · buy the balanced strike (ATM±50 where CE≈PE) at ask · 1 lot · max 1/day · "
        "no entries after −₹15k in the month · live only on a day 'Live straddle' is ticked",
        "sell both at 13:00 at bid · stop when bids fall 30% below cost · no take-profit",
    ),
    "short_atm_straddle": (
        "14:00–14:15 · sell ATM CE+PE · 1 lot · max 1/day · |NIFTY chg| ≤0.75%",
        "hold to 15:14 · no premium target/stop",
    ),
    "atm_skew_fade": (
        "11:00–11:15 · |CE−PE| ≥12 · sell rich ATM wing · 1 lot · max 1/day · "
        "|NIFTY chg| ≤0.75%",
        "hold to 15:14 · stop if wing rises 15%",
    ),
    "atm_impulse_fade": (
        "09:30–14:45 · 3 closed 1m spot ≥12pts · long opposite ATM wing · 1 lot · "
        "max 4/day · 8m cooldown",
        "+8% target / −6% stop / 12m hold · flat 15:14",
    ),
    "combo_confluence": (
        "09:30–14:45 · closed 1m confluence B→CE / S→PE · 1 lot · max 4/day · 8m cooldown",
        "+8% target / −6% stop / 12m hold · flatten if confluence lost · "
        "opposite letter may reverse · flat 15:14",
    ),
    "ict": (
        "09:35–14:00 · 15m bias · 5m sweep + displacement + MSS · enter FVG retrace · "
        "long ATM CE / short ATM PE · 1 lot · no daily cap",
        "spot stop beyond sweep · spot target next liquidity (min 2R) · "
        "time exit 24×5m · flat 15:14",
    ),
    "theta_cliff_fence": (
        "expiry only 12:00–12:10 · short CE/PE outside 0.75σ vs morning H/L · "
        "100pt wings · skip if morning RV >0.9× yesterday VIX · 1 lot",
        "spot touches short → close that vertical · flatten 15:15 (force 15:25)",
    ),
    "nifty_vwap_long": (
        "09:30–14:00 · 5m VWAP long · B = tag −0.5σ then close above VWAP · "
        "ST(10,3) up · max 2/day · 1 unit",
        "take +1σ / stop −1σ / ST flip · hard flat 15:15",
    ),
    "agent_paper": (
        "RETIRED 15 Nov 2026 · was: 09:45–15:00 · ATM CE/PE long or short from agent intent · 1 lot · "
        "cooldown / daily loss stop",
        "+10% target / −6% stop / trail after +4% · hold ≤20m · agent_exit · flat 15:14",
    ),
    "ai_agent": (
        "model paper book · opens only when promoted+approved · else shadow fills · "
        "1 lot · max 8/day · daily loss stop",
        "target / stop / trail / time · shadow_open/close until approval · flat 15:14",
    ),
    "scalper_v3_1415": (
        "RETIRED 14 Nov 2026 · was: 14:15 on non-expiry trading days · sell ATM CE+PE · 1 lot · one trade a day · paper only",
        "no target or stop · flat 15:14",
    ),
    "scalper_v3_wings": (
        "RETIRED 14 Nov 2026 · was: 13:00 on non-expiry trading days · sell ATM CE+PE, buy CE/PE 1,000 pts out · 1 lot · paper only",
        "take profit at 30% of net credit / stop at −30% · else flat 15:14",
    ),
    "scalper_v3": (
        "RETIRED 14 Nov 2026 · was: 13:00 on non-expiry trading days · sell ATM CE+PE · 1 lot · one trade a day",
        "take profit at 30% of credit / stop at −30% · else flat 15:14",
    ),
    "weekly_strangle": (
        "RETIRED 14 Nov 2026 (no new trades; open one runs to its stop or expiry) · was: 15:25, 3 sessions before Tuesday expiry · sell put/call at ±1.5 SD (ATM IV) · no wings · 1 lot",
        "stop at 15:25 daily if cost ≥ 3× credit · else hold to expiry, close 15:29",
    ),
    "weekly_condor5": (
        "RETIRED 14 Nov 2026 (no new trades; open one runs to its stop or expiry) · was: 15:25, 3 sessions before Tuesday expiry · sell put/call at ±1.5 SD · buy wings 5% beyond · 1 lot",
        "stop at 15:25 daily if cost ≥ 3× credit · else hold to expiry, close 15:29",
    ),
    "weekly_strangle1000": (
        "RETIRED 14 Nov 2026 (no new trades; open one runs to its stop or expiry) · was: 15:25, 2 sessions before Tuesday expiry · sell put/call 1,000 pts apart (F ± 500) · no wings · 1 lot",
        "stop at 15:25 daily if cost ≥ 3× credit · else hold to expiry, close 15:29",
    ),
    "expiry_eve_strangle": (
        "RETIRED 21 Nov 2026 (no new trades; the open one runs to its stop or expiry) · was: 09:16, 1 session before expiry · buy 5% wings, sell CE/PE nearest F ± 0.5% · 1 lot",
        "per-leg stop when a short leg doubles · else hold to expiry day, close 15:14",
    ),
    "expiry_eve_strangle_1pct": (
        "09:16, 1 session before expiry · sell CE/PE nearest F ± 1% · no wings · 1 lot",
        "per-leg stop when a short leg doubles · else hold to expiry day, close 15:14",
    ),
    "expiry_day_straddle": (
        "09:16 on expiry day · sell ATM CE+PE · no wings, no VIX gate (tested version, from 21 Nov) · 1 lot",
        "per-leg stop at +50% · else close 15:14",
    ),
    "expiry_afternoon_straddle": (
        "13:00–13:15 on NIFTY expiry day · sell ATM CE+PE at the bids · no wings, no VIX gate · 1 lot (from 1 Dec 2026)",
        "per-leg stop when a short leg doubles (+100%) · else buy back at 15:10, before the closing auction",
    ),
    "daily_strangle_05": (
        "09:16 on non-expiry trading days · sell CE/PE nearest F ± 0.5% (nearest weekly) · no wings · 1 lot",
        "per-leg stop at +100% · else close 15:14 the same day",
    ),
    "daily_premium50": (
        "09:16 on non-expiry trading days · sell the OTM CE and PE priced nearest ₹50 (video rule) · no wings · 1 lot",
        "per-leg stop at +30% · whole position closed at −₹2,000 · else close 15:14 the same day",
    ),
    "llm_buyer": (
        f"09:16–{LLM_BUYER_LAST_ENTRY} · Claude Sonnet 5.5 from 25 Nov (Sol 20–25 Nov), prompt v10 from 30 Nov (v9 27–30 Nov) · buy 2 lots ATM CE or PE "
        "only in the day's direction (±0.25% from the open) · no new trade after a 1.2% move or for 10 min after a loss",
        f"managed every minute (+ :30 while red) · NIFTY stop 15 pts · lot 1 trails from +10%, rest 40% giveback · "
        f"live only: −₹{LLM_BUYER_DAY_LOSS:,.0f} day stop · "
        f"last exit {LLM_BUYER_EXIT_AT}",
    ),
    "g2t10": (
        "RETIRED 25 Nov 2026 · was: 10:00–15:00 · coded baseline for the LLM buyer (no LLM): 1-min close beyond the opening range / day high-low, "
        "5-min move agrees, 0.25% no-chase then pullback · 1 lot ATM CE or PE · paper only",
        "exit on a close back through the traded level or 15:08 · no new entries after 2 losing trades",
    ),
    "model_vote": (
        "09:16–15:00 every minute · no LLM · LightGBM, CatBoost and logistic (NIFTY 1-min bars, trained 2019–2024) vote on "
        "the next 30 min · all 3 agree and confident (top 10%) → 1 lot ATM CE or PE, skipped if the 60-min break-even move was "
        "reached on < 30% of past checks (hurdle) · paper only (offline test FAILED: built to watch)",
        "exit by vote: a confident vote for the other side sells and buys that side · trailing SL: from +80 NIFTY pts, sold after giving back half, then flat for the day · else 15:14",
    ),
    "vol_buy": (
        "09:30 / 10:00 / 11:00 / 12:00 / 13:00 / 14:00 on non-expiry days · a size model (2019-22) expects ≥ 1.11× the "
        "move the ATM straddle prices to 15:10 → buy 1 lot ATM CE + PE at the asks, one a day · paper only (operator's "
        "call 4 Dec 2026; research +₹272 / +₹512 a trade 2023-24 / 2025-26, t ≈ 1.2 — a lead)",
        "straddle worth +50% of its cost → sold (bids) · −25% → sold · else 15:10",
    ),
    "size_colour": (
        "every 15 min 10:00–14:30 · option writers' lean (OI added within ±200 pts since 09:20, top / bottom 30% of the "
        "last 20 days) AND a big next hour expected (≥ 34 pts) → 1 lot ATM CE / PE at the ask · paper only (operator's call "
        "4 Dec 2026; 2023-24 replay ≈ 2 trades a day, −₹44 a trade; logs every OI reading for the out-of-sample test)",
        "sold at the bid 60 min after the buy · square-off 15:10 · one at a time, no daily cap",
    ),
    "supertrend_1m": (
        "Supertrend(7, 3) on 1-min candles, all day · each flip: sell the held option, buy 1 lot ATM CE (up) / PE (down) "
        "at the ask · paper only (operator's call 3 Dec 2026; backtest ≈ −₹2,000 a day, 10–12 trades a day, built to watch)",
        "exit on the next flip (sold at the bid) · no new entries after 15:00 · square-off 15:10",
    ),
    "darvas_st": (
        "15-min Darvas box break, bars ending 11:45–14:00, only with the day's trend (±0.3% from the open) · buy 1 lot "
        "ATM CE / PE at the ask · paper only (operator's call 3 Dec 2026; backtest ≈ break-even, built to measure)",
        "exit on a Supertrend(10, 3) flip on 15-min bars, sold at the bid · else 15:10",
    ),
    "model_vote_aggr": (
        "09:16–15:00 every minute · same 3 models and vote as model_vote, but top 20% confidence (±0.0288) and no hurdle "
        "check · 1 lot ATM CE or PE · paper only (operator's call 2 Dec 2026, side by side with model_vote)",
        "same exits: a confident opposite vote sells and reverses · trailing SL from +80 NIFTY pts, half given back, then free "
        "to enter again (operator's call 2 Dec 2026; model_vote stays flat for the day) · else 15:14",
    ),
    "stretch_1400": (
        "14:01 · no LLM · NIFTY >= ±0.75% from the 09:15 open at 14:00 → buy 1 lot of the option 100 pts in the money "
        "that way · paper watch book (lead: NIFTY +13.9 / +14.6 pts to 15:00 in 2019–23 / 2024–26; ~break-even on 20 real days)",
        "exit 15:00 · no stop · one trade a day · entries 14:01–14:05 only",
    ),
    "stretch_060_1510": (
        "14:01 · no LLM · NIFTY >= ±0.6% from the 09:15 open at 14:00 → buy 1 lot of the ATM option that way · paper watch "
        "book (29 Nov 1,000-rule test's most stable cell: +8.5 / +8.0 / +7.0 option pts a trade in 2019–22 / 2023–24 / 2025–26, "
        "picked from 1,000 tries)",
        "exit 15:10 · no stop · one trade a day · entries 14:01–14:05 only",
    ),
    "llm_buy_v3": (
        "asks Gemini 3.1 Pro every 5 min 09:20–14:45 and on setups (opening-range break, new day high/low, a cross of the "
        "day's average price, 0.6% stretch, gap fill, VIX jump) · it names the day type, a thesis, the NIFTY level that proves it wrong, a target and a horizon · "
        "1 lot ATM CE or PE, no daily trade cap, one at a time · paper only (operator's call 3 Dec 2026, untested)",
        "code exits only: a 1-min close beyond the invalidation level (≥ one 15-min ATR, 20-80 pts) or at the target, horizon passed while not "
        "in profit, trailing stop from +20% (half kept), −30%, 15:10",
    ),
    "llm_buy_v2": (
        "asks Claude Sonnet 5.5 at 09:30, 10:00, 10:45, 11:30, 12:30, 13:30, 14:01 and on setups (opening-range break, new "
        "day high/low, 0.75% stretch, gap fill, VIX jump), max 14 asks a day · it names the day type, a thesis, the NIFTY "
        "level that proves it wrong and a horizon · 1 lot ATM CE or PE, max 2 trades · paper only (operator's call 28 Nov 2026, untested)",
        "code exits only: a 1-min close beyond the invalidation level (20-60 pts), horizon passed while not in profit, "
        "trail from +20% (sold at half the gain given back), -35% stop, 15:10",
    ),
    "us_fade": (
        "09:16 · no LLM · S&P 500's last session moved >= 1% → buy 1 lot ATM option against it (US up → PE, down → CE) · "
        "paper watch book (weak lead: +5.1 / +16.8 NIFTY pts a day 2019–23 / 2024–26, t < 2)",
        "exit 15:14 · no stop · one trade a day · skipped if the US figure is not in by 09:20",
    ),
    "sensex_eve_close_strangle": (
        "SENSEX (Thu expiry) · 15:25–15:29 the session before expiry · sell CE/PE nearest F ± 0.5% at the bids · no wings "
        "· 1 lot · paper only (from 2 Dec 2026; first trade the 9 Dec eve; real BSE prices 2024–26: +₹1,043 / +₹1,201 a week, t 3.2 / 3.3)",
        "held overnight · per-leg stop at +50% · else close 15:14 on expiry day · an overnight gap is the risk",
    ),
    "sensex_expiry_day_strangle": (
        "SENSEX (Thu expiry) · 09:16 on expiry day · sell CE/PE nearest F ± 0.5% · no wings · 1 lot",
        "per-leg stop at +50% · else close 15:14",
    ),
    "sensex_expiry_day_straddle": (
        "RETIRED 21 Nov 2026 (no new trades) · was: SENSEX (Thu expiry) · 09:16 on expiry day, only if VIX ≥ 13 · "
        "buy 5% wings, sell ATM CE+PE · 1 lot",
        "per-leg stop at +50% · else close 15:14 · not backtested on SENSEX",
    ),
    "factor_paper": (
        "09:30–14:44 · spot ≥50 pt from open → buy ATM CE/PE · skip VIX ≥5% over open · "
        "1 lot · max 3/day · −₹2k day stop · side blocks",
        "+50% target / −25% stop / 90m hold · flat 15:14",
    ),
}


@dataclass
class SessionState:
    """Engine-level session state (VIX only; per-notebook state in NotebookRuntime.session)."""
    vix_open: float | None = None
    vix_last: float | None = None  # last print — persisted as yesterday's VIX
    day: str = ""


@dataclass
class FeedEngine:
    rest: KiteRest
    book: QuoteBook = field(default_factory=QuoteBook)
    ticker: KiteTicker | None = None
    notebooks: dict[str, NotebookRuntime] = field(default_factory=dict)
    token_map: dict[int, str] = field(default_factory=dict)
    session: SessionState = field(default_factory=SessionState)
    iv_history: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    data_dir: Path = field(default_factory=lambda: Path("data"))
    credentials_path: Path = field(default_factory=lambda: Path("kite_credentials"))
    _tasks: list[asyncio.Task[Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    _instrument_csvs: list[str] = field(default_factory=list)
    _header_watch: list[dict[str, str]] = field(default_factory=list, repr=False)
    _iv_history_seeded: bool = field(default=False, repr=False)
    _kite_auth_error: str = ""
    _recorder: SheetRecorder | None = field(default=None, repr=False)
    _record_last_revision: tuple[Any, ...] | None = field(default=None, repr=False)
    _structure_hm: str = field(default="", repr=False)
    _sensex_structure_hm: str = field(default="", repr=False)
    _depth_watch: set[str] = field(default_factory=set, repr=False)
    _depth_leg_meta: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    _depth_leg_rev: dict[str, tuple[Any, ...]] = field(default_factory=dict, repr=False)
    _depth_queue: deque[dict[str, Any]] = field(default_factory=deque, repr=False)
    _depth_recording: bool = field(default=False, repr=False)
    _token_index: dict[str, int] = field(default_factory=dict, repr=False)
    _instruments_day: str = field(default="", repr=False)
    _credentials_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    _last_kite_auth_attempt_at: float = field(default=0.0, repr=False)
    _paper: PaperStraddle | None = field(default=None, repr=False)
    _paper_vwap: PaperVwapLong | None = field(default=None, repr=False)
    _paper_short: PaperShortStraddle | None = field(default=None, repr=False)
    _paper_skew: PaperSkewFade | None = field(default=None, repr=False)
    _paper_lic: PaperLongIronCondor | None = field(default=None, repr=False)
    _paper_theta: PaperThetaCliff | None = field(default=None, repr=False)
    _paper_short_ic: PaperShortIronCondor | None = field(default=None, repr=False)
    _paper_scalp: PaperImpulseFade | None = field(default=None, repr=False)
    _paper_combo: PaperCombo | None = field(default=None, repr=False)
    _paper_ict: PaperICT | None = field(default=None, repr=False)
    _combo_cache_key: tuple[Any, ...] | None = field(default=None, repr=False)
    _combo_cache_row: dict[str, Any] | None = field(default=None, repr=False)
    _paper_agent: PaperAgent | None = field(default=None, repr=False)
    _paper_ai_agent: PaperAiAgent | None = field(default=None, repr=False)
    _paper_factor: PaperFactor | None = field(default=None, repr=False)
    _paper_weekly: dict[str, PaperWeeklySell] = field(default_factory=dict, repr=False)
    _paper_expiry: dict[str, PaperExpirySell] = field(default_factory=dict, repr=False)
    _expiry_dry_run: ExpiryDryRun | None = field(default=None, repr=False)
    _option_lots: dict[tuple[str, Any], int] = field(default_factory=dict, repr=False)  # (index, expiry) -> lot
    _paper_v3: PaperScalperV3 | None = field(default=None, repr=False)
    _paper_v3_variants: dict[str, PaperScalperV3] = field(default_factory=dict, repr=False)
    _paper_long_str: PaperLongStraddle | None = field(default=None, repr=False)
    _paper_long_str_tp20: PaperLongStraddle | None = field(default=None, repr=False)
    _paper_long_str_variants: dict[str, PaperLongStraddle] = field(default_factory=dict, repr=False)
    _straddle_live: Any = field(default=None, repr=False)
    _llm_buyer: LlmBuyer | None = field(default=None, repr=False)
    _llm_buyer_live: Any = field(default=None, repr=False)
    _paper_g2t10: PaperG2T10 | None = field(default=None, repr=False)
    _paper_model_vote: PaperModelVote | None = field(default=None, repr=False)
    _paper_model_vote_aggr: PaperModelVote | None = field(default=None, repr=False)
    _paper_darvas_st: PaperDarvasST | None = field(default=None, repr=False)
    _paper_supertrend_1m: PaperSupertrend1m | None = field(default=None, repr=False)
    _paper_size_colour: PaperSizeColour | None = field(default=None, repr=False)
    _paper_vol_buy: PaperVolBuy | None = field(default=None, repr=False)
    _paper_us_fade: PaperUsFade | None = field(default=None, repr=False)
    _paper_stretch: PaperStretch | None = field(default=None, repr=False)
    _paper_stretch_060: PaperStretch060 | None = field(default=None, repr=False)
    _paper_chain_scalp: PaperChainScalp | None = field(default=None, repr=False)
    _paper_llm_buy_v2: PaperLlmBuyV2 | None = field(default=None, repr=False)
    _paper_llm_buy_v3: PaperLlmBuyV3 | None = field(default=None, repr=False)
    # Previous day's NIFTY open interest, for the dealer-gamma reading Scalper v3 logs.
    _gamma_oi: GammaOi | None = field(default=None, repr=False)
    _gamma_oi_tried_at: float = field(default=0.0, repr=False)
    _ai_learn_running: bool = field(default=False, repr=False)
    _agent_gates: AgentGateStore | None = field(default=None, repr=False)
    _agent_live: AgentLiveFlag | None = field(default=None, repr=False)
    _agent: AgentAdvisor | None = field(default=None, repr=False)
    _last_book_policy: dict[str, Any] | None = field(default=None, repr=False)
    _chain_greeks_at: dict[str, float] = field(default_factory=dict, repr=False)
    _log: Any = field(default_factory=lambda: get_logger("feed"), repr=False)

    # Back-compat properties for tests/paper (delegate to nifty notebook)
    @property
    def universe(self) -> IndexOptionUniverse | None:
        return self.notebooks["nifty"].universe if "nifty" in self.notebooks else None

    @property
    def atm(self) -> AtmLegs | None:
        return self.notebooks["nifty"].atm if "nifty" in self.notebooks else None

    @property
    def adx(self) -> float | None:
        return self.notebooks["nifty"].adx if "nifty" in self.notebooks else None

    @property
    def atr(self) -> float | None:
        return self.notebooks["nifty"].atr if "nifty" in self.notebooks else None

    @property
    def adx_hint(self) -> str:
        return self.notebooks["nifty"].adx_hint if "nifty" in self.notebooks else ""

    @property
    def _bar_builder(self) -> MinuteBarBuilder:
        nb = self.notebooks.get("nifty")
        if nb and nb.bar_builder:
            return nb.bar_builder
        return MinuteBarBuilder(symbol=NIFTY_SYMBOL)

    @property
    def _kite_adx_bars(self) -> list[dict[str, Any]]:
        return self.notebooks["nifty"].kite_adx_bars if "nifty" in self.notebooks else []

    @property
    def _chain_cache(self) -> tuple[list[int], list[str], list[str]] | None:
        return self.notebooks["nifty"].chain_cache if "nifty" in self.notebooks else None

    @property
    def _nfo_csv(self) -> str:
        return self.notebooks["nifty"].fo_csv if "nifty" in self.notebooks else ""

    @property
    def _last_atm_strike(self) -> int | None:
        return self.notebooks["nifty"].last_atm_strike if "nifty" in self.notebooks else None

    def nb_runtime(self, nb: str = "nifty") -> NotebookRuntime:
        """Get NotebookRuntime for the given notebook ID."""
        return self.notebooks[nb]

    async def start(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.rest.set_auth_error_handler(self._notify_kite_auth_error)
        await self._verify_kite_session()
        self._load_iv_history()
        self.book.on_tick = self._handle_tick

        await self._load_instrument_universe()
        
        # Log info for enabled notebooks
        for nb_id in NOTEBOOK_IDS:
            nb = self.notebooks.get(nb_id)
            if nb and nb.enabled and nb.universe:
                self._log.info(
                    "%s chain expiry=%s strikes=%d",
                    nb_id.upper(),
                    nb.universe.expiry,
                    len(nb.chain_cache[0]) if nb.chain_cache else 0,
                )
        
        self._sync_subscriptions(force=True)
        await self._refresh_atm_greeks_from_kite()
        
        # Seed ADX bars for all enabled notebooks
        for nb_id in NOTEBOOK_IDS:
            nb = self.notebooks.get(nb_id)
            if nb and nb.enabled:
                await self._seed_adx_bars_if_needed(nb)
                self._refresh_adx_from_bars(nb)

        self.ticker = KiteTicker(self.rest.api_key, self.rest.access_token, self.book)
        self.ticker.set_symbols(self.token_map)
        self.ticker.start()
        if record_enabled():
            self._recorder = SheetRecorder(record_dir(self.data_dir))
        if paper_enabled():
            # Paper stays NIFTY-only
            nifty_nb = self.notebooks.get("nifty")
            if nifty_nb and nifty_nb.universe:
                lot = nifty_option_lot_size(nifty_nb.fo_csv, expiry=nifty_nb.universe.expiry)
                self._paper = PaperStraddle(
                    path=self.data_dir / "paper_trades.jsonl",
                    lot_size=lot,
                )
                self._log.info("paper 1 lot qty=%d long overlay + short iron fly (no live orders)", lot)
        if paper_vwap_enabled():
            self._paper_vwap = PaperVwapLong(path=self.data_dir / "paper_vwap_trades.jsonl")
            self._log.info(
                "paper VWAP long qty=%d (separate ledger, no live orders)",
                self._paper_vwap.qty,
            )
        if paper_short_str_enabled():
            nifty_nb = self.notebooks.get("nifty")
            lot = SHORT_STR_LOT
            if nifty_nb and nifty_nb.universe:
                lot = nifty_option_lot_size(nifty_nb.fo_csv, expiry=nifty_nb.universe.expiry)
            elif self._paper is not None:
                lot = self._paper.lot_size
            self._paper_short = PaperShortStraddle(
                path=self.data_dir / "paper_short_straddle.jsonl",
                lot_size=lot,
            )
            self._log.info(
                "paper short ATM straddle %d lots qty=%d (14:00 hold, no live orders)",
                self._paper_short.lots,
                self._paper_short.lots * lot,
            )
        if paper_skew_fade_enabled():
            nifty_nb = self.notebooks.get("nifty")
            lot = SKEW_FADE_LOT
            if nifty_nb and nifty_nb.universe:
                lot = nifty_option_lot_size(nifty_nb.fo_csv, expiry=nifty_nb.universe.expiry)
            elif self._paper is not None:
                lot = self._paper.lot_size
            self._paper_skew = PaperSkewFade(
                path=self.data_dir / "paper_skew_fade.jsonl",
                lot_size=lot,
            )
            self._log.info(
                "paper ATM skew fade %d lots qty=%d (11:00 sell-rich-wing, no live orders)",
                self._paper_skew.lots,
                self._paper_skew.lots * lot,
            )
        if paper_long_ic_enabled():
            nifty_nb = self.notebooks.get("nifty")
            lot = LONG_IC_LOT
            if nifty_nb and nifty_nb.universe:
                lot = nifty_option_lot_size(nifty_nb.fo_csv, expiry=nifty_nb.universe.expiry)
            elif self._paper is not None:
                lot = self._paper.lot_size
            self._paper_lic = PaperLongIronCondor(
                path=self.data_dir / "paper_long_iron_condor.jsonl",
                lot_size=lot,
            )
            self._log.info(
                "paper long iron condor %d lots qty=%d (09:15 200/200, no live orders)",
                self._paper_lic.lots,
                self._paper_lic.lots * lot,
            )
        if paper_theta_cliff_enabled():
            nifty_nb = self.notebooks.get("nifty")
            lot = THETA_CLIFF_LOT
            if nifty_nb and nifty_nb.universe:
                lot = nifty_option_lot_size(nifty_nb.fo_csv, expiry=nifty_nb.universe.expiry)
            elif self._paper is not None:
                lot = self._paper.lot_size
            self._paper_theta = PaperThetaCliff(
                path=self.data_dir / "paper_theta_cliff.jsonl",
                lot_size=lot,
            )
            self._log.info(
                "paper theta-cliff fence %d lots qty=%d (expiry 12:00 IC, no live orders)",
                self._paper_theta.lots,
                self._paper_theta.lots * lot,
            )
        if paper_short_ic_enabled():
            nifty_nb = self.notebooks.get("nifty")
            lot = SHORT_IC_LOT
            if nifty_nb and nifty_nb.universe:
                lot = nifty_option_lot_size(nifty_nb.fo_csv, expiry=nifty_nb.universe.expiry)
            elif self._paper is not None:
                lot = self._paper.lot_size
            self._paper_short_ic = PaperShortIronCondor(
                path=self.data_dir / "paper_short_iron_condor.jsonl",
                lot_size=lot,
            )
            self._log.info(
                "paper short iron condor %d lots qty=%d (credit 4-5/side, 1%% TP, no live orders)",
                self._paper_short_ic.lots,
                self._paper_short_ic.lots * lot,
            )
        if paper_impulse_fade_enabled():
            nifty_nb = self.notebooks.get("nifty")
            lot = IMPULSE_FADE_LOT
            if nifty_nb and nifty_nb.universe:
                lot = nifty_option_lot_size(nifty_nb.fo_csv, expiry=nifty_nb.universe.expiry)
            elif self._paper is not None:
                lot = self._paper.lot_size
            self._paper_scalp = PaperImpulseFade(
                path=self.data_dir / "paper_impulse_fade.jsonl",
                lot_size=lot,
            )
            self._log.info(
                "paper ATM impulse fade %d lots qty=%d (3m scalp, no live orders)",
                self._paper_scalp.lots,
                self._paper_scalp.lots * lot,
            )
        if paper_ict_enabled():
            nifty_nb = self.notebooks.get("nifty")
            lot = ICT_LOT
            if nifty_nb and nifty_nb.universe:
                lot = nifty_option_lot_size(nifty_nb.fo_csv, expiry=nifty_nb.universe.expiry)
            elif self._paper is not None:
                lot = self._paper.lot_size
            self._paper_ict = PaperICT(
                path=self.data_dir / "paper_ict.jsonl",
                lot_size=lot,
            )
            self._log.info(
                "paper ICT %d lots qty=%d (15m/5m sweep-FVG, no live orders)",
                self._paper_ict.lots,
                self._paper_ict.lots * lot,
            )
        if paper_combo_enabled():
            nifty_nb = self.notebooks.get("nifty")
            lot = COMBO_LOT
            if nifty_nb and nifty_nb.universe:
                lot = nifty_option_lot_size(nifty_nb.fo_csv, expiry=nifty_nb.universe.expiry)
            elif self._paper is not None:
                lot = self._paper.lot_size
            self._paper_combo = PaperCombo(
                path=self.data_dir / "paper_combo.jsonl",
                lot_size=lot,
            )
            self._log.info(
                "paper COMBO confluence %d lots qty=%d (1m B/S, no live orders)",
                self._paper_combo.lots,
                self._paper_combo.lots * lot,
            )
        self._agent_live = AgentLiveFlag(self.data_dir / LIVE_FLAG_NAME)
        if paper_agent_enabled() and not AGENT_RETIRED:
            nifty_nb = self.notebooks.get("nifty")
            lot = AGENT_LOT
            if nifty_nb and nifty_nb.universe:
                lot = nifty_option_lot_size(nifty_nb.fo_csv, expiry=nifty_nb.universe.expiry)
            elif self._paper is not None:
                lot = self._paper.lot_size
            self._paper_agent = PaperAgent(
                path=self.data_dir / "paper_agent.jsonl",
                lot_size=lot,
                live_flag=self._agent_live,
                order_client=KiteOrderClient(self.credentials_path),
            )
            self._log.info(
                "agent book %d lots qty=%d (ATM CE/PE; live=%s)",
                self._paper_agent.lots,
                self._paper_agent.lots * lot,
                self._agent_live.is_enabled(),
            )
        if paper_ai_agent_enabled():
            lot = self._nifty_option_lot()
            self._paper_ai_agent = PaperAiAgent(
                path=self.data_dir / "paper_ai_agent.jsonl",
                lot_size=lot,
            )
            self._log.info(
                "paper AI agent %d lots qty=%d (tape model, separate ledger, no live orders)",
                self._paper_ai_agent.lots,
                self._paper_ai_agent.lots * lot,
            )
        if paper_scalper_v3_enabled() and not SCALPER_V3_RETIRED:
            self._paper_v3 = PaperScalperV3(path=self.data_dir / SCALPER_V3_LEDGER, lot_size=self._nifty_option_lot())
            self._gamma_oi = GammaOi(self.data_dir)
            self._log.info("scalper_v3 paper book qty %d (13:00 straddle sale, no live orders)", self._paper_v3.qty)
        for name, cfg in SCALPER_V3_VARIANTS.items():
            if paper_scalper_v3_variant_enabled(name) and not SCALPER_V3_RETIRED:
                self._paper_v3_variants[name] = PaperScalperV3(
                    path=self.data_dir / cfg["ledger"], lot_size=self._nifty_option_lot(),
                    strategy=name, name=cfg["name"], **cfg["kwargs"],
                )
        if self._paper_v3_variants:
            if self._gamma_oi is None:
                self._gamma_oi = GammaOi(self.data_dir)
            self._log.info("scalper_v3 variants (paper): %s", ", ".join(self._paper_v3_variants))
        if paper_long_straddle_enabled():
            from atlas_lite.day_live_flag import DayLiveFlag

            # Live only on a day the operator ticks "Live straddle" and the host allows it.
            self._straddle_live = DayLiveFlag(self.data_dir / LONG_STRADDLE_LIVE_FLAG, LONG_STRADDLE_LIVE_ENV)
            self._paper_long_str = PaperLongStraddle(
                path=self.data_dir / LONG_STRADDLE_LEDGER, lot_size=self._nifty_option_lot(),
                order_client=KiteOrderClient(self.credentials_path), live_flag=self._straddle_live,
                risk=RiskManager(self.data_dir), retired=LONG_STRADDLE_RETIRED,
            )
            # A live close whose ledger line is not written yet still counts in the account totals.
            book = self._paper_long_str
            book.risk.pending = lambda: (
                [{**book.pending_close, "strategy": book.strategy}] if book.pending_close else []
            )
            self._log.info(
                "long_straddle book qty %d (09:16 balanced straddle, sold 13:00; live when ticked, allowed=%s)",
                self._paper_long_str.qty, self._straddle_live.allowed(),
            )
        if paper_llm_buyer_enabled():
            from atlas_lite.day_live_flag import DayLiveFlag, OnOffFlag

            # All day, one decision a minute: live only on a day the operator ticks "Live LLM buyer" and the host
            # allows it; paper otherwise.
            self._llm_buyer_live = DayLiveFlag(self.data_dir / LLM_BUYER_LIVE_FLAG, LLM_BUYER_LIVE_ENV)
            self._llm_buyer = LlmBuyer(
                path=self.data_dir / LLM_BUYER_LEDGER, lot_size=self._nifty_option_lot(),
                order_client=KiteOrderClient(self.credentials_path), live_flag=self._llm_buyer_live,
                paper_flag=OnOffFlag(self.data_dir / LLM_BUYER_PAPER_FLAG), decider=LlmDecider(read_llm_credentials()),
                name="LLM buyer",  # the model is shown next to it (from MODEL_OPENROUTER), so the name never goes stale
            )
            self._log.info("llm_buyer book: all day, 1 min (live when ticked, allowed=%s)",
                           self._llm_buyer_live.allowed())
        # G2T10 (the LLM buyer's coded yardstick) retired 25 Nov 2026 (operator's call; paper −₹9,361 over 7 days, none up).
        # Not built any more, so it never trades; its code and ledger stay for history (paper_g2t10_enabled is ignored).
        if paper_model_vote_enabled():  # operator's call 27 Nov 2026: paper only, never live
            self._paper_model_vote = PaperModelVote(path=self.data_dir / MODEL_VOTE_LEDGER, lot_size=self._nifty_option_lot())
            self._log.info("model_vote book: paper, models %s", self._paper_model_vote.models.version)
        if paper_model_vote_aggr_enabled():  # operator's call 2 Dec 2026: top-20% cut, no hurdle; paper only
            self._paper_model_vote_aggr = PaperModelVote(
                path=self.data_dir / MODEL_VOTE_AGGR_LEDGER, lot_size=self._nifty_option_lot(),
                strategy=MODEL_VOTE_AGGR_STRATEGY, name=MODEL_VOTE_AGGR_NAME, conf_cut=MODEL_VOTE_AGGR_CUT,
                hurdle_min_share=None, flat_after_trail=MODEL_VOTE_AGGR_FLAT_AFTER_TRAIL)
            self._log.info("model_vote_aggr book: paper, cut %.4f, no hurdle", MODEL_VOTE_AGGR_CUT)
        if paper_darvas_st_enabled():  # operator's call 3 Dec 2026: paper only, never live
            self._paper_darvas_st = PaperDarvasST(path=self.data_dir / DARVAS_ST_LEDGER, lot_size=self._nifty_option_lot())
            self._log.info("darvas_st book: paper, 15-min box + Supertrend(10, 3), afternoon trend days")
        if paper_supertrend_1m_enabled():  # operator's call 3 Dec 2026: paper only, expected to lose
            self._paper_supertrend_1m = PaperSupertrend1m(path=self.data_dir / SUPERTREND_1M_LEDGER,
                                                          lot_size=self._nifty_option_lot())
            self._log.info("supertrend_1m book: paper, Supertrend(7, 3) 1-min stop-and-reverse")
        if paper_size_colour_enabled():  # operator's call 4 Dec 2026: paper only, OI colour + size forecast
            self._paper_size_colour = PaperSizeColour(path=self.data_dir / SIZE_COLOUR_LEDGER,
                                                      lot_size=self._nifty_option_lot())
            self._log.info("size_colour book: paper, OI writing flow + big-hour forecast")
        if paper_vol_buy_enabled():  # operator's call 4 Dec 2026: paper only, size model vs straddle price
            try:
                self._paper_vol_buy = PaperVolBuy(path=self.data_dir / VOL_BUY_LEDGER, lot_size=self._nifty_option_lot())
                self._log.info("vol_buy book: paper, size model vs straddle price (%s)", self._paper_vol_buy.model.version)
            except Exception as exc:  # noqa: BLE001 - a missing / bad model file must not stop the engine
                self._log.warning("vol_buy book not started: %s", exc)
        if paper_us_fade_enabled():  # operator's call 28 Nov 2026: paper watch book, never live
            self._paper_us_fade = PaperUsFade(path=self.data_dir / US_FADE_LEDGER, lot_size=self._nifty_option_lot())
        if paper_stretch_enabled():  # operator's call 28 Nov 2026: paper watch book, never live
            self._paper_stretch = PaperStretch(path=self.data_dir / STRETCH_LEDGER, lot_size=self._nifty_option_lot())
        if paper_chain_scalp_enabled():  # operator's call 29 Nov 2026: research book, paper only, never live
            self._paper_chain_scalp = PaperChainScalp(path=self.data_dir / CHAIN_SCALP_LEDGER,
                                                      lot_size=self._nifty_option_lot())
        if paper_stretch_060_enabled():  # operator's call 29 Nov 2026: paper watch book, never live
            self._paper_stretch_060 = PaperStretch060(path=self.data_dir / STRETCH_060_LEDGER,
                                                      lot_size=self._nifty_option_lot())
        if paper_llm_buy_v2_enabled():  # operator's call 28 Nov 2026: a fresh LLM buyer, paper only, never live
            from atlas_lite.day_live_flag import OnOffFlag as _V2Flag

            self._paper_llm_buy_v2 = PaperLlmBuyV2(path=self.data_dir / LLM_BUY_V2_LEDGER, lot_size=self._nifty_option_lot(),
                                                   decider=V2Decider(read_llm_credentials()),
                                                   paper_flag=_V2Flag(self.data_dir / LLM_BUY_V2_PAPER_FLAG))
        if paper_llm_buy_v3_enabled():  # operator's call 3 Dec 2026: Gemini 3.1 Pro all day, paper only, never live
            from atlas_lite.day_live_flag import OnOffFlag as _V3Flag

            self._paper_llm_buy_v3 = PaperLlmBuyV3(path=self.data_dir / LLM_BUY_V3_LEDGER, lot_size=self._nifty_option_lot(),
                                                   decider=V3Decider(read_llm_credentials()),
                                                   paper_flag=_V3Flag(self.data_dir / LLM_BUY_V3_PAPER_FLAG))
        if paper_long_straddle_tp20_enabled():
            self._paper_long_str_tp20 = PaperLongStraddle(
                path=self.data_dir / LONG_STRADDLE_TP20_LEDGER, lot_size=self._nifty_option_lot(),
                strategy=LONG_STRADDLE_TP20_STRATEGY, name="Long straddle +20% TP",
                take_profit=LONG_STRADDLE_TP20_TP, retired=LONG_STRADDLE_RETIRED,
            )
            self._log.info(
                "long_straddle_tp20 paper book qty %d (09:16 straddle, resting +20%% take-profit, else 13:00)",
                self._paper_long_str_tp20.qty,
            )
        for name, cfg in LONG_STRADDLE_VARIANTS.items():
            if paper_long_straddle_variant_enabled(name):
                self._paper_long_str_variants[name] = PaperLongStraddle(
                    path=self.data_dir / cfg["ledger"], lot_size=self._nifty_option_lot(),
                    strategy=name, name=cfg["name"], retired=LONG_STRADDLE_RETIRED, **cfg["kwargs"],
                )
        if self._paper_long_str_variants:
            self._log.info("long straddle exit variants (paper): %s", ", ".join(self._paper_long_str_variants))
        if paper_weekly_sell_enabled():
            lot = self._nifty_option_lot()
            for name, cfg in WEEKLY_SELL_BOOKS.items():
                self._paper_weekly[name] = PaperWeeklySell(
                    path=self.data_dir / cfg["ledger"], strategy=name, wing_pct=cfg["wing_pct"], lot_size=lot,
                    sessions=cfg.get("sessions", WEEKLY_SELL_SESSIONS), width_pts=cfg.get("width_pts"),
                    retired=WEEKLY_SELL_RETIRED,
                )
            self._log.info("weekly option-selling paper books: %s (qty %d, no live orders)", ", ".join(self._paper_weekly), lot)
        if paper_expiry_sell_enabled():
            for name, cfg in EXPIRY_SELL_BOOKS.items():
                common = dict(
                    path=self.data_dir / cfg["ledger"], strategy=name, sessions=cfg["sessions"], dist=cfg["dist"],
                    wing_pct=cfg["wing_pct"], stop=cfg["stop"], min_vix=cfg["min_vix"],
                    lot_size=self._index_option_lot(cfg["index"]), name=cfg["name"], retired=cfg.get("retired", False),
                    **{k: cfg[k] for k in ("entry_at", "entry_closed", "exit_at") if k in cfg},
                    **({"skip_expiries": tuple(cfg["skip_expiries"])} if cfg.get("skip_expiries") else {}),
                )
                if cfg.get("kind") == "daily":  # non-expiry days, closed the same day
                    self._paper_expiry[name] = PaperDailySell(
                        **common, target_premium=cfg.get("target_premium"), day_stop_rs=cfg.get("day_stop_rs"))
                else:
                    self._paper_expiry[name] = PaperExpirySell(**common)
            self._log.info("expiry-week selling paper books: %s (no live orders)", ", ".join(self._paper_expiry))
        if self._paper_expiry and expiry_dry_run_enabled():
            # Same-day expiry books: the Kite orders a live book would send are built and logged, never sent.
            self._expiry_dry_run = ExpiryDryRun(self.data_dir / EXPIRY_DRY_RUN_LEDGER, margin_fn=self._kite_basket_margin)
            for name in DRY_RUN_BOOKS & set(self._paper_expiry):
                self._paper_expiry[name].on_event = lambda ev, n=name: self._expiry_dry_event(n, ev)
            self._log.info("expiry dry-run orders (never sent): %s", ", ".join(sorted(DRY_RUN_BOOKS & set(self._paper_expiry))))
        if paper_factor_enabled():
            lot = self._nifty_option_lot()
            self._paper_factor = PaperFactor(path=self.data_dir / FACTOR_LEDGER, lot_size=lot)
            self._log.info(
                "factor_paper book qty=%d (trend %g pt, separate ledger, no live orders)",
                self._paper_factor.lots * lot,
                self._paper_factor.trend_pts,
            )

        self._agent_gates = AgentGateStore(self.data_dir / "agent_gates.json")
        if agent_enabled() and not AGENT_RETIRED:
            self._agent = AgentAdvisor(
                data_dir=self.data_dir,
                gates=self._agent_gates,
                get_context=self._agent_market_context,
                get_paper=self.paper_snapshot,
                get_trades=lambda limit: self.list_paper_trades(limit=limit),
                propose_entry=self._agent_propose_entry,
                propose_exit=self._agent_propose_exit,
                tape_ready=self._agent_tape_ready,
                credentials=read_llm_credentials(),
                get_book=lambda: self.book,
            )

        self._tasks = [
            asyncio.create_task(self._maintenance_loop()),
            asyncio.create_task(self._iv_greeks_loop()),
            asyncio.create_task(self._seed_iv_history_if_needed()),
            asyncio.create_task(self._book_policy_loop()),
        ]
        if self._recorder is not None:
            self._tasks.append(asyncio.create_task(self._record_loop()))
            self._tasks.append(asyncio.create_task(self._openvol_loop()))
        if self._paper is not None:
            self._tasks.append(asyncio.create_task(self._paper_loop()))
        if self._paper_vwap is not None:
            self._tasks.append(asyncio.create_task(self._paper_vwap_loop()))
        if self._paper_short is not None:
            self._tasks.append(asyncio.create_task(self._paper_short_loop()))
        if self._paper_skew is not None:
            self._tasks.append(asyncio.create_task(self._paper_skew_loop()))
        if self._paper_lic is not None:
            self._tasks.append(asyncio.create_task(self._paper_lic_loop()))
        if self._paper_theta is not None:
            self._tasks.append(asyncio.create_task(self._paper_theta_loop()))
        if self._paper_short_ic is not None:
            self._tasks.append(asyncio.create_task(self._paper_short_ic_loop()))
        if self._paper_scalp is not None:
            self._tasks.append(asyncio.create_task(self._paper_scalp_loop()))
        if self._paper_combo is not None:
            self._tasks.append(asyncio.create_task(self._paper_combo_loop()))
        if self._paper_ict is not None:
            self._tasks.append(asyncio.create_task(self._paper_ict_loop()))
        if self._paper_agent is not None:
            self._tasks.append(asyncio.create_task(self._paper_agent_loop()))
        if self._paper_ai_agent is not None:
            self._tasks.append(asyncio.create_task(self._paper_ai_agent_loop()))
        if self._paper_factor is not None:
            self._tasks.append(asyncio.create_task(self._paper_factor_loop()))
        if self._paper_weekly or self._paper_expiry:
            self._tasks.append(asyncio.create_task(self._paper_weekly_loop()))
        if self._paper_v3 is not None or self._paper_v3_variants:
            self._tasks.append(asyncio.create_task(self._paper_v3_loop()))
        if self._paper_long_str is not None or self._paper_long_str_tp20 is not None or self._paper_long_str_variants:
            self._tasks.append(asyncio.create_task(self._paper_long_straddle_loop()))
        if self._llm_buyer is not None:
            self._tasks.append(asyncio.create_task(self._llm_buyer_loop(self._llm_buyer)))
        if self._paper_g2t10 is not None:
            self._tasks.append(asyncio.create_task(self._paper_g2t10_loop(self._paper_g2t10)))
        if self._paper_model_vote is not None:  # same loop and feed as G2T10 (today's 1-minute bars, ATM symbols)
            self._tasks.append(asyncio.create_task(self._paper_g2t10_loop(self._paper_model_vote)))
        if self._paper_model_vote_aggr is not None:
            self._tasks.append(asyncio.create_task(self._paper_g2t10_loop(self._paper_model_vote_aggr)))
        if self._paper_darvas_st is not None:
            self._tasks.append(asyncio.create_task(self._paper_g2t10_loop(self._paper_darvas_st)))
        if self._paper_supertrend_1m is not None:
            self._tasks.append(asyncio.create_task(self._paper_g2t10_loop(self._paper_supertrend_1m)))
        if self._paper_size_colour is not None:
            self._tasks.append(asyncio.create_task(self._paper_g2t10_loop(self._paper_size_colour)))
        if self._paper_vol_buy is not None:
            self._tasks.append(asyncio.create_task(self._paper_g2t10_loop(self._paper_vol_buy)))
        if self._paper_us_fade is not None:  # same loop (ATM symbols); the US figure is fetched in its own thread
            self._tasks.append(asyncio.create_task(self._paper_g2t10_loop(self._paper_us_fade)))
        if self._paper_stretch is not None:  # same loop and feed (today's 1-minute bars, ATM symbols)
            self._tasks.append(asyncio.create_task(self._paper_g2t10_loop(self._paper_stretch)))
        if self._paper_stretch_060 is not None:
            self._tasks.append(asyncio.create_task(self._paper_g2t10_loop(self._paper_stretch_060)))
        if self._paper_chain_scalp is not None:
            self._tasks.append(asyncio.create_task(self._chain_scalp_loop(self._paper_chain_scalp)))
        if self._paper_llm_buy_v2 is not None:  # same loop and feed, plus yesterday's OHLC; the LLM call runs in a thread
            self._tasks.append(asyncio.create_task(self._paper_g2t10_loop(self._paper_llm_buy_v2)))
        if self._paper_llm_buy_v3 is not None:  # same loop and feed as V2 (plus yesterday's OHLC); LLM call in a thread
            self._tasks.append(asyncio.create_task(self._paper_g2t10_loop(self._paper_llm_buy_v3)))
        if self._agent is not None:
            self._tasks.append(asyncio.create_task(self._agent_loop()))

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        if self.ticker:
            await self.ticker.stop()
        # Save bars for all notebooks
        for nb_id in NOTEBOOK_IDS:
            nb = self.notebooks.get(nb_id)
            if nb and nb.bar_builder:
                bars_path = self.data_dir / nb.config.bars_file
                save_bars(bars_path, nb.bar_builder)
        await self.rest.close()

    def _today(self) -> str:
        return datetime.now(IST).strftime("%Y-%m-%d")

    async def _notify_kite_auth_error(self) -> None:
        """On 403: refresh_token if we have one, else reload kite_credentials from disk."""
        now = time.monotonic()
        if now - self._last_kite_auth_attempt_at < AUTH_RECOVER_COOLDOWN_S:
            return
        self._last_kite_auth_attempt_at = now
        if await self._try_refresh_kite_token():
            await self._reseed_adx_after_auth_ok()
            return
        await self._try_recover_kite_credentials()
        if not self._kite_auth_error:
            await self._reseed_adx_after_auth_ok()

    async def _reseed_adx_after_auth_ok(self) -> None:
        try:
            await self._maybe_reseed_adx_bars()
        except Exception as exc:  # noqa: BLE001
            self._log.warning("ADX reseed after Kite auth restore failed: %s", exc)

    async def _apply_live_kite_credentials(self, api_key: str, access_token: str) -> None:
        self.rest.update_credentials(api_key, access_token)
        if self.ticker is not None:
            await self.ticker.stop()
            self.ticker.update_credentials(api_key, access_token)
            self.ticker.set_symbols(self.token_map)
            self.ticker.start()
        self._kite_auth_error = ""

    async def _try_refresh_kite_token(self) -> bool:
        """Use stored refresh_token to mint a new access_token without a browser login."""
        async with self._credentials_lock:
            try:
                raw = json.loads(self.credentials_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return False
            if not isinstance(raw, dict):
                return False
            refresh = str(raw.get("refresh_token") or "").strip()
            secret = str(raw.get("api_secret") or "").strip()
            if not refresh or not secret:
                return False
            try:
                session = await self.rest.renew_access_token(secret, refresh)
            except Exception as exc:  # noqa: BLE001
                self._log.warning("Kite refresh_token failed: %s", exc)
                return False
            new_token = str(session.get("access_token") or "").strip()
            if not new_token:
                return False
            raw["access_token"] = new_token
            if session.get("refresh_token"):
                raw["refresh_token"] = session["refresh_token"]
            try:
                self.credentials_path.write_text(
                    json.dumps(raw, indent=2) + "\n", encoding="utf-8"
                )
            except OSError as exc:
                self._log.warning("Could not persist refreshed access_token: %s", exc)
            await self._apply_live_kite_credentials(
                str(raw.get("api_key") or self.rest.api_key),
                new_token,
            )
            self._log.info("Kite access_token renewed via refresh_token")
            return True

    async def _try_recover_kite_credentials(self) -> None:
        async with self._credentials_lock:
            try:
                api_key, access_token = read_kite_credentials(self.credentials_path)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                self._kite_auth_error = (
                    "Kite access token expired — run: python3 scripts/kite_get_access_token.py"
                )
                self._log.warning("Kite credential reload failed: %s", exc)
                return

            if access_token == self.rest.access_token:
                # Same token: Kite may have started accepting it (seen 4 Nov: a fresh login's token was
                # refused for an hour, then worked) - ask Kite before keeping the banner up.
                try:
                    await self.rest.check_session()
                except Exception:  # noqa: BLE001
                    pass
                else:
                    if self._kite_auth_error:
                        self._log.info("Kite session works again with the same token — auth error cleared")
                    self._kite_auth_error = ""
                    return
                self._kite_auth_error = (
                    "Kite access token expired — update kite_credentials on disk "
                    "(python3 scripts/kite_get_access_token.py)"
                )
                self._log.warning(self._kite_auth_error)
                return

            self._log.info("Kite credentials changed on disk — reloading REST + WS")
            await self._apply_live_kite_credentials(api_key, access_token)

            try:
                await self.rest.check_session()
            except Exception as exc:  # noqa: BLE001
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status == 403:
                    self._kite_auth_error = (
                        "Kite access token expired — run: python3 scripts/kite_get_access_token.py"
                    )
                else:
                    self._kite_auth_error = f"Kite API error after reload: {exc}"
                self._log.warning(self._kite_auth_error)
                return

            self._log.info("Kite session restored from reloaded credentials")

    async def _verify_kite_session(self) -> None:
        try:
            await self.rest.check_session()
            self._kite_auth_error = ""
        except Exception as exc:  # noqa: BLE001
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status == 403:
                if await self._try_refresh_kite_token():
                    try:
                        await self.rest.check_session()
                        self._kite_auth_error = ""
                        return
                    except Exception:  # noqa: BLE001
                        pass
                self._kite_auth_error = (
                    "Kite access token expired — run: python3 scripts/kite_get_access_token.py"
                )
            else:
                self._kite_auth_error = f"Kite API error: {exc}"
            self._log.warning(self._kite_auth_error)

    async def _load_instrument_universe(self) -> None:
        today = self._today()
        meta_path = self.data_dir / NFO_INSTRUMENTS_META
        meta = self._read_instruments_meta(meta_path)
        files_meta = dict(meta.get("files") or {})
        dirty = False

        async def load_one(exchange: str, filename: str, *, required: bool = True) -> str:
            nonlocal dirty
            path = self.data_dir / filename
            if path.is_file() and files_meta.get(filename) == today:
                self._log.info("instruments cache hit %s day=%s", exchange, today)
                return path.read_text(encoding="utf-8")
            try:
                csv = await self.rest.instruments_csv(exchange)
            except Exception as exc:  # noqa: BLE001
                if required:
                    raise
                self._log.warning("instruments %s unavailable: %s", exchange, exc)
                return ""
            path.write_text(csv, encoding="utf-8")
            files_meta[filename] = today
            dirty = True
            self._log.info(
                "instruments cache refreshed %s day=%s bytes=%d", exchange, today, len(csv)
            )
            return csv

        nfo_csv = await load_one("NFO", NFO_INSTRUMENTS_FILE)
        nse_csv = await load_one("NSE", NSE_INSTRUMENTS_FILE)
        bse_csv = await load_one("BSE", BSE_INSTRUMENTS_FILE)
        bfo_csv = await load_one("BFO", BFO_INSTRUMENTS_FILE, required=False)
        mcx_csv = await load_one("MCX", MCX_INSTRUMENTS_FILE, required=False)
        if dirty:
            meta["day"] = today
            meta["files"] = files_meta
            meta["fetched_at_ms"] = int(time.time() * 1000)
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        self._instrument_csvs = [nfo_csv, nse_csv, bse_csv]
        if bfo_csv:
            self._instrument_csvs.append(bfo_csv)
        # MCX is kept out of the option/IV code paths: only the header strip's futures resolve and stream from it.
        watch_csvs = self._instrument_csvs + ([mcx_csv] if mcx_csv else [])
        self._token_index = build_symbol_token_index(watch_csvs)
        self._instruments_day = today
        self._header_watch = resolve_header_watch(HEADER_WATCHLIST, watch_csvs)
        
        # Initialize NIFTY notebook
        nifty_cfg = get_notebook("nifty")
        nifty_universe = parse_fo_csv(
            nfo_csv,
            name="NIFTY",
            exchange=nifty_cfg.exchange,
            fut_segment=nifty_cfg.fut_segment,
            strike_step=nifty_cfg.strike_step,
            hysteresis_pts=nifty_cfg.hysteresis_pts,
        )
        nifty_nb = NotebookRuntime(config=nifty_cfg, universe=nifty_universe, fo_csv=nfo_csv)
        nifty_nb.next_universe = parse_next_option_universe(nfo_csv, nifty_universe)
        nifty_nb.chain_cache = full_chain_symbols(nifty_universe, nfo_csv)
        if nifty_nb.next_universe:
            self._log.info(
                "NIFTY next-week expiry=%s",
                nifty_nb.next_universe.expiry,
            )
        nifty_nb.bar_builder = load_bars(self.data_dir / nifty_cfg.bars_file, nifty_cfg.symbol)
        nifty_nb.bar_builder.drop_non_session_bars()
        self.notebooks["nifty"] = nifty_nb
        
        # Initialize SENSEX notebook (disable if BFO missing)
        sensex_cfg = get_notebook("sensex")
        sensex_nb = NotebookRuntime(config=sensex_cfg, enabled=False)
        if bfo_csv:
            try:
                sensex_universe = parse_fo_csv(
                    bfo_csv,
                    name="SENSEX",
                    exchange=sensex_cfg.exchange,
                    fut_segment=sensex_cfg.fut_segment,
                    strike_step=sensex_cfg.strike_step,
                    hysteresis_pts=sensex_cfg.hysteresis_pts,
                )
                sensex_nb.universe = sensex_universe
                sensex_nb.fo_csv = bfo_csv
                sensex_nb.chain_cache = full_chain_symbols(sensex_universe, bfo_csv)
                sensex_nb.bar_builder = load_bars(self.data_dir / sensex_cfg.bars_file, sensex_cfg.symbol)
                sensex_nb.bar_builder.drop_non_session_bars()
                sensex_nb.enabled = True
            except Exception as exc:  # noqa: BLE001
                self._log.warning("SENSEX notebook disabled (BFO parse failed): %s", exc)
        else:
            self._log.warning("SENSEX notebook disabled (BFO instruments unavailable)")
        self.notebooks["sensex"] = sensex_nb

    @staticmethod
    def _read_instruments_meta(meta_path: Path) -> dict[str, Any]:
        if not meta_path.is_file():
            return {}
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError):
            return {}

    async def _try_load_instruments_csv(self, exchange: str, filename: str) -> str:
        try:
            return await self._load_instruments_csv(exchange, filename)
        except Exception as exc:  # noqa: BLE001
            self._log.warning("instruments %s unavailable: %s", exchange, exc)
            return ""

    async def _load_instruments_csv(self, exchange: str, filename: str) -> str:
        """Single-file load (reload path). Universe bootstrap uses the batched loader."""
        path = self.data_dir / filename
        meta_path = self.data_dir / NFO_INSTRUMENTS_META
        today = self._today()
        meta = self._read_instruments_meta(meta_path)
        files = dict(meta.get("files") or {})
        if path.is_file() and files.get(filename) == today:
            self._log.info("instruments cache hit %s day=%s", exchange, today)
            return path.read_text(encoding="utf-8")
        csv = await self.rest.instruments_csv(exchange)
        path.write_text(csv, encoding="utf-8")
        files[filename] = today
        meta["day"] = today
        meta["files"] = files
        meta["fetched_at_ms"] = int(time.time() * 1000)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self._log.info("instruments cache refreshed %s day=%s bytes=%d", exchange, today, len(csv))
        return csv
    async def _bootstrap_iv_inputs(self, nb_id: str = "nifty") -> tuple[float | None, float | None]:
        """ATM IV + India VIX for IVP bootstrap scale (greeks, else BS from LTP)."""
        nb = self.notebooks.get(nb_id)
        if not nb or not nb.universe:
            return None, None
        atm_iv = nb.cached_atm_greeks_iv
        vix_live = quote_ltp(self.book.get(VIX_SYMBOLS[0])) if VIX_SYMBOLS else None
        if atm_iv is not None and vix_live is not None:
            return atm_iv, vix_live
        if not self._instrument_csvs:
            return atm_iv, vix_live
        try:
            raw = await self.rest.quote([nb.config.symbol, *VIX_SYMBOLS])
            quotes = normalize_quote_map(raw if isinstance(raw, dict) else {})
            vix_live = vix_live or quote_ltp(quotes.get(VIX_SYMBOLS[0]))
            spot = quote_ltp(quotes.get(nb.config.symbol))
            if spot is not None:
                legs = resolve_atm_legs(nb.universe, spot)
                chain_raw = await self.rest.quote([legs.ce_symbol, legs.pe_symbol])
                chain_q = normalize_quote_map(chain_raw if isinstance(chain_raw, dict) else {})
                ce_row = chain_q.get(legs.ce_symbol)
                pe_row = chain_q.get(legs.pe_symbol)
                ce = ce_row if isinstance(ce_row, dict) else None
                pe = pe_row if isinstance(pe_row, dict) else None
                # Quotes often omit greeks — fall back to BS IV from LTP for scale.
                fetched = resolve_atm_iv(ce, pe, spot, legs.strike, nb.universe.expiry)
                if fetched is not None:
                    atm_iv = fetched
                    if atm_greeks_iv(ce, pe) is not None:
                        nb.cached_atm_greeks_iv = fetched
                        nb.cached_atm_greeks_strike = legs.strike
        except Exception as exc:  # noqa: BLE001
            self._log.warning("%s IVP bootstrap IV fetch failed: %s", nb_id.upper(), exc)
        return atm_iv, vix_live

    async def _seed_iv_history_if_needed(self) -> None:
        if self._iv_history_seeded:
            return
        try:
            atm_iv, vix_live = await self._bootstrap_iv_inputs()
            samples = await ensure_iv_history(
                self.rest,
                self._instrument_csvs,
                self.data_dir,
                symbol=NIFTY_SYMBOL,
                atm_iv=atm_iv,
                vix_live=vix_live,
            )
            self.iv_history = load_iv_history(self.data_dir / IVP_HISTORY_FILE)
            self._iv_history_seeded = True
            self._log.info(
                "IVP history ready samples=%d source=atm_iv live_iv=greeks_or_black76",
                samples,
            )
        except Exception as exc:  # noqa: BLE001
            self._log.warning("IVP history backfill failed: %s", exc)

    async def _refresh_iv_history_if_stale(self) -> None:
        """Refresh IVP history for all enabled notebooks."""
        try:
            # NIFTY IVP history
            removed = prune_weekend_iv_samples(self.data_dir, NIFTY_SYMBOL)
            if removed:
                self._log.info("NIFTY IVP history pruned weekend samples=%d", removed)
            if needs_iv_history_rebuild(self.data_dir, NIFTY_SYMBOL):
                atm_iv, vix_live = await self._bootstrap_iv_inputs("nifty")
                samples = await ensure_iv_history(
                    self.rest,
                    self._instrument_csvs,
                    self.data_dir,
                    symbol=NIFTY_SYMBOL,
                    atm_iv=atm_iv,
                    vix_live=vix_live,
                )
            else:
                nifty_nb = self.notebooks.get("nifty")
                iv = nifty_nb.cached_atm_greeks_iv if nifty_nb else None
                if iv is None and nifty_nb and nifty_nb.atm and nifty_nb.universe:
                    iv = self._resolve_live_iv(
                        nifty_nb,
                        self.book.get(nifty_nb.atm.ce_symbol),
                        self.book.get(nifty_nb.atm.pe_symbol),
                        self._spot(nifty_nb),
                        nifty_nb.atm.strike,
                        nifty_nb.universe.expiry,
                    )
                if iv is not None:
                    await record_eod_atm_iv_if_due(
                        self.data_dir,
                        NIFTY_SYMBOL,
                        iv,
                    )
                samples = iv_sample_count(
                    load_iv_history(self.data_dir / IVP_HISTORY_FILE),
                    NIFTY_SYMBOL,
                )
            
            # SENSEX IVP history (same file, keyed by SENSEX_SYMBOL)
            sensex_nb = self.notebooks.get("sensex")
            if sensex_nb and sensex_nb.enabled:
                removed_sensex = prune_weekend_iv_samples(self.data_dir, SENSEX_SYMBOL)
                if removed_sensex:
                    self._log.info("SENSEX IVP history pruned weekend samples=%d", removed_sensex)
                if needs_iv_history_rebuild(self.data_dir, SENSEX_SYMBOL):
                    atm_iv_sensex, vix_sensex = await self._bootstrap_iv_inputs("sensex")
                    # Bootstrap if samples missing; else skip for v1
                    if atm_iv_sensex is not None:
                        await ensure_iv_history(
                            self.rest,
                            self._instrument_csvs,
                            self.data_dir,
                            symbol=SENSEX_SYMBOL,
                            atm_iv=atm_iv_sensex,
                            vix_live=vix_sensex,
                        )
                else:
                    iv_sensex = sensex_nb.cached_atm_greeks_iv
                    if iv_sensex is None and sensex_nb.atm and sensex_nb.universe:
                        iv_sensex = self._resolve_live_iv(
                            sensex_nb,
                            self.book.get(sensex_nb.atm.ce_symbol),
                            self.book.get(sensex_nb.atm.pe_symbol),
                            self._spot(sensex_nb),
                            sensex_nb.atm.strike,
                            sensex_nb.universe.expiry,
                        )
                    if iv_sensex is not None:
                        await record_eod_atm_iv_if_due(
                            self.data_dir,
                            SENSEX_SYMBOL,
                            iv_sensex,
                        )
            
            self.iv_history = load_iv_history(self.data_dir / IVP_HISTORY_FILE)
            self._iv_history_seeded = True
            self._log.info("IVP history refreshed")
        except Exception as exc:  # noqa: BLE001
            self._log.warning("IVP history refresh failed: %s", exc)

    async def _reload_instruments_if_needed(self) -> None:
        today = self._today()
        if self._instruments_day == today and self.notebooks:
            return
        # Capture old expiries for all notebooks
        old_expiries = {
            nb_id: nb.universe.expiry if nb.universe else None
            for nb_id, nb in self.notebooks.items()
        }
        await self._load_instrument_universe()
        # Reset ATM cache if expiry changed for any notebook
        for nb_id, nb in self.notebooks.items():
            old_exp = old_expiries.get(nb_id)
            if nb.universe and old_exp != nb.universe.expiry:
                nb.last_atm_strike = None
                nb.cached_atm_greeks_iv = None
                nb.cached_atm_greeks_strike = None
                nb.atm = None
                self._log.info(
                    "%s instruments refreshed expiry=%s strikes=%d",
                    nb_id.upper(),
                    nb.universe.expiry,
                    len(nb.chain_cache[0]) if nb.chain_cache else 0,
                )
        self._sync_subscriptions(force=True)

    def _last_bar_day(self, nb: NotebookRuntime) -> str | None:
        if not nb.bar_builder or not nb.bar_builder.bars:
            return None
        return str(nb.bar_builder.bars[-1].get("t") or "")[:10] or None

    def _apply_kite_bar_authority(
        self,
        nb: NotebookRuntime,
        candles: list[list[Any]],
        *,
        window_floor: str,
        tail_from: str | None = None,
    ) -> tuple[int, int]:
        """Merge Kite OHLC then drop orphans so ADX/ATR match Kite charts."""
        if not nb.bar_builder:
            return 0, 0
        merged = nb.bar_builder.merge_kite_candles(candles)
        if tail_from:
            synced = nb.bar_builder.drop_closed_bars_not_in_kite(
                candles,
                range_from=tail_from,
            )
        else:
            synced = nb.bar_builder.sync_closed_bars_from_kite(
                candles,
                window_floor=window_floor,
            )
        trimmed = self._trim_bars_to_kite_window(nb)
        return merged, synced + trimmed

    def _trim_bars_to_kite_window(self, nb: NotebookRuntime, when: datetime | None = None) -> int:
        """Keep only bars inside the same rolling window as Kite historical fetches."""
        if not nb.bar_builder:
            return 0
        floor = kite_adx_window_start(when or datetime.now(IST), days=ADX_REST_DAYS)
        dropped = nb.bar_builder.drop_bars_before(floor)
        if dropped:
            self._log.info("%s ADX bars trimmed before %s dropped=%d", nb.id.upper(), floor, dropped)
        return dropped

    def _rebuild_kite_adx_bars(self, nb: NotebookRuntime, candles: list[list[Any]]) -> None:
        """ADX/ATR use Kite REST bars only — never WS tick-built OHLC."""
        bars = bars_from_kite_candles(candles, include_forming=True)
        # Skip rev bump when the payload is unchanged (tail refresh every ~5s).
        if bars == nb.kite_adx_bars:
            return
        nb.kite_adx_bars = bars
        nb.kite_adx_rev += 1

    def _adx_bars_fresh(self, nb: NotebookRuntime) -> bool:
        if not nb.bar_builder or len(nb.bar_builder.bars) < MIN_BARS_FOR_ADX:
            return False
        return self._last_bar_day(nb) == self._today()

    async def _seed_adx_bars_from_kite(self, nb: NotebookRuntime) -> None:
        """REST fetch of notebook's 1m candles (Kite chart OHLC — authoritative for ADX/ATR)."""
        if not nb.bar_builder:
            return
        token = lookup_token(self._token_index, nb.config.symbol)
        if token is None:
            return
        now = datetime.now(IST)
        frm = (now - timedelta(days=ADX_REST_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
        to = now.strftime("%Y-%m-%d %H:%M:%S")
        candles = await self.rest.historical_minute(token, from_date=frm, to_date=to)
        today = self._today()
        if not candles:
            # Empty during cash session: leave latch unset so we retry until Kite has bars.
            # Off-session / weekend fetches are skipped in _maybe_reseed / tail refresh.
            dropped = nb.bar_builder.drop_non_session_bars()
            if dropped:
                save_bars(self.data_dir / nb.config.bars_file, nb.bar_builder)
            self._log.info(
                "%s ADX bars seed empty from Kite day=%s dropped_off_session=%d",
                nb.id.upper(),
                today,
                dropped,
            )
            return
        nb.adx_kite_seed_day = today
        # Preserve in-progress WS minute across full reseed.
        live_key = nb.bar_builder._current_key
        live_o = nb.bar_builder._open
        live_h = nb.bar_builder._high
        live_l = nb.bar_builder._low
        live_c = nb.bar_builder._close
        live_v = nb.bar_builder._volume
        live_sv = nb.bar_builder._session_vol
        live_oi = nb.bar_builder._oi
        builder = MinuteBarBuilder(symbol=nb.config.symbol)
        floor = kite_adx_window_start(now, days=ADX_REST_DAYS)
        builder.sync_closed_bars_from_kite(candles, window_floor=floor)
        if live_key and live_c is not None and live_key > (builder.last_bar_minute() or ""):
            builder._current_key = live_key
            builder._open = live_o
            builder._high = live_h
            builder._low = live_l
            builder._close = live_c
            builder._volume = live_v
            builder._session_vol = live_sv
            builder._oi = live_oi
        nb.bar_builder = builder
        nb.bar_builder.drop_non_session_bars()
        self._rebuild_kite_adx_bars(nb, candles)
        await self._attach_fut_volume(nb, frm, to)
        nb.adx_bars_day = today
        save_bars(self.data_dir / nb.config.bars_file, nb.bar_builder)
        self._log.info(
            "%s ADX bars seeded from Kite closed=%d symbol=%s",
            nb.id.upper(),
            len(nb.bar_builder.bars),
            nb.config.symbol,
        )

    async def _seed_adx_bars_if_needed(self, nb: NotebookRuntime) -> None:
        if not nb.bar_builder:
            return
        today = self._today()
        # One successful Kite historical seed per IST day.
        if nb.adx_kite_seed_day == today:
            dropped = nb.bar_builder.drop_non_session_bars()
            trimmed = self._trim_bars_to_kite_window(nb)
            nb.adx_bars_day = today
            if dropped or trimmed:
                save_bars(self.data_dir / nb.config.bars_file, nb.bar_builder)
            self._log.info(
                "%s ADX bars cache hit bars=%d day=%s kite_seed=%s dropped_off_session=%d trimmed=%d",
                nb.id.upper(),
                nb.bar_builder.bar_count(),
                nb.adx_bars_day,
                nb.adx_kite_seed_day,
                dropped,
                trimmed,
            )
            return
        if not in_adx_seed_window(datetime.now(IST)):
            # After hours / weekend: skip normal seed so we do not day-latch empty
            # overnight and miss the 09:15 fill. Exception: cold start with too few
            # bars (new notebook like SENSEX) — pull Kite history once so chart/ADX work.
            cold = nb.bar_builder.bar_count() < MIN_BARS_FOR_ADX and len(nb.kite_adx_bars) < MIN_BARS_FOR_ADX
            if not cold:
                dropped = nb.bar_builder.drop_non_session_bars()
                if dropped:
                    save_bars(self.data_dir / nb.config.bars_file, nb.bar_builder)
                self._log.info(
                    "%s ADX bars seed skipped off-session day=%s dropped_off_session=%d",
                    nb.id.upper(),
                    today,
                    dropped,
                )
                return
            self._log.info(
                "%s ADX cold-start seed off-session bars=%d",
                nb.id.upper(),
                nb.bar_builder.bar_count(),
            )
        await self._seed_adx_bars_from_kite(nb)

    async def _maybe_reseed_adx_bars(self) -> None:
        """Re-seed once per IST day from Kite for all enabled notebooks."""
        today = self._today()
        for nb in self.notebooks.values():
            if not nb.enabled:
                continue
            if nb.adx_kite_seed_day == today:
                continue
            if not in_adx_seed_window(datetime.now(IST)):
                cold = (
                    nb.bar_builder is not None
                    and nb.bar_builder.bar_count() < MIN_BARS_FOR_ADX
                    and len(nb.kite_adx_bars) < MIN_BARS_FOR_ADX
                )
                if not cold:
                    if nb.bar_builder:
                        dropped = nb.bar_builder.drop_non_session_bars()
                        if dropped:
                            save_bars(self.data_dir / nb.config.bars_file, nb.bar_builder)
                    continue
            await self._seed_adx_bars_if_needed(nb)
            self._refresh_adx_from_bars(nb)

    def _reset_session_if_new_day(self) -> None:
        today = self._today()
        if self.session.day != today:
            # Persist last VIX print as yesterday for theta-cliff RV filter.
            prev_vix = self.session.vix_last or self.session.vix_open
            if prev_vix is None and VIX_SYMBOLS:
                prev_vix = quote_ltp(self.book.get(VIX_SYMBOLS[0]))
            if self.session.day and prev_vix is not None and prev_vix > 0:
                save_vix_prev(
                    self.data_dir / VIX_PREV_FILE,
                    day=self.session.day,
                    vix=float(prev_vix),
                )
            self.session = SessionState(day=today)
        for nb in self.notebooks.values():
            if nb.session.day != today:
                nb.session = NotebookSession(day=today)

    def _load_iv_history(self) -> None:
        self.iv_history = load_iv_history(self.data_dir / IVP_HISTORY_FILE)

    def _ivp_samples(self) -> list[float]:
        return ivp_sample_values(self.iv_history, NIFTY_SYMBOL)

    def _greeks_iv(
        self,
        nb: NotebookRuntime,
        ce_row: dict[str, Any] | None,
        pe_row: dict[str, Any] | None,
    ) -> float | None:
        if (
            nb.atm is not None
            and nb.cached_atm_greeks_iv is not None
            and nb.cached_atm_greeks_strike == nb.atm.strike
        ):
            return nb.cached_atm_greeks_iv
        return atm_greeks_iv(ce_row, pe_row)

    def _resolve_live_iv(
        self,
        nb: NotebookRuntime,
        ce_row: dict[str, Any] | None,
        pe_row: dict[str, Any] | None,
        spot: float | None,
        strike: int | None,
        expiry: date | None,
    ) -> float | None:
        greeks_iv = self._greeks_iv(nb, ce_row, pe_row)
        if greeks_iv is not None:
            return greeks_iv
        return resolve_atm_iv(ce_row, pe_row, spot, strike, expiry)

    def _persist_bars_async(self, nb: NotebookRuntime) -> None:
        if not nb.bar_builder:
            return
        path = self.data_dir / nb.config.bars_file
        builder = nb.bar_builder
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            save_bars(path, builder)
            return
        loop.create_task(asyncio.to_thread(save_bars, path, builder))

    def _schedule_kite_adx_refresh(self, nb: NotebookRuntime) -> None:
        now = time.monotonic()
        if now - nb.adx_kite_fetch_at < ADX_KITE_FETCH_S:
            return
        nb.adx_kite_fetch_at = now
        self._schedule_adx_tail_refresh(nb)

    def _handle_tick(self, symbol: str, row: dict[str, Any]) -> None:
        self._enqueue_depth_tick(symbol, row)

        # Dispatch FUT volume/OI to owning notebook
        for nb_id, nb in self.notebooks.items():
            if nb.enabled and nb.universe and symbol == nb.universe.fut_symbol:
                if nb.bar_builder:
                    nb.bar_builder.ingest_volume(quote_volume(row))
                    nb.bar_builder.ingest_oi(quote_oi(row))
        
        # Dispatch spot tick to owning notebook for bars + ATM
        for nb_id, nb in self.notebooks.items():
            if not nb.enabled or not nb.universe or symbol != nb.config.symbol:
                continue
            ltp = quote_ltp(row)
            if nb.bar_builder and ltp is not None:
                finalized = nb.bar_builder.ingest(ltp)
                if finalized:
                    # Closed bar: persist + overwrite OHLC from Kite REST for chart parity.
                    nb.adx_live_at = 0.0
                    self._refresh_adx_from_bars(nb)
                    self._persist_bars_async(nb)
                    self._schedule_adx_tail_refresh(nb)
                else:
                    now = time.monotonic()
                    if now - nb.adx_live_at >= ADX_LIVE_REFRESH_S:
                        nb.adx_live_at = now
                        self._refresh_adx_from_bars(nb, purge=False)
                    self._schedule_kite_adx_refresh(nb)
            
            # Update ATM if needed
            spot = ltp
            if spot is None:
                continue
            ref = spot
            if nb.atm is not None:
                ce_ltp = quote_ltp(self.book.get(nb.atm.ce_symbol))
                pe_ltp = quote_ltp(self.book.get(nb.atm.pe_symbol))
                ref = atm_ref_price(spot, float(nb.atm.strike), ce_ltp, pe_ltp)
            legs = resolve_atm_legs(
                nb.universe,
                spot,
                current_strike=nb.last_atm_strike,
                ref_price=ref,
            )
            if nb.last_atm_strike == legs.strike:
                continue
            nb.last_atm_strike = legs.strike
            nb.atm = legs
            nb.cached_atm_greeks_iv = None
            nb.cached_atm_greeks_strike = None
            self._sync_subscriptions(force=True)

    def _spot(self, nb: NotebookRuntime | None = None) -> float | None:
        """Get spot LTP for a notebook (defaults to nifty for back-compat)."""
        if nb is None:
            nb = self.notebooks.get("nifty")
        if nb is None:
            return None
        return quote_ltp(self.book.get(nb.config.symbol))

    def _bootstrap_symbols(self) -> list[str]:
        """Bootstrap symbols: header watch + VIX + all enabled notebook FUT symbols."""
        watch = self._header_watch or list(HEADER_WATCHLIST)
        symbols = [item["symbol"] for item in watch if item.get("symbol")]
        symbols.extend(VIX_SYMBOLS)
        for nb in self.notebooks.values():
            if nb.enabled and nb.universe:
                symbols.append(nb.universe.fut_symbol)
        return list(dict.fromkeys(symbols))

    def _build_indices(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        watch = self._header_watch or list(HEADER_WATCHLIST)
        for item in watch:
            symbol = item.get("symbol") or ""
            row = self.book.get(symbol) if symbol else None
            ltp = quote_ltp(row)
            chg = quote_change_pct(row)
            chg_pts = quote_change_pts(row)
            entry: dict[str, Any] = {
                "id": item["id"],
                "label": item["label"],
                "group": item.get("group") or "index",
            }
            if symbol:
                entry["symbol"] = symbol
            if ltp is not None:
                entry["ltp"] = ltp
            if chg_pts is not None:
                entry["chg_pts"] = chg_pts
            if chg is not None:
                entry["chg_pct"] = chg
            out.append(entry)
        return out

    @staticmethod
    def _merge_live_tail(
        bars: list[dict[str, Any]], live: dict[str, Any] | None
    ) -> list[dict[str, Any]]:
        """Overlay the forming/last builder bar onto a Kite closed series (in place).

        Same-minute → replace; newer → append; older/empty → untouched. Shared by
        the LOCKED ADX series and the paper VWAP cache so both trade one series.
        """
        if not live:
            return bars
        live_ts = str(live.get("t") or "")
        if not live_ts:
            return bars
        if bars and bars[-1]["t"] == live_ts:
            bars[-1] = live
        elif not bars or live_ts > bars[-1]["t"]:
            bars.append(live)
        return bars

    def _kite_adx_series_bars(self, nb: NotebookRuntime) -> list[dict[str, Any]]:
        """Kite REST history + WS tick OHLC on the forming minute (matches Kite app).

        LOCKED: final Kite-parity bar series for ADX/ATR/DMI — do not alter.
        """
        if not nb.bar_builder:
            return []
        if not nb.kite_adx_bars:
            return nb.bar_builder.chart_bars()
        bars = [dict(b) for b in nb.kite_adx_bars]
        live_tail = nb.bar_builder.chart_bars()
        if not live_tail:
            return bars
        return self._merge_live_tail(bars, dict(live_tail[-1]))

    def _bars_for_chart(self, nb: NotebookRuntime, limit: int) -> list[dict[str, Any]]:
        """Bars for chart + DMI (Kite REST closed, WS forming)."""
        return self._kite_adx_series_bars(nb)[-max(1, limit) :]

    @staticmethod
    def _bar_minute_key(ts: Any) -> str:
        return str(ts or "").replace("T", " ")[:16]

    @staticmethod
    def _builder_volume_oi(nb: NotebookRuntime) -> dict[str, tuple[float, float]]:
        """FUT volume/OI by minute — index REST candles carry neither."""
        out: dict[str, tuple[float, float]] = {}
        builder = nb.bar_builder
        if not builder:
            return out
        for src in builder.bars:
            ts = FeedEngine._bar_minute_key(src.get("t"))
            if ts:
                out[ts] = (float(src.get("v") or 0), float(src.get("oi") or 0))
        live = builder.forming_or_last_bar()
        if live:
            ts = FeedEngine._bar_minute_key(live.get("t"))
            if ts:
                out[ts] = (float(live.get("v") or 0), float(live.get("oi") or 0))
        return out

    def _bar_dict_to_candle(
        self,
        bar: dict[str, Any],
        vol_oi: dict[str, tuple[float, float]] | None = None,
    ) -> dict[str, Any] | None:
        minute = self._bar_minute_key(bar.get("t"))
        try:
            t = datetime.strptime(minute, "%Y-%m-%d %H:%M").replace(tzinfo=IST)
        except ValueError:
            return None
        volume = float(bar.get("v") or 0)
        oi = float(bar.get("oi") or 0)
        if vol_oi:
            src = vol_oi.get(minute)
            if src:
                if volume <= 0 and src[0] > 0:
                    volume = src[0]
                if oi <= 0 and src[1] > 0:
                    oi = src[1]
        return {
            "time": int(t.timestamp()),
            "open": float(bar["o"]),
            "high": float(bar["h"]),
            "low": float(bar["l"]),
            "close": float(bar["c"]),
            "volume": volume,
            "oi": oi,
        }

    def candles(
        self,
        nb: str = "nifty",
        limit: int = 800,
        since: int | None = None,
    ) -> dict[str, Any]:
        """1-minute OHLC from Kite for a notebook (same bars as ADX/ATR).

        When ``since`` is set (unix seconds of the client's last bar), return
        only bars with time >= since so the forming candle can update without
        re-sending the full window.
        """
        from atlas_lite.metrics import wilder_dmi_series

        runtime = self.notebooks.get(nb)
        if not runtime or not runtime.enabled:
            return {"ok": False, "error": f"Notebook {nb} not enabled"}
        
        series = self._kite_adx_series_bars(runtime)
        vol_oi = self._builder_volume_oi(runtime)
        raw = series[-max(1, limit) :]
        bars: list[dict[str, Any]] = []
        for bar in raw:
            candle = self._bar_dict_to_candle(bar, vol_oi)
            if candle is not None:
                bars.append(candle)
        all_candles: list[dict[str, Any]] = []
        for bar in series:
            candle = self._bar_dict_to_candle(bar, vol_oi)
            if candle is not None:
                all_candles.append(candle)
        if all_candles:
            highs = [float(b["high"]) for b in all_candles]
            lows = [float(b["low"]) for b in all_candles]
            closes = [float(b["close"]) for b in all_candles]
            pdi, mdi, adx = wilder_dmi_series(highs, lows, closes)
            dmi_by_time: dict[int, dict[str, float]] = {}
            for idx, candle in enumerate(all_candles):
                if adx[idx] is None:
                    continue
                entry: dict[str, float] = {"adx": float(adx[idx])}
                if pdi[idx] is not None:
                    entry["pdi"] = float(pdi[idx])
                if mdi[idx] is not None:
                    entry["mdi"] = float(mdi[idx])
                dmi_by_time[int(candle["time"])] = entry
            for candle in bars:
                dmi = dmi_by_time.get(int(candle["time"]))
                if not dmi:
                    continue
                candle.update(dmi)
        delta = since is not None
        if delta:
            bars = [b for b in bars if int(b["time"]) >= int(since)]
        return {
            "ok": True,
            "symbol": runtime.config.symbol,
            "label": runtime.config.label,
            "bars": bars,
            "delta": delta,
        }

    def nifty_candles(
        self,
        limit: int = 800,
        since: int | None = None,
    ) -> dict[str, Any]:
        """NIFTY 50 1-minute OHLC (back-compat wrapper for candles("nifty"))."""
        return self.candles("nifty", limit=limit, since=since)

    def live_chart_bars(self, nb: str = "nifty", limit: int = 2) -> list[dict[str, Any]]:
        """Last 1m bars (including forming) for SSE chart paint."""
        return list(self.candles(nb, limit=max(1, limit)).get("bars") or [])

    def _structure_snapshot(self, now: datetime, nb_id: str = "nifty") -> dict[str, Any] | None:
        """Once-a-minute ATM wings + next-week ATM for later strategy research.
        Wings at 1, 2 and 5 strike steps (NIFTY 50/100/250, SENSEX 100/200/500). From 30 Nov 2026 (operator's call)
        also "chain": every strike within STRUCTURE_CHAIN_PCT of spot, as [strike, ce ltp, ce bid, ce ask, pe ltp,
        pe bid, pe ask] (columns in "chain_cols"), so replays never lose a held strike 150-200 pts from ATM (the
        9 Nov expiry-day replay missed a stop that way)."""
        nb = self.notebooks.get(nb_id)
        if not nb or not nb.enabled or not nb.universe or not nb.atm:
            return None
        atm = int(nb.atm.strike)
        step = int(nb.universe.strike_step)
        wings: dict[str, dict[str, Any]] = {}
        for pts in (step, 2 * step, 5 * step):
            for sign, key in ((-1, f"-{pts}"), (1, f"+{pts}")):
                strike = atm + sign * pts
                ce_sym = nb.universe.option_symbol(strike, "CE")
                pe_sym = nb.universe.option_symbol(strike, "PE")
                wings[key] = {
                    "strike": strike,
                    "ce_symbol": ce_sym,
                    "pe_symbol": pe_sym,
                    "ce": quote_ltp(self.book.get(ce_sym)),
                    "pe": quote_ltp(self.book.get(pe_sym)),
                }
        body: dict[str, Any] = {
            "ts": now.isoformat(timespec="seconds"),
            "day": now.strftime("%Y-%m-%d"),
            "hm": now.strftime("%H:%M"),
            "spot": self._spot(nb),
            "atm": atm,
            "expiry": nb.universe.expiry.isoformat(),
            "ce_symbol": nb.atm.ce_symbol,
            "pe_symbol": nb.atm.pe_symbol,
            "ce": quote_ltp(self.book.get(nb.atm.ce_symbol)),
            "pe": quote_ltp(self.book.get(nb.atm.pe_symbol)),
            "wings": wings,
            "chain_cols": STRUCTURE_CHAIN_COLS,
            "chain": self._structure_chain(nb, atm, step),
        }
        nxt = nb.next_universe
        if nxt is not None:
            n_atm = round_atm_strike(atm, nxt.strike_step)
            n_ce = nxt.option_symbol(n_atm, "CE")
            n_pe = nxt.option_symbol(n_atm, "PE")
            body["next"] = {
                "expiry": nxt.expiry.isoformat(),
                "atm": n_atm,
                "ce_symbol": n_ce,
                "pe_symbol": n_pe,
                "ce": quote_ltp(self.book.get(n_ce)),
                "pe": quote_ltp(self.book.get(n_pe)),
            }
        return body

    def _structure_chain(self, nb: Any, atm: int, step: int) -> list[list[Any]]:
        """[strike, ce ltp, ce bid, ce ask, pe ltp, pe bid, pe ask] for every strike within STRUCTURE_CHAIN_PCT of
        spot (listed strikes when the chain is known, else every strike step)."""
        try:
            ref = float(self._spot(nb) or atm)
        except (TypeError, ValueError):
            ref = float(atm)
        lo, hi = ref * (1 - STRUCTURE_CHAIN_PCT), ref * (1 + STRUCTURE_CHAIN_PCT)
        cache = getattr(nb, "chain_cache", None)
        listed = cache[0] if cache and cache[0] else range((int(lo) // step) * step, int(hi) + step, step)
        out: list[list[Any]] = []
        for k in listed:
            if not lo <= k <= hi:
                continue
            row: list[Any] = [int(k)]
            for opt in ("CE", "PE"):
                q = self.book.get(nb.universe.option_symbol(int(k), opt))
                row += [quote_ltp(q), quote_bid(q), quote_ask(q)]
            out.append(row)
        return out

    def _sync_depth_watch(self) -> None:
        """Track NIFTY and SENSEX ATM±1 option symbols for per-tick depth recording."""
        watch: set[str] = set()
        meta: dict[str, dict[str, Any]] = {}
        for nb_id in ("nifty", "sensex"):
            nb = self.notebooks.get(nb_id)
            if not nb or not nb.enabled or not nb.universe or not nb.atm:
                continue
            atm = int(nb.atm.strike)
            step = int(nb.universe.strike_step)
            expiry = nb.universe.expiry.isoformat()
            for offset in (-1, 0, 1):
                strike = atm + offset * step
                for side in ("CE", "PE"):
                    sym = nb.universe.option_symbol(strike, side)
                    watch.add(sym)
                    meta[sym] = {
                        "key": f"{offset:+d}{side}",
                        "index": nb_id,
                        "strike": strike,
                        "atm": atm,
                        "step": step,
                        "expiry": expiry,
                    }
        # Options the buying books hold are recorded too, even after NIFTY moves away from their strike: without them
        # a runaway winner's price path leaves the tape and its exits cannot be studied (20 Nov 25550CE: tape best bid
        # 170.9, real exit 221.15). Tagged leg "held"; ATM-relative rows are unchanged.
        nifty = self.notebooks.get("nifty")
        if nifty and nifty.universe and nifty.atm:
            for sym, strike in self._held_option_symbols():
                if sym in watch:
                    continue
                watch.add(sym)
                meta[sym] = {"key": "held", "index": "nifty", "strike": strike, "atm": int(nifty.atm.strike),
                             "step": int(nifty.universe.strike_step), "expiry": nifty.universe.expiry.isoformat()}
        # The current NIFTY future too (operator's call, 29 Nov 2026): futures bid/ask at the same moments as the option
        # quotes, so conversion / reversal (synthetic vs real future) can be measured exactly. Leg "fut", strike 0.
        if nifty and nifty.universe and nifty.atm and nifty.universe.fut_symbol:
            fs = nifty.universe.fut_symbol
            if fs not in watch:
                watch.add(fs)
                fexp = nifty.universe.fut_expiry or nifty.universe.expiry
                meta[fs] = {"key": "fut", "index": "nifty", "strike": 0, "atm": int(nifty.atm.strike),
                            "step": int(nifty.universe.strike_step), "expiry": fexp.isoformat()}
        if watch != self._depth_watch:
            self._depth_leg_rev.clear()
        self._depth_watch = watch
        self._depth_leg_meta = meta

    @staticmethod
    def _buyer_waiting(book: LlmBuyer, now: datetime | None = None) -> str | None:
        """Why a flat LLM-style buyer is not being asked right now (for its dashboard card), else None."""
        try:
            if book.position is not None or book.live is not None:
                return None
            now = now or datetime.now(IST)
            hm = now.strftime("%H:%M")
            if not ("09:15" <= hm <= "15:30") or now.weekday() >= 5:
                return None
            if hm > book.last_entry:
                return f"no new trades after {book.last_entry}"
            if (at := book.stretch_reached_at()) is not None:
                return f"no new trades today: NIFTY moved {llm_buyer_mod.STRETCH_LIMIT_PCT:g}% from the open ({at})"
            if book.in_loss_pause(now) and book.last_loss_exit_at:
                until = datetime.fromisoformat(book.last_loss_exit_at) + timedelta(minutes=llm_buyer_mod.LOSS_PAUSE_MIN)
                return f"paused after a loss until {until.strftime('%H:%M')}"
            if book.allowed_side() is None:
                return f"waiting: NIFTY within ±{llm_buyer_mod.DAY_DIRECTION_PCT:g}% of the 09:15 open (no side allowed)"
        except Exception:  # noqa: BLE001 - a display hint must never break the status endpoint
            return None
        return None

    def _held_option_symbols(self) -> list[tuple[str, int]]:
        """(symbol, strike) of options the LLM buyer, G2T10 and model-vote paper books hold right now."""
        out: list[tuple[str, int]] = []
        llm = self._llm_buyer
        if llm is not None and llm.position is not None:
            out.append((llm.position.symbol, int(llm.position.strike or 0)))
        for g2 in (self._paper_g2t10, self._paper_model_vote, self._paper_model_vote_aggr, self._paper_darvas_st,
                   self._paper_supertrend_1m, self._paper_size_colour,
                   self._paper_us_fade, self._paper_stretch,
                   self._paper_stretch_060, self._paper_llm_buy_v2, self._paper_llm_buy_v3):
            if g2 is not None and isinstance(g2.position, dict) and g2.position.get("symbol"):
                out.append((str(g2.position["symbol"]), int(g2.position.get("strike") or 0)))
        vb = self._paper_vol_buy
        if vb is not None and vb.position is not None:  # two legs: CE + PE
            for k in ("ce_symbol", "pe_symbol"):
                out.append((str(vb.position[k]), int(vb.position.get("strike") or 0)))
        if self._paper_chain_scalp is not None:  # legs it is still timing keep their quotes if NIFTY moves away
            out.extend((str(tr["symbol"]), int(tr["strike"])) for tr in self._paper_chain_scalp.open)
        return out

    def _enqueue_depth_tick(self, symbol: str, row: dict[str, Any]) -> None:
        """Queue one ATM±1 leg tick (called from WS merge; drained by record loop)."""
        if not self._depth_recording or symbol not in self._depth_watch:
            return
        if not isinstance(row.get("depth"), dict):
            return
        meta = self._depth_leg_meta.get(symbol)
        if not meta:
            return
        tape = top_of_book(row)
        buy = tuple(tuple(level) for level in (tape.get("buy") or []))
        sell = tuple(tuple(level) for level in (tape.get("sell") or []))
        rev = (
            tape.get("ltp"),
            tape.get("bid"),
            tape.get("ask"),
            tape.get("bid_qty"),
            tape.get("ask_qty"),
            tape.get("buy_qty"),
            tape.get("sell_qty"),
            buy,
            sell,
            tape.get("exch_ts"),
        )
        if self._depth_leg_rev.get(symbol) == rev:
            return
        self._depth_leg_rev[symbol] = rev
        now = datetime.now(IST)
        if len(self._depth_queue) >= 50_000:
            self._depth_queue.popleft()
        self._depth_queue.append(
            {
                "ts": now.isoformat(timespec="milliseconds"),
                "ts_ms": int(now.timestamp() * 1000),
                "leg": meta["key"],
                "strike": meta["strike"],
                "symbol": symbol,
                "atm": meta["atm"],
                "step": meta["step"],
                "expiry": meta["expiry"],
                "index": meta.get("index", "nifty"),
                "spot": self._spot(self.notebooks.get(meta.get("index", "nifty"))),
                **tape,
            }
        )

    def _metrics_chain(self, nb: NotebookRuntime) -> tuple[list[int], list[str], list[str]]:
        if nb.chain_cache is None and nb.universe:
            nb.chain_cache = full_chain_symbols(nb.universe, nb.fo_csv)
        return nb.chain_cache or ([], [], [])

    def _full_symbols(self) -> list[str]:
        """Union of bootstrap + all enabled notebooks' full chains (when ATM set)."""
        symbols = self._bootstrap_symbols()
        for nb in self.notebooks.values():
            if not nb.enabled or not nb.universe or not nb.atm:
                continue
            if nb.chain_cache:
                _strikes, ce_syms, pe_syms = nb.chain_cache
                symbols.extend([nb.atm.ce_symbol, nb.atm.pe_symbol, *ce_syms, *pe_syms])
            if nb.next_universe and nb.atm:
                nxt = round_atm_strike(nb.atm.strike, nb.next_universe.strike_step)
                symbols.extend(
                    [
                        nb.next_universe.option_symbol(nxt, "CE"),
                        nb.next_universe.option_symbol(nxt, "PE"),
                    ]
                )
        return list(dict.fromkeys(symbols))

    def _sync_subscriptions(self, *, force: bool = False) -> None:
        """Subscribe to union of bootstrap + all enabled notebooks' full chains."""
        if not self._token_index:
            return
        # Always start with bootstrap
        symbols = self._bootstrap_symbols()
        # If any notebook has ATM set, use full union
        has_atm = any(nb.atm for nb in self.notebooks.values() if nb.enabled)
        if has_atm:
            symbols = self._full_symbols()
        elif force:
            # Force ATM resolution for all enabled notebooks
            for nb in self.notebooks.values():
                if not nb.enabled or not nb.universe:
                    continue
                spot = self._spot(nb)
                if spot is not None:
                    legs = resolve_atm_legs(nb.universe, spot)
                    nb.last_atm_strike = legs.strike
                    nb.atm = legs
            symbols = self._full_symbols()
        token_map = token_map_for_symbols(self._token_index, symbols)
        if token_map and token_map != self.token_map:
            self.token_map = token_map
            if self.ticker:
                self.ticker.set_symbols(token_map)
        self._sync_depth_watch()

    def _schedule_adx_tail_refresh(self, nb: NotebookRuntime) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if nb.adx_tail_task is not None and not nb.adx_tail_task.done():
            return
        nb.adx_tail_task = loop.create_task(self._refresh_adx_tail_from_kite(nb))

    async def _refresh_adx_tail_from_kite(self, nb: NotebookRuntime, tail: int = ADX_TAIL_BARS) -> None:
        """Replace recent closed 1m bars with Kite REST candles (chart parity)."""
        token = lookup_token(self._token_index, nb.config.symbol)
        if token is None:
            self._refresh_adx_from_bars(nb)
            return
        now = datetime.now(IST)
        if not in_adx_seed_window(now):
            self._refresh_adx_from_bars(nb)
            return
        frm_tail = (now - timedelta(minutes=tail + 5)).strftime("%Y-%m-%d %H:%M:%S")
        frm_full = (now - timedelta(days=ADX_REST_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
        to = now.strftime("%Y-%m-%d %H:%M:%S")
        floor = kite_adx_window_start(now, days=ADX_REST_DAYS)
        try:
            candles = await self.rest.historical_minute(
                token,
                from_date=frm_full,
                to_date=to,
            )
            if candles:
                self._rebuild_kite_adx_bars(nb, candles)
                merged, synced = self._apply_kite_bar_authority(
                    nb,
                    candles,
                    window_floor=floor,
                    tail_from=frm_tail[:16],
                )
                vol_updated = await self._attach_fut_volume(nb, frm_tail, to)
                if merged or synced or vol_updated:
                    self._persist_bars_async(nb)
                    self._log.info(
                        "%s ADX tail refreshed from Kite merged=%d synced=%d vol=%d adx_bars=%d",
                        nb.id.upper(),
                        merged,
                        synced,
                        vol_updated,
                        len(nb.kite_adx_bars),
                    )
                # Tail success means historical API is healthy — count as today's seed
                # so we don't thrash a full 3-day reseed every maintenance cycle.
                if nb.adx_kite_seed_day != self._today() and self._adx_bars_fresh(nb):
                    nb.adx_kite_seed_day = self._today()
                    nb.adx_bars_day = self._today()
        except Exception as exc:  # noqa: BLE001
            self._log.warning("%s ADX tail refresh failed: %s", nb.id.upper(), exc)
            # Historical down (e.g. 403) — clear kite seed so we reseed when API recovers.
            if "403" in str(exc):
                nb.adx_kite_seed_day = ""
        self._refresh_adx_from_bars(nb)

    async def _attach_fut_volume(self, nb: NotebookRuntime, from_date: str, to_date: str) -> int:
        """Fill zero index volume from notebook's FUT 1m candles."""
        if not nb.bar_builder or not nb.universe:
            return 0
        token = lookup_token(self._token_index, nb.universe.fut_symbol)
        if token is None:
            return 0
        try:
            candles = await self.rest.historical_minute(
                token,
                from_date=from_date,
                to_date=to_date,
                oi=1,
            )
        except Exception as exc:  # noqa: BLE001
            self._log.warning("%s FUT volume merge failed: %s", nb.id.upper(), exc)
            return 0
        if not candles:
            return 0
        updated = nb.bar_builder.merge_volume_from_candles(candles)
        if updated:
            self._log.info("%s FUT volume merged bars=%d", nb.id.upper(), updated)
        return updated

    async def _iv_greeks_loop(self) -> None:
        """Overlay Kite REST greeks.iv on ATM legs for all enabled notebooks."""
        while True:
            try:
                await self._refresh_atm_greeks_from_kite()
            except Exception as exc:  # noqa: BLE001
                self._log.warning("ATM greeks refresh failed: %s", exc)
            await asyncio.sleep(IV_GREEKS_REFRESH_S)

    async def _refresh_atm_greeks_from_kite(self) -> None:
        """Refresh greeks for all enabled notebooks' ATM legs."""
        all_symbols: list[str] = []
        for nb in self.notebooks.values():
            if nb.enabled and nb.atm:
                all_symbols.extend([nb.atm.ce_symbol, nb.atm.pe_symbol])
        if not all_symbols:
            return
        raw = await self.rest.quote(all_symbols)
        quotes = normalize_quote_map(raw)
        for sym in all_symbols:
            row = quotes.get(sym)
            if not isinstance(row, dict):
                continue
            overlay: dict[str, Any] = {}
            greeks = row.get("greeks")
            if isinstance(greeks, dict) and greeks.get("iv") is not None:
                overlay["greeks"] = greeks
            oi = row.get("oi")
            if oi is not None:
                overlay["oi"] = oi
                overlay["open_interest"] = row.get("open_interest", oi)
            if overlay:
                self.book.merge(sym, overlay)
        # Update cached IV for each notebook
        for nb in self.notebooks.values():
            if not nb.enabled or not nb.atm:
                continue
            ce_row = quotes.get(nb.atm.ce_symbol)
            pe_row = quotes.get(nb.atm.pe_symbol)
            greeks_iv = atm_greeks_iv(
                ce_row if isinstance(ce_row, dict) else None,
                pe_row if isinstance(pe_row, dict) else None,
            )
            if greeks_iv is not None:
                nb.cached_atm_greeks_iv = greeks_iv
                nb.cached_atm_greeks_strike = nb.atm.strike

    def _chain_greeks_symbols(self, runtime: NotebookRuntime) -> list[str]:
        strikes, ce_syms, pe_syms = self._metrics_chain(runtime)
        if not runtime.atm:
            return []
        step = runtime.universe.strike_step if runtime.universe else 50
        lo = runtime.atm.strike - CHAIN_GREEKS_WINGS * step
        hi = runtime.atm.strike + CHAIN_GREEKS_WINGS * step
        out: list[str] = []
        for strike, ce_sym, pe_sym in zip(strikes, ce_syms, pe_syms):
            if lo <= strike <= hi:
                out.extend([ce_sym, pe_sym])
        return out

    def _merge_quote_overlay(self, symbol: str, row: dict[str, Any]) -> None:
        """REST overlay for greeks/volume/OI only.

        Never write depth/bid/ask here — full-mode WS already owns those fields
        for NFO/BFO, and stale REST snapshots would corrupt the depth tape.
        """
        overlay: dict[str, Any] = {}
        greeks = row.get("greeks")
        if isinstance(greeks, dict) and (
            greeks.get("iv") is not None or greeks.get("delta") is not None
        ):
            overlay["greeks"] = greeks
        vol = quote_volume(row)
        if vol is not None:
            overlay["volume"] = vol
        oi = row.get("oi")
        if oi is not None:
            overlay["oi"] = oi
            overlay["open_interest"] = row.get("open_interest", oi)
        if overlay:
            self.book.merge(symbol, overlay)

    async def ensure_chain_greeks(self, nb: str) -> None:
        """REST greeks/depth for ATM±wings. Throttled; only while extras are shown.

        Stamp the throttle before the Kite call and swallow REST errors so
        ``/api/chain?extras=1`` still serves the websocket chain.
        """
        now = time.time()
        last = self._chain_greeks_at.get(nb, 0.0)
        if now - last < CHAIN_GREEKS_REFRESH_S:
            return
        runtime = self.notebooks.get(nb)
        if not runtime or not runtime.enabled or not runtime.atm:
            return
        symbols = self._chain_greeks_symbols(runtime)
        if not symbols:
            return
        self._chain_greeks_at[nb] = now
        try:
            raw = await self.rest.quote(symbols)
        except Exception as exc:  # noqa: BLE001
            self._log.warning("chain greeks REST failed (%s); serving WS chain", exc)
            return
        quotes = normalize_quote_map(raw)
        for sym in symbols:
            row = quotes.get(sym)
            if isinstance(row, dict):
                self._merge_quote_overlay(sym, row)

    async def _maintenance_loop(self) -> None:
        """Daily instruments/IVP refresh only — ADX updates from WS minute bars."""
        while True:
            warnings: list[str] = []
            try:
                await self._reload_instruments_if_needed()
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"Instruments refresh failed: {exc}")
            if self._kite_auth_error:
                await self._try_recover_kite_credentials()
            try:
                await self._refresh_iv_history_if_stale()
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"IVP history refresh failed: {exc}")
            try:
                await self._maybe_reseed_adx_bars()
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"ADX bar seed failed: {exc}")
            # Tail refresh for all enabled notebooks
            for nb in self.notebooks.values():
                if nb.enabled:
                    try:
                        await self._refresh_adx_tail_from_kite(nb)
                    except Exception as exc:  # noqa: BLE001
                        warnings.append(f"{nb.id.upper()} ADX tail refresh failed: {exc}")
            # Shared maintenance issues only — do not accumulate stale feed warnings
            # (WS blips during dual-chain resubscribe used to stick forever).
            for nb in self.notebooks.values():
                if nb.enabled:
                    nb.adx_warnings = list(warnings)
            try:
                # Off the event loop — compressing a backlog can take minutes.
                await asyncio.to_thread(maintain_recordings, record_dir(self.data_dir))
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"Recording maintain failed: {exc}")
            try:
                await self._maybe_learn_ai_agent()
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"AI agent learn failed: {exc}")
            await asyncio.sleep(MAINTENANCE_LOOP_S)

    async def _maybe_learn_ai_agent(self) -> None:
        """One fit after 15:40 IST. The scorecard agent is not touched."""
        book = self._paper_ai_agent
        if book is None or self._ai_learn_running:
            return
        now = datetime.now(IST)
        if book.position is not None:
            return
        if not learn_due(now, read_learn_day(self.data_dir)):
            return
        self._ai_learn_running = True
        try:
            report = await asyncio.to_thread(
                run_daily_learn, self.data_dir, record_dir(self.data_dir)
            )
            book.reload_model()
            self._log.info(
                "ai agent learned day=%s promoted=%s reason=%s rows=%s",
                report.get("learned_day"),
                report.get("promoted"),
                report.get("reason"),
                report.get("rows"),
            )
        finally:
            self._ai_learn_running = False

    def _refresh_adx_from_bars(self, nb: NotebookRuntime, *, purge: bool = True) -> None:
        """ADX/ATR/+DI/-DI from Kite REST 1m bars (matches Kite chart; WS bars are chart-only)."""
        from atlas_lite.metrics import wilder_dmi_series

        if not nb.bar_builder:
            return
        if purge:
            nb.bar_builder.drop_non_session_bars()
        series = self._kite_adx_series_bars(nb)
        highs, lows, closes = ohlc_from_bar_dicts(series)
        if len(closes) < MIN_BARS_FOR_ADX:
            return
        adx = compute_adx(highs, lows, closes)
        atr = compute_atr(highs, lows, closes)
        pdi_s, mdi_s, _adx_s = wilder_dmi_series(highs, lows, closes)
        pdi = next((v for v in reversed(pdi_s) if v is not None), None)
        mdi = next((v for v in reversed(mdi_s) if v is not None), None)
        bar_count = len(closes)
        hint = f"{nb.config.symbol} 1m · {bar_count} bars · Kite+live"
        changed = False
        if adx is not None and adx != nb.adx:
            nb.adx = adx
            self._log.info("%s derived adx=%.2f bars=%d", nb.id.upper(), adx, bar_count)
            changed = True
        if atr is not None and atr != nb.atr:
            nb.atr = atr
            self._log.info("%s derived atr=%.2f bars=%d", nb.id.upper(), atr, bar_count)
            changed = True
        if pdi != nb.pdi:
            nb.pdi = float(pdi) if pdi is not None else None
            changed = True
        if mdi != nb.mdi:
            nb.mdi = float(mdi) if mdi is not None else None
            changed = True
        if hint != nb.adx_hint:
            nb.adx_hint = hint
            changed = True
        if changed:
            self.book.notify_update()

    async def _record_loop(self) -> None:
        """Append JSONL whenever any UI-visible metric changes (tick-driven, sub-second)."""
        if self._recorder is None:
            return
        interval = STREAM_INTERVAL_MS / 1000.0
        closed_sleep_s = 30.0
        while True:
            try:
                now = datetime.now(IST)
                self._depth_recording = is_record_session(now)
                if not self._depth_recording:
                    self._record_last_revision = None
                    self._depth_queue.clear()
                    self._depth_leg_rev.clear()
                    await asyncio.sleep(closed_sleep_s)
                    continue

                frame = self.build_frame()
                feed = frame.get("feed") or {}
                frame["evaluation"] = evaluate_sheet(feed)
                # strategy_hint already set inside build_frame
                rev = frame_revision(frame)
                if rev != self._record_last_revision:
                    self._record_last_revision = rev
                    await self._recorder.append(frame)
                if self._depth_queue:
                    batch = list(self._depth_queue)
                    self._depth_queue.clear()
                    await self._recorder.append_depth_batch(batch, now=now)
                hm = now.strftime("%H:%M")
                if hm != self._structure_hm:
                    self._sync_depth_watch()  # once a minute: picks up an option a book has just started holding
                    snap = self._structure_snapshot(now)
                    if snap is not None:
                        await self._recorder.append_structure(snap, now=now)
                        self._structure_hm = hm
                if hm != self._sensex_structure_hm:
                    snap = self._structure_snapshot(now, "sensex")
                    if snap is not None:
                        await self._recorder.append_structure(snap, now=now, sensex=True)
                        self._sensex_structure_hm = hm
                seen_seq = self.book.tick_seq
                await self.book.wait_for_update(seen_seq, interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("sheet record failed: %s", exc)
                await asyncio.sleep(1.0)

    async def _chain_scalp_loop(self, book: PaperChainScalp) -> None:
        """Chain-mispricing research book: every 0.25 s on weekdays, NIFTY ATM-1..ATM+1 CE/PE quotes from the live book."""
        def q(sym: str) -> tuple[float, float] | None:
            row = self.book.get(sym)
            b, a = quote_bid(row), quote_ask(row)
            return (float(b), float(a)) if b and a and a > b else None

        while True:
            try:
                now = datetime.now(IST)
                nb = self.notebooks.get("nifty")
                if now.weekday() >= 5 or nb is None or not nb.universe or not nb.atm:
                    await asyncio.sleep(30.0)
                    continue
                atm, step = int(nb.atm.strike), int(nb.universe.strike_step)
                legs: dict[tuple[int, str], tuple[float, float, str]] = {}
                for off in (-1, 0, 1):
                    for side in ("CE", "PE"):
                        sym = nb.universe.option_symbol(atm + off * step, side)
                        got = q(sym)
                        if got is not None:
                            legs[(atm + off * step, side)] = (got[0], got[1], sym)
                book.step(now, legs, q)
                await asyncio.sleep(0.25)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("chain scalp book failed: %s", exc)
                await asyncio.sleep(1.0)

    async def _openvol_loop(self) -> None:
        """Opening option volume (operator's call, 29 Nov 2026; read-only research): at OPENVOL_TIMES one REST quote of
        every nearest-expiry NIFTY strike within +-OPENVOL_RANGE_PTS (CE and PE), the future and the index: today's
        traded volume so far, OI, last price, total buy / sell quantity. Tests whether a put-heavy (call-heavy) first
        15 minutes leads a weaker (stronger) next hour (Maurer & Mueller on SSRN; 37 TrueData days Apr-May 2026: call-
        heavy openings +20.5 NIFTY pts 09:30-10:30, put-heavy -6.7). One attempt per time; never trades."""
        done: set[str] = set()
        day = ""
        while True:
            try:
                now = datetime.now(IST)
                today, hm = now.strftime("%Y-%m-%d"), now.strftime("%H:%M")
                if today != day:
                    day, done = today, set()
                if (self._recorder is not None and now.weekday() < 5 and hm in OPENVOL_TIMES and hm not in done
                        and now.second >= 5):
                    done.add(hm)
                    row = await self._openvol_snapshot(now)
                    if row is not None:
                        await self._recorder.append_openvol(row, now=now)
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("opening volume snapshot failed: %s", exc)
                await asyncio.sleep(5.0)

    async def _openvol_snapshot(self, now: datetime) -> dict[str, Any] | None:
        nb = self.notebooks.get("nifty")
        if nb is None or nb.universe is None:
            return None
        u = nb.universe
        spot = self._spot(nb)
        if not spot:
            return None
        step = int(u.strike_step or 50)
        atm = int(round(spot / step) * step)
        strikes = list(range(atm - OPENVOL_RANGE_PTS, atm + OPENVOL_RANGE_PTS + step, step))
        syms = {(k, side): u.option_symbol(k, side) for k in strikes for side in ("CE", "PE")}
        extra = [nb.config.symbol] + ([u.fut_symbol] if u.fut_symbol else [])
        raw = await self.rest.quote(list(syms.values()) + extra)
        q = normalize_quote_map(raw if isinstance(raw, dict) else {})

        def pack(row: dict[str, Any] | None) -> list[Any] | None:
            if not row:
                return None
            return [quote_volume(row), quote_oi(row), quote_ltp(row), pick_float(row, "buy_quantity"),
                    pick_float(row, "sell_quantity")]

        by_strike: dict[str, dict[str, Any]] = {}
        for (k, side), sym in syms.items():
            got = pack(q.get(sym))
            if got is not None:
                by_strike.setdefault(str(k), {})[side.lower()] = got
        if not by_strike:
            return None
        return {"ts": now.isoformat(timespec="seconds"), "day": now.strftime("%Y-%m-%d"), "hm": now.strftime("%H:%M"),
                "expiry": u.expiry.isoformat(), "spot": quote_ltp(q.get(nb.config.symbol)) or spot, "atm": atm,
                "fields": ["volume", "oi", "ltp", "buy_qty", "sell_qty"],
                "fut": pack(q.get(u.fut_symbol)) if u.fut_symbol else None, "strikes": by_strike}

    async def _paper_loop(self) -> None:
        """Paper Rich-IV iron fly only. No broker orders. Bell stays notebook."""
        if self._paper is None:
            return
        interval = STREAM_INTERVAL_MS / 1000.0
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5 and self._paper.position is None:
                    await asyncio.sleep(30.0)
                    continue
                frame = self.build_frame()
                feed = frame.get("feed") or {}
                if not isinstance(feed, dict):
                    feed = {}
                regime = evaluate_paper_regime(feed, now=now)
                strategy = regime.get("strategy")
                allow = True
                if self._agent_gates is not None:
                    allow = self._agent_gates.entries_allowed("iron_fly", now)
                atm = frame.get("atm_strike")
                wing_ce = wing_pe = None
                if self.universe is not None and atm is not None:
                    pe_k, ce_k = iron_fly_strikes(int(atm), wing_pts=FLY_WING_PTS)
                    wing_pe = self.universe.option_symbol(pe_k, "PE")
                    wing_ce = self.universe.option_symbol(ce_k, "CE")
                self._paper.on_frame(
                    now=now,
                    entry_ready=strategy is not None and allow,
                    strategy=strategy if allow else None,
                    feed=feed,
                    book=self.book,
                    ce_symbol=frame.get("ce_symbol"),
                    pe_symbol=frame.get("pe_symbol"),
                    atm=atm,
                    wing_ce_symbol=wing_ce,
                    wing_pe_symbol=wing_pe,
                    wing_pts=FLY_WING_PTS,
                )
                seen_seq = self.book.tick_seq
                await self.book.wait_for_update(seen_seq, interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("paper straddle failed: %s", exc)
                await asyncio.sleep(1.0)

    def _paper_vwap_bars(
        self,
        nb: NotebookRuntime,
        cache: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Kite history cached by kite+live identity; forming bar re-merged every call.

        Identity always includes the live chart fingerprint so a *stale* non-empty
        kite snapshot still rebuilds as bar_builder grows — without calling
        chart_bars() (full copy) on every tick just to build the key.
        """
        if not nb.bar_builder:
            cache["bars"] = []
            cache["series_key"] = ""
            return []
        live_fp = nb.bar_builder.chart_series_fingerprint()
        # kite_adx_rev bumps on any REST payload change; the live fingerprint
        # covers builder mutations. Nothing else can change the series.
        series_key = f"{nb.kite_adx_rev}|{live_fp}"
        if series_key != cache.get("series_key") or not cache.get("bars"):
            cache["bars"] = self._kite_adx_series_bars(nb)
            cache["series_key"] = series_key
        bars = list(cache.get("bars") or [])
        return self._merge_live_tail(bars, nb.bar_builder.forming_or_last_bar())

    @staticmethod
    def _paper_vwap_skip_key(
        series_key: Any,
        spot: float | None,
        clock_minute: str,
        open_book: bool,
        tail: dict[str, Any] | None,
    ) -> tuple[Any, ...]:
        """Tick-skip identity for the paper VWAP scan.

        Forming 1m t/h/l is in the key because chart_series_fingerprint only
        hashes the last *closed* bar. A wick that tags −0.5σ / −1σ and recovers
        to the same LTP would otherwise wait until the next clock minute — and
        miss a 5m bucket that just closed, since on_bars only inspects the
        newest bucket.
        """
        wick = None if tail is None else (tail.get("t"), tail.get("h"), tail.get("l"))
        return (series_key, spot, clock_minute, open_book, wick)

    async def _paper_vwap_loop(self) -> None:
        """Paper Session-VWAP long only. Separate ledger from iron fly. No broker orders."""
        if self._paper_vwap is None:
            return
        # True ~1 Hz cadence (wait_for_update alone wakes on every tick_seq).
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        bars_cache: dict[str, Any] = {"bars": [], "series_key": ""}
        last_run: tuple[Any, ...] | None = None

        def _nifty_bars_spot() -> tuple[list[dict[str, Any]], float | None]:
            nifty_nb = self.notebooks.get("nifty")
            if nifty_nb and nifty_nb.enabled:
                return self._paper_vwap_bars(nifty_nb, bars_cache), self._spot(nifty_nb)
            return [], None

        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5:
                    # Weekend: try one flatten if a book is still open, then idle.
                    if self._paper_vwap.position is not None:
                        bars, spot = _nifty_bars_spot()
                        self._paper_vwap.on_bars(now=now, bars=bars, spot=spot)
                    await asyncio.sleep(30.0)
                    continue
                bars, spot = _nifty_bars_spot()
                # Skip aggregate/scan when series, spot, and clock minute are unchanged
                # (still wake on minute rollover for square-off / entry window).
                run_key = self._paper_vwap_skip_key(
                    bars_cache.get("series_key"),
                    spot,
                    now.strftime("%Y-%m-%d %H:%M"),
                    self._paper_vwap.position is not None,
                    bars[-1] if bars else None,
                )
                if run_key != last_run:
                    self._paper_vwap.on_bars(now=now, bars=bars, spot=spot)
                    last_run = run_key
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("paper VWAP long failed: %s", exc)
                await asyncio.sleep(1.0)

    def _paper_option_ctx(self) -> tuple[dict[str, Any], str | None, str | None, int | None]:
        """Thin ATM + NIFTY % change for the 14:00 / 11:00 books (no full frame)."""
        nb = self.notebooks.get("nifty")
        if not nb or not nb.enabled:
            return {}, None, None, None
        ce = pe = None
        atm = None
        if nb.atm:
            ce, pe, atm = nb.atm.ce_symbol, nb.atm.pe_symbol, int(nb.atm.strike)
        spot_row = self.book.get(nb.config.symbol)
        feed: dict[str, Any] = {
            "index_nifty_chg": quote_change_pct(spot_row),
        }
        if ce and pe:
            feed["ce_symbol"] = ce
            feed["pe_symbol"] = pe
            feed["ce"] = quote_ltp(self.book.get(ce))
            feed["pe"] = quote_ltp(self.book.get(pe))
        return feed, ce, pe, atm

    async def _paper_short_loop(self) -> None:
        """Paper 14:00 short ATM straddle. Separate ledger. No broker orders.

        Independent of iron fly / skew / theta / Short IC — agent policy gates only.
        """
        if self._paper_short is None:
            return
        # True ~1 Hz cadence (wait_for_update alone wakes on every tick_seq).
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5 and self._paper_short.position is None:
                    await asyncio.sleep(30.0)
                    continue
                feed, ce, pe, atm = self._paper_option_ctx()
                # Independent of iron fly / skew / other short-vol books.
                allow = True
                if self._agent_gates is not None:
                    allow = self._agent_gates.entries_allowed("short_straddle", now)
                self._paper_short.on_frame(
                    now=now,
                    feed=feed,
                    book=self.book,
                    ce_symbol=ce,
                    pe_symbol=pe,
                    atm=atm,
                    allow_entry=allow,
                )
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("paper short ATM straddle failed: %s", exc)
                await asyncio.sleep(1.0)

    async def _paper_skew_loop(self) -> None:
        """Paper 11:00 ATM skew fade (sell rich wing). Separate ledger. No broker orders."""
        if self._paper_skew is None:
            return
        # True ~1 Hz cadence (wait_for_update alone wakes on every tick_seq).
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5 and self._paper_skew.position is None:
                    await asyncio.sleep(30.0)
                    continue
                feed, ce, pe, atm = self._paper_option_ctx()
                allow = self._agent_gates.entries_allowed("skew_fade", now) if self._agent_gates else True
                self._paper_skew.on_frame(
                    now=now,
                    feed=feed,
                    book=self.book,
                    ce_symbol=ce,
                    pe_symbol=pe,
                    atm=atm,
                    allow_new_entries=allow,
                )
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("paper ATM skew fade failed: %s", exc)
                await asyncio.sleep(1.0)

    async def _paper_lic_loop(self) -> None:
        """Paper 09:15 long iron condor (red vertical first). Separate ledger."""
        if self._paper_lic is None:
            return
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5 and self._paper_lic.position is None:
                    await asyncio.sleep(30.0)
                    continue
                feed, _, _, atm = self._paper_option_ctx()
                symbols: dict[str, str] = {}
                option_symbol = None
                nb = self.notebooks.get("nifty")
                if nb and nb.universe:
                    option_symbol = nb.universe.option_symbol
                    feed["expiry"] = nb.universe.expiry
                    feed["spot"] = self._spot(nb)
                    if nb.cached_atm_greeks_iv is not None:
                        feed["iv"] = nb.cached_atm_greeks_iv
                    if atm is not None:
                        pe_s, pe_l, ce_l, ce_s = long_iron_condor_strikes(int(atm))
                        symbols = {
                            "pe_short": nb.universe.option_symbol(pe_s, "PE"),
                            "pe_long": nb.universe.option_symbol(pe_l, "PE"),
                            "ce_long": nb.universe.option_symbol(ce_l, "CE"),
                            "ce_short": nb.universe.option_symbol(ce_s, "CE"),
                        }
                self._paper_lic.on_frame(
                    now=now,
                    feed=feed,
                    book=self.book,
                    atm=atm,
                    symbols=symbols,
                    option_symbol=option_symbol,
                    allow_new_entries=(
                        self._agent_gates.entries_allowed("long_iron_condor", now)
                        if self._agent_gates
                        else True
                    ),
                )
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("paper long iron condor failed: %s", exc)
                await asyncio.sleep(1.0)

    def _vix_yesterday(self, now: datetime | None = None) -> float | None:
        """Prior session VIX from disk (freshness-checked). No silent today-open relabel."""
        today = (now or datetime.now(IST)).strftime("%Y-%m-%d")
        prev = load_vix_prev(self.data_dir / VIX_PREV_FILE, today=today)
        if prev is not None and prev > 0:
            return prev
        return None

    async def _paper_short_ic_loop(self) -> None:
        """Paper short iron condor (credit 4–5/side, 1% TP, 4× set stop). No broker orders."""
        if self._paper_short_ic is None:
            return
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5 and self._paper_short_ic.position is None:
                    await asyncio.sleep(30.0)
                    continue
                feed, _, _, atm = self._paper_option_ctx()
                option_symbol = None
                nb = self.notebooks.get("nifty")
                if nb and nb.universe:
                    option_symbol = nb.universe.option_symbol
                    feed["expiry"] = nb.universe.expiry
                    feed["spot"] = self._spot(nb)
                # Independent of iron fly / theta / skew short-vol stack.
                allow = True
                block: str | None = None
                if self._agent_gates is not None and not self._agent_gates.entries_allowed(
                    "short_iron_condor", now
                ):
                    allow = False
                    block = "policy_gate"
                self._paper_short_ic.on_frame(
                    now=now,
                    feed=feed,
                    book=self.book,
                    atm=atm,
                    option_symbol=option_symbol,
                    allow_entry=allow,
                    block_reason=block,
                )
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("paper short iron condor failed: %s", exc)
                await asyncio.sleep(1.0)

    async def _paper_theta_loop(self) -> None:
        """Paper expiry-day 12:00 theta-cliff fence. Separate ledger. No broker orders."""
        if self._paper_theta is None:
            return
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5 and self._paper_theta.position is None:
                    await asyncio.sleep(30.0)
                    continue
                feed, _, _, _atm = self._paper_option_ctx()
                option_symbol = None
                bars_1m: list[dict[str, Any]] = []
                nb = self.notebooks.get("nifty")
                if nb and nb.universe:
                    option_symbol = nb.universe.option_symbol
                    feed["expiry"] = nb.universe.expiry
                    feed["spot"] = self._spot(nb)
                    if nb.bar_builder:
                        bars_1m = list(nb.bar_builder.bars)
                vix = quote_ltp(self.book.get(VIX_SYMBOLS[0])) if VIX_SYMBOLS else None
                if vix is not None:
                    self.session.vix_last = float(vix)
                    feed["vix"] = round(float(vix), 3)
                vy = self._vix_yesterday(now)
                if vy is not None:
                    feed["vix_yesterday"] = round(float(vy), 4)
                # Independent of iron fly / Short IC / skew short-vol stack.
                allow = True
                block: str | None = None
                if self._agent_gates is not None and not self._agent_gates.entries_allowed(
                    "theta_cliff", now
                ):
                    allow = False
                    block = "policy_gate"
                if block:
                    feed["entry_block"] = block
                self._paper_theta.on_frame(
                    now=now,
                    feed=feed,
                    book=self.book,
                    bars_1m=bars_1m,
                    option_symbol=option_symbol,
                    allow_entry=allow,
                )
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("paper theta-cliff fence failed: %s", exc)
                await asyncio.sleep(1.0)

    def _paper_scalp_closes(self, now: datetime | None = None) -> list[float]:
        """Today's closed 1m NIFTY closes. Forming bar is not part of the impulse."""
        nb = self.notebooks.get("nifty")
        if not nb or not nb.bar_builder:
            return []
        now = now or datetime.now(IST)
        return session_spot_closes(
            nb.bar_builder.bars[-24:],
            now.strftime("%Y-%m-%d"),
        )

    def _paper_scalp_signal_minute(self, now: datetime | None = None) -> str:
        nb = self.notebooks.get("nifty")
        if not nb or not nb.bar_builder:
            return ""
        now = now or datetime.now(IST)
        return last_session_bar_minute(
            nb.bar_builder.bars[-24:],
            now.strftime("%Y-%m-%d"),
        )

    async def _paper_scalp_loop(self) -> None:
        """Paper 3-minute ATM impulse fade (long opposite wing). No broker orders."""
        if self._paper_scalp is None:
            return
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5 and self._paper_scalp.position is None:
                    await asyncio.sleep(30.0)
                    continue
                feed, ce, pe, atm = self._paper_option_ctx()
                # Manual/agent gates only — do not auto-disable when agent is open.
                allow = (
                    self._agent_gates.entries_allowed("impulse_fade", now)
                    if self._agent_gates
                    else True
                )
                self._paper_scalp.on_frame(
                    now=now,
                    feed=feed,
                    book=self.book,
                    ce_symbol=ce,
                    pe_symbol=pe,
                    atm=atm,
                    spot_closes=self._paper_scalp_closes(now),
                    signal_minute=self._paper_scalp_signal_minute(now),
                    allow_new_entries=allow,
                )
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("paper ATM impulse fade failed: %s", exc)
                await asyncio.sleep(1.0)

    def _paper_combo_closed_bars(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """Kite 1m series without the forming minute (COMBO votes on closed bars)."""
        nb = self.notebooks.get("nifty")
        if not nb or not nb.bar_builder:
            return []
        now = now or datetime.now(IST)
        current = now.strftime("%Y-%m-%d %H:%M")
        bars = self._kite_adx_series_bars(nb)
        return [
            b
            for b in bars
            if str(b.get("t") or "").replace("T", " ")[:16] < current
        ]

    def _cached_combo_row(self, now: datetime) -> tuple[dict[str, Any] | None, str]:
        """Recompute confluence only when the closed-bar tip changes."""
        from atlas_lite.combo import last_day_combo

        bars = self._paper_combo_closed_bars(now)
        day = now.strftime("%Y-%m-%d")
        tip = str(bars[-1].get("t") or "") if bars else ""
        key = (day, tip, len(bars))
        if key == self._combo_cache_key:
            return self._combo_cache_row, tip
        row = last_day_combo(bars, day) if bars else None
        self._combo_cache_key = key
        self._combo_cache_row = row
        return row, tip

    async def _paper_combo_loop(self) -> None:
        """Paper 1m COMBO confluence (long CE on B / PE on S). No broker orders."""
        if self._paper_combo is None:
            return
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5 and self._paper_combo.position is None:
                    await asyncio.sleep(30.0)
                    continue
                feed, ce, pe, atm = self._paper_option_ctx()
                # Manual/agent gates only — do not auto-disable when agent is open.
                allow = (
                    self._agent_gates.entries_allowed("combo", now)
                    if self._agent_gates
                    else True
                )
                combo_row, signal_minute = self._cached_combo_row(now)
                self._paper_combo.on_frame(
                    now=now,
                    feed=feed,
                    book=self.book,
                    ce_symbol=ce,
                    pe_symbol=pe,
                    atm=atm,
                    combo=combo_row,
                    signal_minute=signal_minute or None,
                    allow_new_entries=allow,
                )
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("paper COMBO confluence failed: %s", exc)
                await asyncio.sleep(1.0)

    async def _paper_ict_loop(self) -> None:
        """Paper ICT ATM CE/PE from 15m bias + 5m sweep/FVG. No broker orders."""
        if self._paper_ict is None:
            return
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5 and self._paper_ict.position is None:
                    await asyncio.sleep(30.0)
                    continue
                feed, ce, pe, atm = self._paper_option_ctx()
                allow = (
                    self._agent_gates.entries_allowed("ict", now)
                    if self._agent_gates
                    else True
                )
                nb = self.notebooks.get("nifty")
                bars: list[dict[str, Any]] = []
                spot = None
                if nb is not None:
                    spot = self._spot(nb)
                    if spot is not None:
                        feed["spot"] = spot
                    bars = self._paper_combo_closed_bars(now) if nb.bar_builder else []
                self._paper_ict.on_frame(
                    now=now,
                    feed=feed,
                    book=self.book,
                    ce_symbol=ce,
                    pe_symbol=pe,
                    atm=atm,
                    bars_1m=bars,
                    spot=spot,
                    allow_new_entries=allow,
                )
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("paper ICT failed: %s", exc)
                await asyncio.sleep(1.0)

    async def _paper_agent_loop(self) -> None:
        """Execute validated agent CE/PE intents. Live only when the UI flag is on."""
        if self._paper_agent is None:
            return
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        order_busy = False
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5 and self._paper_agent.position is None:
                    await asyncio.sleep(30.0)
                    continue
                if order_busy:
                    await asyncio.sleep(interval)
                    continue
                feed, ce, pe, atm = self._paper_option_ctx()
                allow = (
                    self._agent_gates.entries_allowed("agent", now)
                    if self._agent_gates
                    else True
                )
                nifty_nb = self.notebooks.get("nifty")
                spot = self._spot(nifty_nb) if nifty_nb else None
                # Broker fills are blocking httpx — keep them off the event loop.
                needs_thread = bool(
                    self._paper_agent.live_orders_enabled
                    or (self._paper_agent.position and self._paper_agent.position.live)
                )
                def _run_agent_frame() -> dict[str, Any] | None:
                    assert self._paper_agent is not None
                    return self._paper_agent.on_frame(
                        now=now,
                        feed=feed,
                        book=self.book,
                        ce_symbol=ce,
                        pe_symbol=pe,
                        atm=atm,
                        allow_new_entries=allow,
                        spot=spot,
                    )

                if needs_thread:
                    order_busy = True
                    try:
                        await asyncio.to_thread(_run_agent_frame)
                    finally:
                        order_busy = False
                else:
                    _run_agent_frame()
                # Blocked-signal paper shadows: tick every frame on bound symbols.
                if self._agent is not None:
                    try:
                        self._agent.tick_block_shadows(now=now)
                    except Exception as exc:  # noqa: BLE001
                        self._log.warning("agent block shadow tick failed: %s", exc)
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                order_busy = False
                self._log.warning("paper agent book failed: %s", exc)
                await asyncio.sleep(1.0)

    async def _paper_ai_agent_loop(self) -> None:
        """AI agent paper book. Separate ledger. Does not place broker orders."""
        if self._paper_ai_agent is None:
            return
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5 and self._paper_ai_agent.position is None:
                    await asyncio.sleep(30.0)
                    continue
                feed, ce, pe, atm = self._paper_option_ctx()
                nifty_nb = self.notebooks.get("nifty")
                spot = self._spot(nifty_nb) if nifty_nb else None
                if atm is not None:
                    feed["atm"] = atm
                if spot is not None:
                    feed["spot"] = spot
                if nifty_nb is not None and nifty_nb.universe is not None:
                    feed["expiry"] = nifty_nb.universe.expiry.isoformat()
                if nifty_nb is not None:
                    if nifty_nb.adx is not None:
                        feed["adx"] = nifty_nb.adx
                    if nifty_nb.atr is not None:
                        feed["atr"] = nifty_nb.atr
                    spot_row = self.book.get(nifty_nb.config.symbol)
                    open_pct = quote_change_from_open_pct(spot_row)
                    if open_pct is not None:
                        feed["spot_chg_open_pct"] = open_pct
                    strikes, ce_syms, pe_syms = self._metrics_chain(nifty_nb)
                    if strikes:
                        feed.update(
                            chain_pcr_max_pain(
                                strikes,
                                [self.book.get(sym) for sym in ce_syms],
                                [self.book.get(sym) for sym in pe_syms],
                            )
                        )
                allow = (
                    self._agent_gates.entries_allowed("ai_agent", now)
                    if self._agent_gates
                    else True
                )
                self._paper_ai_agent.on_frame(
                    now=now,
                    feed=feed,
                    book=self.book,
                    ce_symbol=ce,
                    pe_symbol=pe,
                    atm=atm,
                    allow_new_entries=allow,
                    spot=spot,
                )
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("paper AI agent failed: %s", exc)
                await asyncio.sleep(1.0)

    def _index_option_lot(self, index: str) -> int:
        """Option lot for the index's current expiry (NIFTY 65, SENSEX 20 in Nov 2026)."""
        nb = self.notebooks.get(index)
        if not (nb and nb.universe):
            return self._nifty_option_lot() if index == "nifty" else 20
        key = (index, nb.universe.expiry)
        if key not in self._option_lots:  # the CSV scan is slow; the paper loop asks every second
            self._option_lots[key] = (
                nifty_option_lot_size(nb.fo_csv, expiry=nb.universe.expiry) if index == "nifty"
                else option_lot_size(nb.fo_csv, index.upper(), expiry=nb.universe.expiry, default=20)
            )
        return self._option_lots[key]

    def _nifty_option_lot(self) -> int:
        """NIFTY option lot for the current expiry; falls back to the iron-fly book, then 65."""
        nifty_nb = self.notebooks.get("nifty")
        if nifty_nb and nifty_nb.universe:
            return nifty_option_lot_size(nifty_nb.fo_csv, expiry=nifty_nb.universe.expiry)
        if self._paper is not None:
            return self._paper.lot_size
        return AI_AGENT_LOT

    async def _paper_v3_loop(self) -> None:
        """Scalper v3 and its variants: afternoon ATM straddle sale. Paper only, flat by 15:14."""
        books = [b for b in (self._paper_v3, *self._paper_v3_variants.values()) if b is not None]
        if not books:
            return
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5 and all(b.position is None for b in books):
                    await asyncio.sleep(30.0)
                    continue
                nb = self.notebooks.get("nifty")
                expiry = atm = ce = pe = None
                if nb and nb.enabled and nb.universe:
                    expiry = nb.universe.expiry
                    if nb.atm:
                        atm, ce, pe = int(nb.atm.strike), nb.atm.ce_symbol, nb.atm.pe_symbol
                await self._refresh_gamma_oi(now)
                for b in books:  # each book on its own: one failing never stops the others
                    try:
                        allow = self._agent_gates.entries_allowed(b.strategy, now) if self._agent_gates else True
                        b.on_frame(
                            now=now,
                            book=self.book,
                            expiry=expiry,
                            atm=atm,
                            ce_symbol=ce,
                            pe_symbol=pe,
                            allow_entry=allow,
                            gamma=lambda now=now, nb=nb: self._gamma_reading(now, nb),
                        )
                    except Exception as exc:  # noqa: BLE001
                        self._log.warning("%s paper book failed: %s", b.strategy, exc)
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("scalper_v3 paper book failed: %s", exc)
                await asyncio.sleep(1.0)

    async def _paper_long_straddle_loop(self) -> None:
        """Long straddle books (main, +20% take-profit, exit variants): 09:16 ATM straddle purchase."""
        books = [b for b in (self._paper_long_str, self._paper_long_str_tp20, *self._paper_long_str_variants.values())
                 if b is not None]
        if not books:
            return
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5 and all(b.position is None for b in books):
                    await asyncio.sleep(30.0)
                    continue
                nb = self.notebooks.get("nifty")
                expiry = atm = ce = pe = None
                if nb and nb.enabled and nb.universe:
                    expiry = nb.universe.expiry
                    if nb.atm:
                        atm, ce, pe = int(nb.atm.strike), nb.atm.ce_symbol, nb.atm.pe_symbol
                for b in books:  # each book on its own: one failing never stops the other
                    try:
                        allow = self._agent_gates.entries_allowed(b.strategy, now) if self._agent_gates else True
                        # In a worker thread: a live order waits for its fill and must not block the engine.
                        await asyncio.to_thread(
                            b.on_frame, now=now, book=self.book, expiry=expiry, atm=atm, ce_symbol=ce,
                            pe_symbol=pe, allow_entry=allow,
                        )
                    except Exception as exc:  # noqa: BLE001
                        self._log.warning("%s paper book failed: %s", b.strategy, exc)
                if self._straddle_live is not None and now.strftime("%H:%M") >= "15:30":
                    if self._straddle_live.turn_off_if_on(source="day_end"):
                        self._log.info("long straddle live auto-off at session end")
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("long_straddle paper book failed: %s", exc)
                await asyncio.sleep(1.0)

    async def _llm_buyer_loop(self, book: LlmBuyer) -> None:
        """One LLM buyer book: its frame every second (stops, live orders); an LLM decision every minute,
        asked in the background so a slow reply never delays the day-loss stop."""
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        pending: asyncio.Task | None = None
        pending_hm, pending_at, pending_state = "", 0.0, {}
        while True:
            try:
                now = datetime.now(IST)
                if pending is not None and not pending.done() and time.monotonic() - pending_at > LLM_BUYER_HUNG_S:
                    # A call hung past its own timeouts: drop it (a late answer is ignored) so the next slot asks.
                    self._log.warning("llm_buyer: LLM call for %s hung > %.0fs, abandoned", pending_hm, LLM_BUYER_HUNG_S)
                    await asyncio.to_thread(book.apply, now, {"hm": pending_hm, "action": "", "error": "llm_hung",
                                                              "inputs": pending_state}, self.book, allow_entry=False)
                    pending = None
                if now.weekday() >= 5 and book.position is None and book.live is None:
                    await asyncio.sleep(30.0)
                    continue
                hm = now.strftime("%H:%M")
                feed = self.build_feed("nifty") if "09:15" <= hm <= "15:30" and "nifty" in self.notebooks else {}
                if feed and not feed.get("error"):  # yesterday's open/high/low/close (retried until the bars have it)
                    nb = self.notebooks.get("nifty")
                    prev_day = book.ensure_prev_day(
                        now.strftime("%Y-%m-%d"), hm, lambda: list(nb.bar_builder.bars) if nb and nb.bar_builder else [])
                    if prev_day:
                        feed = {**feed, "prev_day": prev_day}
                    day_prefix = now.strftime("%Y-%m-%d")
                    if nb and nb.bar_builder:  # today's 1-minute bars: candles, opening range, VWAP for the LLM
                        feed = {**feed, "bars_today": [b for b in nb.bar_builder.bars[-400:]
                                                       if str(b.get("t") or "").startswith(day_prefix)]}
                # In a worker thread: a live order call must not block the engine.
                await asyncio.to_thread(book.on_frame, now=now, feed=feed, book=self.book)
                if pending is not None and pending.done():
                    out = dict(pending.result()) if not pending.cancelled() else {"action": "", "error": "cancelled"}
                    out["hm"] = pending_hm
                    pending = None
                    allow = self._agent_gates.entries_allowed(book.strategy, now) if self._agent_gates else True
                    await asyncio.to_thread(book.apply, now, out, self.book, allow_entry=allow)
                slot = book.decision_slot(now) if pending is None and book.decider is not None else None
                if slot is not None:  # "HH:MM", or "HH:MM:30" for the mid-minute check while holding
                    pending_hm, pending_at = slot, time.monotonic()
                    pending_state = book.state(now, self.book)
                    book.decided.add(slot)  # one question per slot, however long the reply takes (a hung one: next free slot)
                    pending = asyncio.create_task(asyncio.to_thread(book.decider.decide, pending_state))
                if book.live_flag is not None and self._llm_buyer_live is not None and hm >= "15:30":
                    if self._llm_buyer_live.turn_off_if_on(source="day_end"):
                        self._log.info("llm_buyer live auto-off at session end")
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("llm_buyer book failed: %s", exc)
                await asyncio.sleep(1.0)

    def _expiry_dry_event(self, book: str, ev: dict[str, Any]) -> None:
        """Log the dry-run orders for a paper event; an entry also gets a read-only margin check off the loop."""
        dry = self._expiry_dry_run
        if dry is None:
            return
        orders = dry.on_event(book, ev)
        if ev.get("event") == "open" and orders:
            try:
                asyncio.get_running_loop().create_task(asyncio.to_thread(dry.check_margin, book, ev, orders))
            except RuntimeError:  # no running loop (tests): skip the network check
                pass

    def _kite_basket_margin(self, orders: list[dict[str, Any]]) -> dict[str, Any]:
        """Read-only Kite margin for an order basket (hedge benefit included) and the funds available. Places nothing."""
        client = KiteOrderClient(self.credentials_path)
        with client._client() as c:
            r = c.post("/margins/basket", params={"consider_positions": "false"}, json=orders)
            body = r.json() if r.content else {}
            if r.status_code >= 400:
                raise RuntimeError(str(body.get("message") or r.status_code))
            final = ((body.get("data") or {}).get("final") or {}) if isinstance(body, dict) else {}
        return {"required": round(float(final.get("total") or 0.0), 2), "available": round(client.equity_available(), 2)}

    async def _paper_g2t10_loop(self, book: PaperG2T10) -> None:
        """G2T10 baseline: every second with the LLM buyer's feed (today's 1-minute bars, ATM symbols); paper only."""
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5 and book.position is None:
                    await asyncio.sleep(30.0)
                    continue
                book._new_day(now.strftime("%Y-%m-%d"))  # so decision_due sees today's state
                due = book.decision_due(now) and "nifty" in self.notebooks
                feed = self.build_feed("nifty") if due else {}  # built once a minute, not every second
                nb = self.notebooks.get("nifty")
                if feed and not feed.get("error") and nb and nb.bar_builder:
                    day_prefix = now.strftime("%Y-%m-%d")
                    feed = {**feed, "bars_today": [b for b in nb.bar_builder.bars[-400:]
                                                   if str(b.get("t") or "").startswith(day_prefix)]}
                    if getattr(book, "wants_prev_day", False):  # LLM Buy V2: yesterday's open/high/low/close
                        prev_day = prev_day_ohlc(list(nb.bar_builder.bars), day_prefix)
                        if prev_day:
                            feed["prev_day"] = prev_day
                if book.position is None and self._agent_gates and not self._agent_gates.entries_allowed(book.strategy, now):
                    book.last_reject = "gate_paused"
                else:
                    book.on_frame(now=now, feed=feed, book=self.book)
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("%s book failed: %s", book.strategy, exc)
                await asyncio.sleep(1.0)

    async def _refresh_gamma_oi(self, now: datetime) -> None:
        """Load the previous session's open interest once a trading morning; retry every 10 min."""
        gamma = self._gamma_oi
        if gamma is None or now.weekday() >= 5 or now.hour < 9:
            return
        if gamma.rows and gamma.day == previous_trading_day(now.date()).isoformat():
            return
        if time.monotonic() - self._gamma_oi_tried_at < 600.0:
            return
        self._gamma_oi_tried_at = time.monotonic()
        try:
            if not await gamma.ensure(now.date()):
                self._log.warning("gamma regime: no NSE open interest for the previous session yet")
        except Exception as exc:  # noqa: BLE001 - logging aid only
            self._log.warning("gamma regime: open interest load failed: %s", exc)

    def _gamma_reading(self, now: datetime, nb: NotebookRuntime | None) -> dict[str, Any] | None:
        if self._gamma_oi is None:
            return None
        vix = quote_ltp(self.book.get(VIX_SYMBOLS[0])) if VIX_SYMBOLS else None
        return self._gamma_oi.reading(spot=self._spot(nb), vix=vix, now=now)

    async def _paper_weekly_loop(self) -> None:
        """Weekly NIFTY selling and expiry-week selling paper books. Positions carry overnight."""
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5:
                    await asyncio.sleep(30.0)
                    continue
                nb = self.notebooks.get("nifty")
                expiry = option_symbol = atm = None
                strikes: list[int] = []
                if nb and nb.enabled and nb.universe:
                    expiry = nb.universe.expiry
                    option_symbol = nb.universe.option_symbol
                    strikes = list((nb.chain_cache or ([], [], []))[0])
                    if nb.atm:
                        atm = int(nb.atm.strike)
                for name, book in self._paper_weekly.items():
                    try:  # one book failing must not stop the other's entry, stop or expiry close
                        allow = self._agent_gates.entries_allowed(name, now) if self._agent_gates else True
                        book.on_frame(
                            now=now,
                            book=self.book,
                            expiry=expiry,
                            strikes=strikes,
                            option_symbol=option_symbol,
                            atm=atm,
                            allow_entry=allow,
                        )
                    except Exception as exc:  # noqa: BLE001
                        self._log.warning("%s paper book failed: %s", name, exc)
                vix = quote_ltp(self.book.get(VIX_SYMBOLS[0])) if (self._paper_expiry and VIX_SYMBOLS) else None
                chains = {"nifty": (expiry, strikes, option_symbol, atm)}
                snb = self.notebooks.get("sensex")
                if snb and snb.enabled and snb.universe:
                    chains["sensex"] = (snb.universe.expiry, list((snb.chain_cache or ([], [], []))[0]),
                                        snb.universe.option_symbol, int(snb.atm.strike) if snb.atm else None)
                for name, ebook in self._paper_expiry.items():
                    try:
                        index = EXPIRY_SELL_BOOKS[name]["index"]
                        e_exp, e_strikes, e_sym, e_atm = chains.get(index, (None, [], None, None))
                        if ebook.position is None:  # lot follows the exchange's contract for a new trade
                            ebook.lot_size = self._index_option_lot(index)
                        allow = self._agent_gates.entries_allowed(name, now) if self._agent_gates else True
                        ebook.on_frame(now=now, book=self.book, expiry=e_exp, strikes=e_strikes, option_symbol=e_sym,
                                       atm=e_atm, vix=vix, allow_entry=allow)
                    except Exception as exc:  # noqa: BLE001
                        self._log.warning("%s paper book failed: %s", name, exc)
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("weekly option-selling book failed: %s", exc)
                await asyncio.sleep(1.0)

    async def _paper_factor_loop(self) -> None:
        """factor_paper book. Separate ledger. Does not place broker orders."""
        if self._paper_factor is None:
            return
        interval = max(1.0, STREAM_INTERVAL_MS / 1000.0)
        while True:
            try:
                now = datetime.now(IST)
                if now.weekday() >= 5 and self._paper_factor.position is None:
                    await asyncio.sleep(30.0)
                    continue
                _feed, ce, pe, atm = self._paper_option_ctx()
                nifty_nb = self.notebooks.get("nifty")
                spot = spot_open = vix = vix_open = fut_oi = None
                if nifty_nb is not None:
                    spot = self._spot(nifty_nb)
                    spot_open = quote_session_open(self.book.get(nifty_nb.config.symbol))
                    if nifty_nb.universe is not None:
                        fut_oi = quote_oi(self.book.get(nifty_nb.universe.fut_symbol))
                if VIX_SYMBOLS:
                    vix_row = self.book.get(VIX_SYMBOLS[0])
                    vix = quote_ltp(vix_row)
                    vix_open = quote_session_open(vix_row)
                allow = (
                    self._agent_gates.entries_allowed(FACTOR_STRATEGY, now)
                    if self._agent_gates
                    else True
                )
                self._paper_factor.on_frame(
                    now=now,
                    book=self.book,
                    spot=spot,
                    spot_open=spot_open,
                    vix=vix,
                    vix_open=vix_open,
                    fut_oi=fut_oi,
                    ce_symbol=ce,
                    pe_symbol=pe,
                    atm=atm,
                    allow_new_entries=allow,
                )
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("factor_paper book failed: %s", exc)
                await asyncio.sleep(1.0)

    async def _agent_loop(self) -> None:
        """Periodic agent advise (scorecard autopilot or LLM; not every tick)."""
        if self._agent is None:
            return
        while True:
            try:
                if self._agent.due():
                    await asyncio.to_thread(self._agent.advise)
                await asyncio.sleep(15.0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("agent advise loop failed: %s", exc)
                await asyncio.sleep(30.0)

    def _run_book_policy(self, now: datetime | None = None) -> dict[str, Any]:
        """Regime allocation + kill switches onto agent_gates (manual wins)."""
        if self._agent_gates is None:
            return {"ok": False, "error": "gates_missing"}
        now = now or datetime.now(IST)
        adx_val = self.adx
        feed = self.build_feed("nifty") if "nifty" in self.notebooks else {}
        if isinstance(feed, dict) and feed.get("adx") is not None:
            try:
                adx_val = float(feed["adx"])
            except (TypeError, ValueError):
                pass
        if adx_val is not None and adx_val >= ADX_TREND:
            adx_regime = "trend"
        elif adx_val is not None and adx_val < ADX_RANGE:
            adx_regime = "range"
        else:
            adx_regime = "mixed"
        out = apply_book_policy(
            self._agent_gates,
            data_dir=self.data_dir,
            adx=adx_val,
            adx_regime=adx_regime,
            now=now,
        )
        self._last_book_policy = out
        if out.get("applied"):
            self._log.info(
                "book policy regime=%s applied=%s",
                out.get("regime"),
                [a.get("book") for a in out["applied"]],
            )
        return out

    async def _book_policy_loop(self) -> None:
        """Apply lean regime→books policy about once a minute."""
        while True:
            try:
                await asyncio.to_thread(self._run_book_policy)
                await asyncio.sleep(60.0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log.warning("book policy loop failed: %s", exc)
                await asyncio.sleep(60.0)

    def _agent_tape_ready(self) -> bool:
        nifty_nb = self.notebooks.get("nifty")
        spot = self._spot(nifty_nb) if nifty_nb else None
        feed, ce_sym, pe_sym, atm = self._paper_option_ctx()
        ce = feed.get("ce")
        pe = feed.get("pe")
        return spot is not None and atm is not None and ce is not None and pe is not None

    def _agent_market_context(self) -> dict[str, Any]:
        now = datetime.now(IST)
        nifty_nb = self.notebooks.get("nifty")
        feed = self.build_feed("nifty") if nifty_nb else {}
        frame = self.build_frame("nifty") if nifty_nb else {}
        spot = self._spot(nifty_nb) if nifty_nb else None
        atm = frame.get("atm_strike") if isinstance(frame, dict) else None
        ce = feed.get("ce")
        pe = feed.get("pe")
        skew = None
        if ce is not None and pe is not None:
            try:
                skew = round(float(ce) - float(pe), 2)
            except (TypeError, ValueError):
                skew = None
        square = datetime(now.year, now.month, now.day, 15, 14, tzinfo=IST)
        mins = max(0, int((square - now).total_seconds() // 60))
        paper = self.paper_snapshot()
        combo = (paper.get("combo") or {}) if isinstance(paper, dict) else {}
        impulse = (paper.get("impulse_fade") or {}) if isinstance(paper, dict) else {}
        chain = frame.get("chain") if isinstance(frame, dict) else None
        pcr = feed.get("pcr")
        max_pain = feed.get("max_pain")
        if isinstance(chain, dict):
            pcr = pcr if pcr is not None else chain.get("pcr")
            max_pain = max_pain if max_pain is not None else chain.get("max_pain")
        # Market tape cues always (from bars). Book pause only stops that book's trades.
        combo_entries_on = self._paper_combo is not None and (
            self._agent_gates is None or self._agent_gates.entries_allowed("combo", now)
        )
        impulse_entries_on = self._paper_scalp is not None and (
            self._agent_gates is None
            or self._agent_gates.entries_allowed("impulse_fade", now)
        )
        combo_row, _tip = self._cached_combo_row(now)
        combo_signal = None
        combo_side = None  # lasting confluence regime (B/S); signal is flip-only
        if isinstance(combo_row, dict):
            combo_signal = combo_row.get("signal") or None
            combo_side = combo_row.get("side") or None
        impulse_delta = None
        impulse_fade_side = None
        try:
            from atlas_lite.paper_impulse_fade import MIN_IMPULSE, fade_side, impulse_pts

            closes = self._paper_scalp_closes(now)
            impulse_delta = impulse_pts(closes)
            if impulse_delta is not None and abs(float(impulse_delta)) >= float(
                MIN_IMPULSE
            ):
                impulse_fade_side = fade_side(impulse_delta)
            else:
                impulse_fade_side = None
        except Exception:  # noqa: BLE001
            impulse_delta = None
            impulse_fade_side = None
        adx_val = feed.get("adx") if feed.get("adx") is not None else self.adx
        pdi_val = getattr(nifty_nb, "pdi", None) if nifty_nb is not None else None
        mdi_val = getattr(nifty_nb, "mdi", None) if nifty_nb is not None else None
        try:
            adx_f = float(adx_val) if adx_val is not None else None
        except (TypeError, ValueError):
            adx_f = None
        if adx_f is None:
            adx_regime = None
        elif adx_f >= 22:
            adx_regime = "trend"
        elif adx_f < 18:
            adx_regime = "range"
        else:
            adx_regime = "mixed"
        # Intraday direction vs session open (day chg vs yesterday is kept separately).
        spot_chg_open = None
        if nifty_nb is not None:
            try:
                spot_chg_open = quote_change_from_open_pct(
                    self.book.get(nifty_nb.config.symbol)
                )
            except Exception:  # noqa: BLE001
                spot_chg_open = None
        # Richness vs put-call parity: (CE-PE) − (F_opt−ATM).
        # Scale monthly fut basis down to weekly option DTE (not raw fut LTP).
        skew_raw = skew
        skew_rich = None
        atm_used = atm if atm is not None else feed.get("atm")
        fut = None
        days_to_expiry = None
        fut_days_to_expiry = None
        if nifty_nb is not None and getattr(nifty_nb, "universe", None) is not None:
            uni = nifty_nb.universe
            try:
                fut = quote_ltp(self.book.get(uni.fut_symbol))
            except Exception:  # noqa: BLE001
                fut = None
            try:
                days_to_expiry = max(0, (uni.expiry - now.date()).days)
            except Exception:  # noqa: BLE001
                days_to_expiry = None
            try:
                if getattr(uni, "fut_expiry", None) is not None:
                    fut_days_to_expiry = max(0, (uni.fut_expiry - now.date()).days)
            except Exception:  # noqa: BLE001
                fut_days_to_expiry = None
        forward = None
        carry_pts = None
        try:
            if spot is not None:
                forward, carry_pts = option_carry_from_fut(
                    float(spot),
                    float(fut) if fut is not None else None,
                    option_dte=days_to_expiry,
                    fut_dte=fut_days_to_expiry,
                )
            if (
                ce is not None
                and pe is not None
                and forward is not None
                and atm_used is not None
            ):
                skew_rich = round(
                    float(ce) - float(pe) - (float(forward) - float(atm_used)), 2
                )
        except (TypeError, ValueError):
            skew_rich = None
        structure = {
            "ok": False,
            "reason": "no_bars",
            "bias": "unknown",
            "trap": None,
            "cues": [],
        }
        try:
            builder = nifty_nb.bar_builder if nifty_nb is not None else None
            raw_bars = list(builder.bars) if builder is not None else []
            forming = None
            if builder is not None and getattr(builder, "_current_key", None):
                forming = str(builder._current_key)
            structure = build_structure_expert(
                raw_bars, spot=float(spot) if spot is not None else None, forming_key=forming
            )
        except Exception:  # noqa: BLE001
            structure = {
                "ok": False,
                "reason": "structure_build_failed",
                "bias": "unknown",
                "trap": None,
                "cues": [],
            }
        return {
            "as_of": now.isoformat(),
            "clock": {
                "ist": now.isoformat(),
                "weekday": now.weekday(),
                "minutes_to_square_off": mins,
            },
            "spot": spot,
            # Day chg = vs prior close (can stay green in an intraday selloff).
            "spot_chg_pct": feed.get("nifty_chg") or feed.get("index_nifty_chg"),
            # Intraday chg = vs today's open — primary direction for the agent.
            "spot_chg_open_pct": spot_chg_open,
            "atm": atm_used,
            "fut": fut,
            "forward": forward,
            "days_to_expiry": days_to_expiry,
            "fut_days_to_expiry": fut_days_to_expiry,
            "carry_pts": carry_pts,
            "adx": adx_val,
            "pdi": pdi_val,
            "mdi": mdi_val,
            "adx_hint": feed.get("adx_hint") or self.adx_hint,
            "adx_regime": adx_regime,
            "ivp": feed.get("ivp"),
            "pcr": pcr,
            "max_pain": max_pain,
            "ce": ce,
            "pe": pe,
            "ce_symbol": feed.get("ce_symbol"),
            "pe_symbol": feed.get("pe_symbol"),
            "ce_pe_skew": skew_raw,
            "ce_pe_skew_rich": skew_rich,
            "combo": {
                "enabled": self._paper_combo is not None,
                "entries_allowed": combo_entries_on,
                "position": combo.get("position"),
                "day_pnl": combo.get("day_pnl"),
                "entries_today": combo.get("entries_today"),
                "side": combo_side,
                "signal": combo_signal,
                "bull": combo_row.get("bull") if isinstance(combo_row, dict) else None,
                "bear": combo_row.get("bear") if isinstance(combo_row, dict) else None,
            },
            "impulse": {
                "enabled": self._paper_scalp is not None,
                "entries_allowed": impulse_entries_on,
                "position": impulse.get("position"),
                "day_pnl": impulse.get("day_pnl"),
                "entries_today": impulse.get("entries_today"),
                "delta": impulse_delta,
                "fade_side": impulse_fade_side,
            },
            # 1m candle / sweep / trap cues (code-computed; cite only these fields).
            "structure": structure,
        }

    def _agent_propose_entry(
        self,
        *,
        side: str,
        style: str = "long",
        reason: str = "",
        spot: float | None = None,
    ) -> dict[str, Any]:
        if self._paper_agent is None:
            return {"ok": False, "rejected": "agent_book_disabled"}
        if self._agent_gates is not None and not self._agent_gates.entries_allowed("agent"):
            return {"ok": False, "rejected": "agent_gate_blocked"}
        return self._paper_agent.propose_entry(
            side=side,
            style=style,
            reason=reason,
            spot=spot,
        )

    def _agent_propose_exit(self, *, reason: str = "") -> dict[str, Any]:
        if self._paper_agent is None:
            return {"ok": False, "rejected": "agent_book_disabled"}
        mark = None
        pos = self._paper_agent.position
        if pos is not None and self.book is not None:
            # Same CE/PE resolution as PaperAgent.on_frame (not only pos.symbol).
            ce = quote_ltp(self.book.get(pos.ce_symbol))
            pe = quote_ltp(self.book.get(pos.pe_symbol))
            mark = ce if pos.side == "ce" else pe
            if mark is None:
                mark = quote_ltp(self.book.get(pos.symbol))
        return self._paper_agent.propose_exit(reason=reason, mark=mark)

    def agent_status(self) -> dict[str, Any]:
        if self._agent is None:
            body = {
                "ok": True,
                "enabled": False,
                "has_credentials": bool(read_llm_credentials()),
                "gates": self._agent_gates.snapshot().get("gates") if self._agent_gates else {},
            }
        else:
            body = self._agent.status()
        if self._last_book_policy is not None:
            body["book_policy"] = {
                "regime": self._last_book_policy.get("regime"),
                "adx": self._last_book_policy.get("adx"),
                "ts": self._last_book_policy.get("ts"),
                "applied": self._last_book_policy.get("applied") or [],
                "desired": self._last_book_policy.get("desired") or {},
            }
        live = (
            self._agent_live.snapshot()
            if self._agent_live is not None
            else AgentLiveFlag(self.data_dir / LIVE_FLAG_NAME).snapshot()
        )
        body["live"] = live
        body["live_orders"] = bool(live.get("enabled"))
        if self._paper_agent is not None:
            body["agent_book_enabled"] = True
            body["agent_position_live"] = bool(
                self._paper_agent.position and self._paper_agent.position.live
            )
        else:
            body["agent_book_enabled"] = False
            body["agent_position_live"] = False
        return body

    def agent_advise(self, *, dry_run: bool = False, force: bool = False) -> dict[str, Any]:
        if self._agent is None:
            return {"ok": False, "error": "agent_disabled"}
        return self._agent.advise(dry_run=dry_run, force=force)

    def set_agent_gate(
        self,
        book: str,
        mode: str,
        *,
        until: str | None = None,
        reason: str | None = None,
        source: str = "manual",
    ) -> dict[str, Any]:
        if self._agent_gates is None:
            self._agent_gates = AgentGateStore(self.data_dir / "agent_gates.json")
        return self._agent_gates.set_gate(
            book, mode, until=until, reason=reason, source=source  # type: ignore[arg-type]
        )

    def flatten_short_ic(self) -> dict[str, Any]:
        """Close the short iron condor at live quotes and stop new opens for today."""
        book = self._paper_short_ic
        if book is None:
            return {"ok": False, "error": "short_ic_disabled"}
        return book.flatten(datetime.now(IST), self.book)

    def approve_ai_agent(self) -> dict[str, Any]:
        """Accept the current promoted AI-agent fit for real paper opens."""
        book = self._paper_ai_agent
        if book is None:
            return {"ok": False, "error": "ai_agent_disabled"}
        return book.approve()

    def set_agent_live(self, enabled: bool, *, source: str = "ui") -> dict[str, Any]:
        """Enable or disable real Kite orders for agent_paper. Off by default."""
        if self._agent_live is None:
            self._agent_live = AgentLiveFlag(self.data_dir / LIVE_FLAG_NAME)
        return self._agent_live.set_enabled(bool(enabled), source=source)

    def _ledger_today(self, path: Path, today: str) -> list[dict[str, Any]]:
        """Today's open/close/partial_close/leg_stop lines of one ledger, read incrementally (new bytes only)."""
        with _MARKS_LOCK:
            return list(self._ledger_today_locked(path, today))

    def _ledger_today_locked(self, path: Path, today: str) -> list[dict[str, Any]]:
        cache = self.__dict__.setdefault("_marks_tail", {})
        st = cache.get(str(path))
        try:
            size = path.stat().st_size
        except OSError:
            return []
        if st is None or st["day"] != today or size < st["pos"]:
            st = {"day": today, "pos": 0, "rows": [], "rest": b""}
            cache[str(path)] = st
        if size > st["pos"]:
            with path.open("rb") as fh:
                fh.seek(st["pos"])
                chunk = st["rest"] + fh.read(size - st["pos"])
            st["pos"] = size
            lines = chunk.split(b"\n")
            st["rest"] = lines.pop()  # a line still being written
            for raw in lines:
                if not raw or b'"decision"' in raw[:40] or today.encode() not in raw:
                    continue
                try:
                    ev = json.loads(raw)
                except ValueError:
                    continue
                if ev.get("day") == today and ev.get("event") in MARK_EVENTS:
                    st["rows"].append(ev)
        return st["rows"]

    def paper_marks(self, nb: str = "nifty", day: str | None = None) -> dict[str, Any]:
        """Open paper option legs and today's paper trade events for one index, for the option chain tags and the
        chart markers. Display only."""
        runtime = self.notebooks.get(nb)
        chain_syms: set[str] = set()
        if runtime and runtime.chain_cache:
            chain_syms = set(runtime.chain_cache[1]) | set(runtime.chain_cache[2])
        today = day or datetime.now(IST).strftime("%Y-%m-%d")
        legs: list[dict[str, Any]] = []

        def add_leg(book: str, symbol: str, strike: int, opt: str, side: str, entry: float | None,
                    stop: float | None = None, stopped: bool = False) -> None:
            mark = quote_ltp(self.book.get(symbol))
            pnl_pt = None
            if mark is not None and entry is not None and not stopped:
                pnl_pt = round((mark - entry) if side == "B" else (entry - mark), 2)
            legs.append({"book": book, "label": MARK_LABELS.get(book, book), "symbol": symbol,
                         "strike": int(strike), "opt": opt, "side": side, "entry": entry, "mark": mark,
                         "pnl_pts": pnl_pt, "stop": stop, "stopped": stopped, "on_chain": symbol in chain_syms})

        books: dict[str, str] = {}  # book -> index
        for name, eb in self._paper_expiry.items():
            index = EXPIRY_SELL_BOOKS.get(name, {}).get("index", "nifty")
            books[name] = index
            if index != nb or eb.position is None:
                continue
            for leg in eb.position.legs:
                add_leg(name, leg.symbol, leg.strike, leg.opt, "S" if leg.sign < 0 else "B", leg.fill,
                        stop=round(leg.entry * (1 + eb.stop), 2) if leg.sign < 0 else None, stopped=leg.exit is not None)
        if self._llm_buyer is not None:
            books["llm_buyer"] = "nifty"
            pos = self._llm_buyer.position
            if nb == "nifty" and pos is not None:
                add_leg("llm_buyer", pos.symbol, pos.strike, pos.leg.upper(), "B", pos.fill)
        for key, g2 in (("g2t10", self._paper_g2t10), ("model_vote", self._paper_model_vote),
                        ("model_vote_aggr", self._paper_model_vote_aggr), ("darvas_st", self._paper_darvas_st),
                        ("supertrend_1m", self._paper_supertrend_1m), ("size_colour", self._paper_size_colour),
                        ("us_fade", self._paper_us_fade), ("stretch_1400", self._paper_stretch),
                        ("stretch_060_1510", self._paper_stretch_060), ("llm_buy_v2", self._paper_llm_buy_v2),
                        ("llm_buy_v3", self._paper_llm_buy_v3)):
            if g2 is None:
                continue
            books[key] = "nifty"
            gp = g2.position
            if nb == "nifty" and isinstance(gp, dict) and gp.get("symbol"):
                add_leg(key, str(gp["symbol"]), int(gp.get("strike") or 0), str(gp.get("leg") or "")[-2:].upper(),
                        "B", _num(gp.get("fill")))
        if self._paper_vol_buy is not None:
            books["vol_buy"] = "nifty"
            vp = self._paper_vol_buy.position
            if nb == "nifty" and vp is not None:
                add_leg("vol_buy", str(vp["ce_symbol"]), int(vp.get("strike") or 0), "CE", "B", _num(vp.get("ce_fill")))
                add_leg("vol_buy", str(vp["pe_symbol"]), int(vp.get("strike") or 0), "PE", "B", _num(vp.get("pe_fill")))

        bars = list(runtime.bar_builder.bars) if runtime and runtime.bar_builder else []
        nifty_at = {str(b.get("t") or "")[11:16]: b.get("c") for b in bars if str(b.get("t") or "").startswith(today)}
        events: list[dict[str, Any]] = []
        files = {name: self.data_dir / EXPIRY_SELL_BOOKS[name]["ledger"] for name in self._paper_expiry
                 if name in EXPIRY_SELL_BOOKS}
        if self._llm_buyer is not None:
            files["llm_buyer"] = self._llm_buyer.path
        if self._paper_g2t10 is not None:
            files["g2t10"] = self._paper_g2t10.path
        if self._paper_model_vote is not None:
            files["model_vote"] = self._paper_model_vote.path
        if self._paper_model_vote_aggr is not None:
            files["model_vote_aggr"] = self._paper_model_vote_aggr.path
        if self._paper_darvas_st is not None:
            files["darvas_st"] = self._paper_darvas_st.path
        if self._paper_supertrend_1m is not None:
            files["supertrend_1m"] = self._paper_supertrend_1m.path
        if self._paper_size_colour is not None:
            files["size_colour"] = self._paper_size_colour.path
        if self._paper_vol_buy is not None:
            files["vol_buy"] = self._paper_vol_buy.path
        if self._paper_us_fade is not None:
            files["us_fade"] = self._paper_us_fade.path
        if self._paper_stretch is not None:
            files["stretch_1400"] = self._paper_stretch.path
        if self._paper_stretch_060 is not None:
            files["stretch_060_1510"] = self._paper_stretch_060.path
        if self._paper_chain_scalp is not None:
            files["chain_scalp"] = self._paper_chain_scalp.path
        if self._paper_llm_buy_v2 is not None:
            files["llm_buy_v2"] = self._paper_llm_buy_v2.path
        if self._paper_llm_buy_v3 is not None:
            files["llm_buy_v3"] = self._paper_llm_buy_v3.path
        for name, path in files.items():
            if books.get(name) != nb:
                continue
            for ev in self._ledger_today(Path(path), today):
                ts = str(ev.get("ts") or "")
                hm = ts[11:16]
                kind = ev.get("event")
                sell_book = name in self._paper_expiry
                if kind == "open":
                    action = "SELL" if sell_book else "BUY"
                elif kind == "leg_stop":
                    action = "STOP"
                else:
                    action = "EXIT" if kind == "close" else "LOT 1"
                sym = str(ev.get("symbol") or ev.get("leg") or "")  # leg_stop lines name the stopped leg in "leg"
                short = ",".join(x.split(":")[-1][-7:] for x in sym.split(",") if x)
                events.append({"book": name, "label": MARK_LABELS.get(name, name), "ts": ts, "hm": hm,
                               "kind": kind, "action": action, "symbols": short,
                               "price": _num(ev.get("exit") if kind != "open" else ev.get("fill", ev.get("credit_fill"))),
                               "pnl": _num(ev.get("pnl")), "nifty": nifty_at.get(hm)})
        events.sort(key=lambda e: e["ts"])
        return {"ok": True, "nb": nb, "day": today, "legs": legs, "events": events}

    def paper_snapshot(self) -> dict[str, Any]:
        if self._paper is None:
            body: dict[str, Any] = {
                "ok": True,
                "mode": "paper",
                "enabled": False,
                "live_orders": False,
            }
        else:
            body = self._paper.snapshot(book=self.book)
            body["enabled"] = True
            feed = self.build_feed()
            now = datetime.now(IST)
            regime = evaluate_paper_regime(feed, now=now)
            long_ev = regime.get("long") or {}
            fly_ev = regime.get("fly") or {}
            body["tape_ready"] = bool(long_ev.get("ready"))
            body["tape_failing"] = long_ev.get("failing_gates") or []
            body["tape_missing"] = long_ev.get("missing_gates") or []
            body["fly_ready"] = bool(fly_ev.get("ready"))
            body["fly_failing"] = fly_ev.get("failing_gates") or []
            body["fly_missing"] = fly_ev.get("missing_gates") or []
            body["regime"] = regime.get("strategy")
            body["tape_in_window"] = in_paper_entry_window(now)
            body["realised_vol"] = regime.get("realised_vol")
            body["implied_vol"] = regime.get("implied_vol")
            body["straddle_edge"] = regime.get("straddle_edge")
            body["iv_chg_5d"] = feed.get("iv_chg_5d")
        if self._paper_vwap is None:
            body["vwap_long"] = {
                "ok": True,
                "mode": "paper",
                "enabled": False,
                "live_orders": False,
                "book": VWAP_STRATEGY,
            }
        else:
            nifty_nb = self.notebooks.get("nifty")
            spot = self._spot(nifty_nb) if nifty_nb else None
            vwap_body = self._paper_vwap.snapshot(spot=spot)
            vwap_body["enabled"] = True
            body["vwap_long"] = vwap_body
        if self._paper_short is None:
            body["short_straddle"] = {
                "ok": True,
                "mode": "paper",
                "enabled": False,
                "live_orders": False,
                "book": SHORT_STR_STRATEGY,
            }
        else:
            short_body = self._paper_short.snapshot(book=self.book)
            short_body["enabled"] = True
            body["short_straddle"] = short_body
        if self._paper_skew is None:
            body["skew_fade"] = {
                "ok": True,
                "mode": "paper",
                "enabled": False,
                "live_orders": False,
                "book": SKEW_FADE_STRATEGY,
            }
        else:
            skew_body = self._paper_skew.snapshot(book=self.book)
            skew_body["enabled"] = True
            body["skew_fade"] = skew_body
        if self._paper_lic is None:
            body["long_iron_condor"] = {
                "ok": True,
                "mode": "paper",
                "enabled": False,
                "live_orders": False,
                "book": LONG_IC_STRATEGY,
            }
        else:
            lic_body = self._paper_lic.snapshot(book=self.book)
            lic_body["enabled"] = True
            body["long_iron_condor"] = lic_body
        if self._paper_theta is None:
            body["theta_cliff"] = {
                "ok": True,
                "mode": "paper",
                "enabled": False,
                "live_orders": False,
                "book": THETA_CLIFF_STRATEGY,
            }
        else:
            theta_body = self._paper_theta.snapshot(book=self.book)
            theta_body["enabled"] = True
            body["theta_cliff"] = theta_body
        if self._paper_short_ic is None:
            body["short_iron_condor"] = {
                "ok": True,
                "mode": "paper",
                "enabled": False,
                "live_orders": False,
                "book": SHORT_IC_STRATEGY,
            }
        else:
            sic_body = self._paper_short_ic.snapshot(book=self.book)
            sic_body["enabled"] = True
            body["short_iron_condor"] = sic_body
        if self._paper_scalp is None:
            body["impulse_fade"] = {
                "ok": True,
                "mode": "paper",
                "enabled": False,
                "live_orders": False,
                "book": IMPULSE_FADE_STRATEGY,
            }
        else:
            scalp_body = self._paper_scalp.snapshot(book=self.book)
            scalp_body["enabled"] = True
            body["impulse_fade"] = scalp_body
        if self._paper_combo is None:
            body["combo"] = {
                "ok": True,
                "mode": "paper",
                "enabled": False,
                "live_orders": False,
                "book": COMBO_STRATEGY,
            }
        else:
            combo_body = self._paper_combo.snapshot(book=self.book)
            combo_body["enabled"] = True
            body["combo"] = combo_body
        if self._paper_ict is None:
            body["ict"] = {
                "ok": True,
                "mode": "paper",
                "enabled": False,
                "live_orders": False,
                "book": ICT_STRATEGY,
            }
        else:
            ict_body = self._paper_ict.snapshot(book=self.book)
            ict_body["enabled"] = True
            body["ict"] = ict_body
        if self._paper_agent is None:
            body["agent"] = {
                "ok": True,
                "mode": "paper",
                "enabled": False,
                "live_orders": False,
                "book": AGENT_STRATEGY,
            }
        else:
            nifty_nb = self.notebooks.get("nifty")
            spot = self._spot(nifty_nb) if nifty_nb else None
            agent_body = self._paper_agent.snapshot(book=self.book, spot=spot)
            agent_body["enabled"] = True
            body["agent"] = agent_body
        if self._paper_ai_agent is None:
            body["ai_agent"] = {
                "ok": True,
                "mode": "paper",
                "enabled": False,
                "live_orders": False,
                "book": AI_AGENT_STRATEGY,
                "name": "AI agent",
                "promoted": False,
                "approved": False,
                "can_open": False,
            }
        else:
            nifty_nb = self.notebooks.get("nifty")
            spot = self._spot(nifty_nb) if nifty_nb else None
            ai_body = self._paper_ai_agent.snapshot(book=self.book, spot=spot)
            ai_body["enabled"] = True
            body["ai_agent"] = ai_body
        for name, cfg in SCALPER_V3_VARIANTS.items():
            vbook = self._paper_v3_variants.get(name)
            body[name] = (
                vbook.snapshot(self.book)
                if vbook is not None
                else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": name, "name": cfg["name"]}
            )
        body[SCALPER_V3_STRATEGY] = (
            self._paper_v3.snapshot(self.book)
            if self._paper_v3 is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": SCALPER_V3_STRATEGY, "name": "Scalper v3"}
        )
        body[LONG_STRADDLE_TP20_STRATEGY] = (
            self._paper_long_str_tp20.snapshot(self.book)
            if self._paper_long_str_tp20 is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False,
                  "book": LONG_STRADDLE_TP20_STRATEGY, "name": "Long straddle +20% TP"}
        )
        for name, cfg in LONG_STRADDLE_VARIANTS.items():
            vbook = self._paper_long_str_variants.get(name)
            body[name] = (
                vbook.snapshot(self.book)
                if vbook is not None
                else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": name, "name": cfg["name"]}
            )
        body[LONG_STRADDLE_STRATEGY] = (
            self._paper_long_str.snapshot(self.book)
            if self._paper_long_str is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": LONG_STRADDLE_STRATEGY,
                  "name": "Long straddle"}
        )
        for name, cfg in WEEKLY_SELL_BOOKS.items():
            wbook = self._paper_weekly.get(name)
            body[name] = (
                wbook.snapshot(self.book)
                if wbook is not None
                else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": name, "name": cfg["name"]}
            )
        for name, cfg in EXPIRY_SELL_BOOKS.items():
            ebook = self._paper_expiry.get(name)
            body[name] = (
                ebook.snapshot(self.book)
                if ebook is not None
                else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": name, "name": cfg["name"]}
            )
            if ebook is not None and self._expiry_dry_run is not None and name in DRY_RUN_BOOKS:
                body[name]["dry_run"] = self._expiry_dry_run.snapshot(name, datetime.now(IST).strftime("%Y-%m-%d"))
        body["llm_buyer"] = (
            {**self._llm_buyer.snapshot(self.book), "waiting": self._buyer_waiting(self._llm_buyer)}
            if self._llm_buyer is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": "llm_buyer",
                  "name": "LLM buyer"}
        )
        body["g2t10"] = (
            self._paper_g2t10.snapshot(self.book)
            if self._paper_g2t10 is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": "g2t10",
                  "name": "G2T10 · coded baseline"}
        )
        body["model_vote"] = (
            self._paper_model_vote.snapshot(self.book)
            if self._paper_model_vote is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": "model_vote",
                  "name": "Model vote buyer · no LLM"}
        )
        body["vol_buy"] = (
            self._paper_vol_buy.snapshot(self.book)
            if self._paper_vol_buy is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": "vol_buy",
                  "name": VOL_BUY_NAME}
        )
        body["size_colour"] = (
            self._paper_size_colour.snapshot(self.book)
            if self._paper_size_colour is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": "size_colour",
                  "name": SIZE_COLOUR_NAME}
        )
        body["supertrend_1m"] = (
            self._paper_supertrend_1m.snapshot(self.book)
            if self._paper_supertrend_1m is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": "supertrend_1m",
                  "name": SUPERTREND_1M_NAME}
        )
        body["darvas_st"] = (
            self._paper_darvas_st.snapshot(self.book)
            if self._paper_darvas_st is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": "darvas_st",
                  "name": DARVAS_ST_NAME}
        )
        body["model_vote_aggr"] = (
            self._paper_model_vote_aggr.snapshot(self.book)
            if self._paper_model_vote_aggr is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": "model_vote_aggr",
                  "name": MODEL_VOTE_AGGR_NAME}
        )
        body["us_fade"] = (
            self._paper_us_fade.snapshot(self.book)
            if self._paper_us_fade is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": "us_fade",
                  "name": "US-fade watch · no LLM"}
        )
        body["stretch_1400"] = (
            self._paper_stretch.snapshot(self.book)
            if self._paper_stretch is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": "stretch_1400",
                  "name": "14:00 stretch watch · no LLM"}
        )
        body["chain_scalp"] = (
            self._paper_chain_scalp.snapshot()
            if self._paper_chain_scalp is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": "chain_scalp",
                  "name": "Chain-mispricing scalp · research · paper"}
        )
        body["stretch_060_1510"] = (
            self._paper_stretch_060.snapshot(self.book)
            if self._paper_stretch_060 is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": "stretch_060_1510",
                  "name": "14:00 stretch 0.6% → 15:10 · ATM · no LLM"}
        )
        body["llm_buy_v3"] = (
            self._paper_llm_buy_v3.snapshot(self.book)
            if self._paper_llm_buy_v3 is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": "llm_buy_v3",
                  "name": LLM_BUY_V3_NAME}
        )
        body["llm_buy_v2"] = (
            self._paper_llm_buy_v2.snapshot(self.book)
            if self._paper_llm_buy_v2 is not None
            else {"ok": True, "mode": "paper", "enabled": False, "live_orders": False, "book": "llm_buy_v2",
                  "name": "LLM Buy V2 · Sonnet 5.5"}
        )
        if self._paper_factor is None:
            body["factor_paper"] = {
                "ok": True,
                "mode": "paper",
                "enabled": False,
                "live_orders": False,
                "book": FACTOR_STRATEGY,
                "name": "Factor paper",
            }
        else:
            nifty_nb = self.notebooks.get("nifty")
            spot = self._spot(nifty_nb) if nifty_nb else None
            body["factor_paper"] = self._paper_factor.snapshot(book=self.book, spot=spot)
        if self._agent_gates is not None:
            body["agent_gates"] = self._agent_gates.snapshot().get("gates")
        return body

    @staticmethod
    def _paper_trade_px(*candidates: Any) -> float | None:
        """First finite numeric premium among ledger field aliases."""
        for raw in candidates:
            if raw is None or raw == "":
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if value == value:  # not NaN
                return value
        return None

    _PAPER_OPEN_EVENTS = frozenset({"open", "reentry", "live_adopt"})
    _PAPER_CLOSE_EVENTS = frozenset({"close", "close_vertical", "close_set", "live_partial_close"})
    # Shadow fills are listed for UI visibility but excluded from paper PnL / counts.
    _PAPER_SHADOW_OPEN_EVENTS = frozenset({"shadow_open"})
    _PAPER_SHADOW_CLOSE_EVENTS = frozenset({"shadow_close"})
    _PAPER_PAIR_OPEN_EVENTS = _PAPER_OPEN_EVENTS | _PAPER_SHADOW_OPEN_EVENTS
    _PAPER_PAIR_CLOSE_EVENTS = _PAPER_CLOSE_EVENTS | _PAPER_SHADOW_CLOSE_EVENTS
    # Shown in the trades list only: one lot sold early. Its P&L is already in the trade's close row.
    _PAPER_INFO_EVENTS = frozenset({"partial_close"})

    def list_paper_trades(
        self,
        *,
        limit: int = 200,
        day: str | None = None,
        book: str | None = None,
        hide_retired: bool = False,
    ) -> dict[str, Any]:
        """Paper fills across books — paired open/close, consolidated PnL by book×day.

        ``hide_retired`` leaves out RETIRED_PAPER_STRATEGIES (days, books and totals too).
        """
        # close_set / reentry: short IC (and similar) book PnL per side, not on flatten close.
        want = (
            self._PAPER_OPEN_EVENTS
            | self._PAPER_CLOSE_EVENTS
            | self._PAPER_SHADOW_OPEN_EVENTS
            | self._PAPER_SHADOW_CLOSE_EVENTS
            | self._PAPER_INFO_EVENTS
        )
        day_key = (day or "").strip() or None
        book_key = (book or "").strip() or None
        rows: list[dict[str, Any]] = []
        all_days: set[str] = set()
        all_books: set[str] = set()
        for path in sorted(self.data_dir.glob("paper_*.jsonl")):
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            for line in text.splitlines():
                raw = line.strip()
                if not raw:
                    continue
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("event") not in want:
                    continue
                event_day = str(event.get("day") or "").strip()
                event_book = str(event.get("strategy") or event.get("book") or "").strip()
                if hide_retired and event_book in RETIRED_PAPER_STRATEGIES:
                    continue
                if event_day:
                    all_days.add(event_day)
                if event_book:
                    all_books.add(event_book)
                if day_key and event_day != day_key:
                    continue
                if book_key and event_book != book_key:
                    continue
                stop = self._paper_trade_px(event.get("stop"), event.get("stop_loss"))
                # Prefer per-unit premiums. credit_entry before credit so short-IC
                # close_set shows the side credit, not the remaining combined credit.
                entry = self._paper_trade_px(
                    event.get("credit_entry"),
                    event.get("entry"),
                    event.get("credit"),
                    event.get("debit"),
                    event.get("straddle_entry"),
                    event.get("straddle"),
                )
                exit_px = self._paper_trade_px(
                    event.get("exit"),
                    event.get("credit_exit"),
                    event.get("straddle_exit"),
                    event.get("debit_exit"),
                )
                symbol = event.get("symbol")
                if not symbol:
                    side = str(event.get("side") or "").lower()
                    if side == "ce":
                        symbol = (
                            event.get("short_symbol")
                            or event.get("ce_symbol")
                            or event.get("ce_short_symbol")
                        )
                    elif side == "pe":
                        symbol = (
                            event.get("short_symbol")
                            or event.get("pe_symbol")
                            or event.get("pe_short_symbol")
                        )
                    else:
                        symbol = (
                            event.get("short_symbol")
                            or event.get("ce_symbol")
                            or event.get("pe_symbol")
                            or event.get("ce_short_symbol")
                            or event.get("pe_short_symbol")
                        )
                kind = str(event.get("event") or "")
                shadow = kind in (
                    self._PAPER_SHADOW_OPEN_EVENTS | self._PAPER_SHADOW_CLOSE_EVENTS
                )
                rows.append(
                    {
                        "ts": event.get("ts"),
                        "day": event.get("day"),
                        "event": event.get("event"),
                        "strategy": event.get("strategy") or event.get("book"),
                        "side": event.get("side"),
                        "symbol": symbol,
                        "atm": event.get("atm"),
                        "entry": entry,
                        "exit": exit_px,
                        "qty": event.get("qty"),
                        "pnl": event.get("pnl"),
                        "pnl_known": event.get("pnl_known"),
                        "reason": event.get("reason"),
                        "charges": event.get("charges"),
                        "stop": stop,
                        "target": event.get("target"),
                        "gates": event.get("gates"),
                        "impulse": event.get("impulse"),
                        "letter": event.get("letter"),
                        "bull": event.get("bull"),
                        "bear": event.get("bear"),
                        "hold_until": event.get("hold_until"),
                        "signal_minute": event.get("signal_minute"),
                        "opened_at": event.get("opened_at"),
                        "info": self._paper_trade_info(event),
                        "book_file": path.name,
                        "shadow": shadow,
                        **({"banked_lot_pnl_gross": event["banked_lot_pnl_gross"]}
                           if event.get("banked_lot_pnl_gross") is not None else {}),
                    }
                )
        self._backfill_open_opened_at(rows)
        paired = self._pair_paper_trade_rows(rows)
        paper_rows = [r for r in paired if not r.get("shadow")]
        shadow_rows = [r for r in paired if r.get("shadow")]
        by_book_day = self._paper_trades_by_book_day(paper_rows)
        known_pnls = [
            float(r["pnl_total"]) for r in by_book_day if r.get("pnl_total") is not None
        ]
        pnl_total = round(sum(known_pnls), 2) if known_pnls else None
        shadow_pnls = []
        for r in shadow_rows:
            if r.get("event") not in self._PAPER_SHADOW_CLOSE_EVENTS:
                continue
            if r.get("pnl") is None:
                continue
            try:
                shadow_pnls.append(float(r["pnl"]))
            except (TypeError, ValueError):
                pass
        shadow_pnl_total = round(sum(shadow_pnls), 2) if shadow_pnls else None
        paired.sort(key=lambda row: str(row.get("ts") or ""), reverse=True)
        capped = max(1, min(int(limit), 1000))
        days = sorted(all_days, reverse=True)
        books = sorted(all_books)
        open_n = sum(1 for r in paper_rows if r.get("event") in self._PAPER_OPEN_EVENTS)
        closed_n = sum(1 for r in paper_rows if r.get("event") in self._PAPER_CLOSE_EVENTS)
        shadow_open_n = sum(
            1 for r in shadow_rows if r.get("event") in self._PAPER_SHADOW_OPEN_EVENTS
        )
        shadow_closed_n = sum(
            1 for r in shadow_rows if r.get("event") in self._PAPER_SHADOW_CLOSE_EVENTS
        )
        return {
            "ok": True,
            "mode": "paper",
            "live_orders": False,
            "day": day_key,
            "book": book_key,
            "count": len(paired),
            "open_count": open_n,
            "trade_count": open_n + closed_n,
            "closed_count": closed_n,
            "pnl_total": pnl_total,
            "shadow_open_count": shadow_open_n,
            "shadow_closed_count": shadow_closed_n,
            "shadow_pnl_total": shadow_pnl_total,
            "by_book_day": by_book_day,
            "days": days,
            "books": books,
            "trades": paired[:capped],
        }

    @classmethod
    def _backfill_open_opened_at(cls, rows: list[dict[str, Any]]) -> None:
        """If an open omitted opened_at but closes reference its ts, align them.

        Historical theta_cliff opens only wrote ``ts``; close_vertical carried
        ``opened_at`` equal to that open ts. Promoting those opens into the
        lifetime key avoids a forever-stuck open row. Same-day books whose
        closes lack opened_at stay on the legacy matcher.
        """
        life_refs: set[tuple[str, str]] = set()
        for row in rows:
            kind = str(row.get("event") or "")
            if kind in cls._PAPER_PAIR_OPEN_EVENTS:
                continue
            oa = str(row.get("opened_at") or "").strip()
            if not oa:
                continue
            book = str(row.get("book_file") or row.get("strategy") or "")
            life_refs.add((book, oa))
        for row in rows:
            kind = str(row.get("event") or "")
            if kind not in cls._PAPER_PAIR_OPEN_EVENTS:
                continue
            if str(row.get("opened_at") or "").strip():
                continue
            ts = str(row.get("ts") or "").strip()
            if not ts:
                continue
            book = str(row.get("book_file") or row.get("strategy") or "")
            if (book, ts) in life_refs:
                row["opened_at"] = ts

    @staticmethod
    def _paper_trade_match_key(row: dict[str, Any]) -> tuple[str, str, str, str, str]:
        """Legacy same-day key when ledger rows lack opened_at."""
        return (
            str(row.get("book_file") or row.get("strategy") or ""),
            str(row.get("day") or ""),
            str(row.get("side") or "").lower(),
            str(row.get("symbol") or ""),
            str(row.get("atm") or ""),
        )

    @classmethod
    def _merge_paper_open_into_close(
        cls, close_row: dict[str, Any], opened: dict[str, Any] | None
    ) -> dict[str, Any]:
        merged = dict(close_row)
        if opened is None:
            return merged
        if merged.get("entry") is None:
            merged["entry"] = opened.get("entry")
        if merged.get("symbol") is None:
            merged["symbol"] = opened.get("symbol")
        if merged.get("side") is None:
            merged["side"] = opened.get("side")
        if not merged.get("opened_at"):
            merged["opened_at"] = opened.get("opened_at")
        merged["open_ts"] = opened.get("ts")
        open_info = str(opened.get("info") or "").strip()
        close_info = str(merged.get("info") or "").strip()
        if open_info and close_info and open_info not in close_info:
            close_tail = "\n".join(
                ln
                for ln in close_info.split("\n")
                if not ln.startswith("Entry:") and not ln.startswith("Exit:")
            ).strip()
            if close_tail:
                sep = "\n" if ("\n" in open_info or "\n" in close_tail) else " · "
                merged["info"] = f"{open_info}{sep}{close_tail}"
            else:
                merged["info"] = open_info
        elif open_info and not close_info:
            merged["info"] = open_info
        return merged

    @classmethod
    def _pair_paper_trade_rows(cls, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Drop opens that already have a matching close; keep still-open positions.

        Overnight multi-leg books (short IC, theta cliff) carry ``opened_at`` and book
        PnL on ``close_set`` / ``close_vertical``. Pair those by ledger + opened_at
        (and side for re-entries), not by calendar day.
        """
        by_life: dict[tuple[str, str], list[dict[str, Any]]] = {}
        legacy: list[dict[str, Any]] = []
        for row in rows:
            opened_at = str(row.get("opened_at") or "").strip()
            if opened_at:
                book = str(row.get("book_file") or row.get("strategy") or "")
                by_life.setdefault((book, opened_at), []).append(row)
            else:
                legacy.append(row)
        out: list[dict[str, Any]] = []
        out.extend(cls._pair_paper_trade_rows_legacy(legacy))
        for group in by_life.values():
            out.extend(cls._pair_paper_trade_rows_lifetime(group))
        return out

    @classmethod
    def _pair_paper_trade_rows_legacy(
        cls, rows: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Same-day open/close pairing keyed by book×day×side×symbol×atm."""
        chrono = sorted(rows, key=lambda row: str(row.get("ts") or ""))
        stacks: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}
        out: list[dict[str, Any]] = []
        for row in chrono:
            kind = str(row.get("event") or "")
            key = cls._paper_trade_match_key(row)
            if kind in cls._PAPER_PAIR_OPEN_EVENTS:
                stacks.setdefault(key, []).append(row)
                continue
            if kind in cls._PAPER_PAIR_CLOSE_EVENTS:
                stack = stacks.get(key) or []
                if not stack and not key[2]:
                    # Close without a side (llm_buyer): match the latest open on the same symbol.
                    cands = [k for k, st in stacks.items() if st and k[:2] == key[:2] and k[3:] == key[3:]]
                    if cands:
                        stack = max((stacks[k] for k in cands), key=lambda st: str(st[-1].get("ts") or ""))
                opened = stack.pop() if stack else None
                out.append(cls._merge_paper_open_into_close(row, opened))
                continue
            out.append(row)
        for stack in stacks.values():
            out.extend(stack)
        return out

    @classmethod
    def _pair_paper_trade_rows_lifetime(
        cls, rows: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Pair one position lifetime (shared opened_at) across days and sides."""
        chrono = sorted(rows, key=lambda row: str(row.get("ts") or ""))
        # Initial open seeds both wings; reentry seeds its side only.
        side_stacks: dict[str, list[dict[str, Any]]] = {"ce": [], "pe": []}
        out: list[dict[str, Any]] = []
        pnl_closes = 0

        def _pop_side(side: str) -> dict[str, Any] | None:
            stack = side_stacks.get(side) or []
            if stack:
                return stack.pop()
            return None

        for row in chrono:
            kind = str(row.get("event") or "")
            side = str(row.get("side") or "").lower()

            if kind == "open":
                # Combined multi-leg open — both wings outstanding until closed.
                side_stacks["ce"].append(row)
                side_stacks["pe"].append(row)
                continue

            if kind == "reentry":
                if side in side_stacks:
                    side_stacks[side].append(row)
                else:
                    # Unknown side — keep visible as an open-like row.
                    out.append(row)
                continue

            if kind in ("close_set", "close_vertical"):
                opened = _pop_side(side) if side in side_stacks else None
                merged = cls._merge_paper_open_into_close(row, opened)
                out.append(merged)
                if merged.get("pnl") is not None:
                    pnl_closes += 1
                continue

            if kind == "close":
                # Flatten / seal marker: skip when per-side closes already booked PnL.
                if row.get("pnl") is None and pnl_closes > 0:
                    side_stacks["ce"].clear()
                    side_stacks["pe"].clear()
                    continue
                opened = None
                if side in side_stacks:
                    opened = _pop_side(side)
                if opened is None:
                    opened = _pop_side("ce") or _pop_side("pe")
                # Closing the book — clear any twin wing still stacked on the same open.
                if opened is not None:
                    for wing, stack in side_stacks.items():
                        side_stacks[wing] = [r for r in stack if r is not opened]
                merged = cls._merge_paper_open_into_close(row, opened)
                out.append(merged)
                if merged.get("pnl") is not None:
                    pnl_closes += 1
                continue

            out.append(row)

        # Still-open wings: emit each distinct open/reentry once (shared open is one row).
        seen_open_ids: set[int] = set()
        for stack in side_stacks.values():
            for opened in stack:
                oid = id(opened)
                if oid in seen_open_ids:
                    continue
                seen_open_ids.add(oid)
                out.append(opened)
        return out

    @staticmethod
    def _paper_trades_by_book_day(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Consolidate closed PnL (and open count) by strategy × IST day."""
        buckets: dict[tuple[str, str], dict[str, Any]] = {}
        open_events = FeedEngine._PAPER_OPEN_EVENTS
        close_events = FeedEngine._PAPER_CLOSE_EVENTS
        for row in rows:
            day = str(row.get("day") or "").strip() or "—"
            book = str(row.get("strategy") or "—")
            key = (day, book)
            bucket = buckets.get(key)
            if bucket is None:
                bucket = {
                    "day": day,
                    "strategy": book,
                    "closed": 0,
                    "open": 0,
                    "pnl_total": 0.0,
                    "pnl_known": False,
                    "pnl_estimated": False,
                    "info": FeedEngine._paper_book_legend(book),
                }
                buckets[key] = bucket
            kind = str(row.get("event") or "")
            if kind in open_events:
                bucket["open"] += 1
                continue
            if kind in close_events:
                bucket["closed"] += 1
                pnl = row.get("pnl")
                if pnl is not None:
                    try:
                        bucket["pnl_total"] = round(float(bucket["pnl_total"]) + float(pnl), 2)
                        bucket["pnl_known"] = True
                        # Intrinsic / force settles book a number with pnl_known=false.
                        if row.get("pnl_known") is False:
                            bucket["pnl_estimated"] = True
                    except (TypeError, ValueError):
                        pass
        out = list(buckets.values())
        for bucket in out:
            # "open" counts entries made that day (kept for older readers); still_open is what has not closed yet.
            # Paired opens are merged into their close rows, so the opens left here are still open.
            bucket["still_open"] = int(bucket["open"])
            bucket["trades"] = int(bucket["open"]) + int(bucket["closed"])
            if not bucket["pnl_known"]:
                bucket["pnl_total"] = None
            else:
                bucket["pnl_total"] = round(float(bucket["pnl_total"]), 2)
        out.sort(key=lambda r: (str(r.get("day") or ""), str(r.get("strategy") or "")), reverse=True)
        return out

    @staticmethod
    def _paper_book_legend(strategy: str) -> str:
        key = str(strategy or "").strip()
        pair = PAPER_BOOK_GATES.get(key)
        if not pair:
            return ""
        entry, exit_gates = pair
        return f"Entry: {entry}\nExit: {exit_gates}"

    @staticmethod
    def _paper_metric_fmt(value: Any) -> str:
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, float):
            if value != value:  # NaN
                return ""
            text = f"{value:.4f}".rstrip("0").rstrip(".")
            return text or "0"
        return str(value)

    @classmethod
    def _paper_entry_metrics(cls, event: dict[str, Any]) -> str:
        """Metrics captured on the open (or carried on the fill) for hover."""
        labels: tuple[tuple[str, str], ...] = (
            ("spot", "spot"),
            ("atm", "atm"),
            ("credit", "credit"),
            ("debit", "debit"),
            ("straddle", "straddle"),
            ("straddle_entry", "straddle"),
            ("ce", "CE"),
            ("pe", "PE"),
            ("ce_credit", "CE credit"),
            ("pe_credit", "PE credit"),
            ("ce_wing", "CE wing"),
            ("pe_wing", "PE wing"),
            ("wing_pts", "wing"),
            ("max_loss_pts", "max loss pts"),
            ("skew", "skew"),
            ("min_skew", "min skew"),
            ("impulse", "impulse"),
            ("letter", "letter"),
            ("bull", "bull"),
            ("bear", "bear"),
            ("pop", "POP"),
            ("rr", "R/R"),
            ("expected_move", "EM"),
            ("sigma_pts", "σ"),
            ("morning_high", "AM high"),
            ("morning_low", "AM low"),
            ("rv_pct", "RV%"),
            ("vix_yesterday", "VIX yday"),
            ("vwap", "VWAP"),
            ("dn1", "−1σ"),
            ("pull_long", "pull"),
            ("bias", "bias"),
            ("style", "style"),
            ("realised_vol", "RV"),
            ("implied_vol", "IV"),
            ("straddle_edge", "IV−RV"),
            ("index_nifty_chg", "NIFTY chg%"),
            ("qty", "qty"),
            ("lots", "lots"),
            ("charges", "charges"),
            ("target_pnl", "tgt ₹"),
            ("stop_pnl", "stop ₹"),
            ("ce_target_rupees", "CE tgt ₹"),
            ("pe_target_rupees", "PE tgt ₹"),
            ("signal_minute", "signal"),
            ("reason", "thesis"),
        )
        parts: list[str] = []
        if event.get("bull") is not None or event.get("bear") is not None:
            parts.append(f"votes=B{event.get('bull') or 0}/S{event.get('bear') or 0}")
        for key, label in labels:
            if key in ("bull", "bear"):
                continue
            # Prefer one of straddle / straddle_entry.
            if key == "straddle_entry" and event.get("straddle") is not None:
                continue
            val = event.get(key)
            if val is None or val == "":
                continue
            text = cls._paper_metric_fmt(val)
            if not text:
                continue
            # key=value so the hover table can keep labels with spaces (CE credit=4.5).
            parts.append(f"{label}={text}")
        return " · ".join(parts)

    @classmethod
    def _paper_trade_info(cls, event: dict[str, Any]) -> str:
        """Entry/exit gate legend + metrics-at-entry for the trades hover tip."""
        strategy = str(event.get("strategy") or event.get("book") or "")
        sections: list[str] = []
        legend = cls._paper_book_legend(strategy)
        if legend:
            sections.append(legend)

        kind = str(event.get("event") or "")
        if kind in cls._PAPER_PAIR_OPEN_EVENTS:
            metrics = cls._paper_entry_metrics(event)
            if metrics:
                sections.append(f"At entry: {metrics}")

        parts: list[str] = []
        if kind in cls._PAPER_PAIR_OPEN_EVENTS:
            gates = event.get("gates")
            if gates:
                parts.append(f"entry={gates}")
            elif kind == "reentry":
                parts.append("entry=reentry")
            elif kind == "shadow_open":
                parts.append("entry=shadow")
            target = event.get("target")
            stop = event.get("stop") if event.get("stop") is not None else event.get("stop_loss")
            if target is not None:
                parts.append(f"tgt={target}")
            if stop is not None:
                parts.append(f"stop={stop}")
            hold = event.get("hold_until")
            if hold:
                parts.append(f"hold={hold}")
        else:
            reason = event.get("reason")
            if reason:
                parts.append(f"exit={reason}")
            target = event.get("target")
            stop = event.get("stop") if event.get("stop") is not None else event.get("stop_loss")
            if target is not None:
                parts.append(f"tgt={target}")
            if stop is not None:
                parts.append(f"stop={stop}")
            gates = event.get("gates")
            if gates:
                parts.append(f"gates={gates}")
        if parts:
            sections.append(" · ".join(parts))
        return "\n".join(sections) if sections else ""

    def build_feed(self, nb: str = "nifty") -> dict[str, Any]:
        """Build feed for a specific notebook (nifty or sensex)."""
        self._reset_session_if_new_day()
        runtime = self.notebooks.get(nb)
        if not runtime or not runtime.enabled:
            return {"error": f"Notebook {nb} not enabled"}
        
        feed: dict[str, Any] = {}
        warnings: list[str] = []

        for feed_key, symbol in INDEX_SYMBOLS.items():
            row = self.book.get(symbol)
            pct = quote_change_pct(row)
            pts = quote_change_pts(row)
            if pct is not None:
                feed[feed_key] = pct
            if pts is not None:
                feed[feed_key.replace("_chg", "_pts")] = pts

        spot = self._spot(runtime)
        if spot is not None:
            feed["spot"] = spot
            # Back-compat: keep nifty_ltp for nifty notebook (paper reads this)
            if nb == "nifty":
                feed["nifty_ltp"] = spot

        if runtime.universe:
            feed["expiry"] = runtime.universe.expiry.isoformat()
        if runtime.atm and runtime.universe:
            feed["atm"] = runtime.atm.strike
            feed["ce_symbol"] = runtime.atm.ce_symbol
            feed["pe_symbol"] = runtime.atm.pe_symbol
            ce_row = self.book.get(runtime.atm.ce_symbol)
            pe_row = self.book.get(runtime.atm.pe_symbol)
            ce_ltp = quote_ltp(ce_row)
            pe_ltp = quote_ltp(pe_row)
            if ce_ltp is not None:
                feed["ce"] = ce_ltp
            if pe_ltp is not None:
                feed["pe"] = pe_ltp
            ce_oi = quote_oi(ce_row)
            pe_oi = quote_oi(pe_row)
            if ce_oi is not None:
                feed["ce_oi"] = ce_oi
            if pe_oi is not None:
                feed["pe_oi"] = pe_oi
            iv = self._resolve_live_iv(
                runtime,
                ce_row,
                pe_row,
                spot,
                runtime.atm.strike,
                runtime.universe.expiry,
            )
            if iv is not None:
                feed["iv"] = iv

        if runtime.adx is not None:
            feed["adx"] = runtime.adx
        if runtime.atr is not None:
            feed["atr"] = runtime.atr
        if runtime.adx_hint:
            feed["adx_hint"] = runtime.adx_hint

        for vix_sym in VIX_SYMBOLS:
            vix_row = self.book.get(vix_sym)
            if not vix_row:
                continue
            vix_ltp = quote_ltp(vix_row)
            if vix_ltp is None:
                continue
            # A stored open of 0 made "VIX change" equal VIX itself on 17 of 32 recorded days.
            self.session.vix_open = session_open_baseline(self.session.vix_open, vix_row, vix_ltp)
            self.session.vix_last = float(vix_ltp)
            feed["vix"] = round(float(vix_ltp), 3)
            feed["vix_chg"] = round(vix_ltp - float(self.session.vix_open), 3)
            break

        if runtime.universe:
            fut_row = self.book.get(runtime.universe.fut_symbol)
            fut_oi = quote_oi(fut_row)
            if fut_oi is not None:
                feed["fut_oi"] = fut_oi
            if fut_oi is not None and fut_oi > 0:
                if runtime.session.fut_oi_baseline is None:
                    runtime.session.fut_oi_baseline = fut_oi
                base = runtime.session.fut_oi_baseline
                if base is not None:
                    feed["fut_oi_base"] = base
                if base and base > 0:
                    feed["oi_pct_chg"] = round((fut_oi - base) / base * 100, 2)
                kite_high = quote_oi_day_high(fut_row)
                high = update_oi_day_high(fut_oi, kite_high, runtime.session.fut_oi_day_high)
                if high is not None:
                    runtime.session.fut_oi_day_high = high
                    feed["fut_oi_day_high"] = high
                    pct = oi_pct_of_day_high(fut_oi, high)
                    if pct is not None:
                        feed["oi_vs_day_high"] = pct

        if runtime.atm and runtime.universe:
            strikes, ce_syms, pe_syms = self._metrics_chain(runtime)
            chain = chain_pcr_max_pain(
                strikes,
                [self.book.get(s) for s in ce_syms],
                [self.book.get(s) for s in pe_syms],
            )
            feed.update(chain)

        if feed.get("iv") is not None:
            iv = float(feed["iv"])
            if iv > 0:
                if runtime.session.iv_day_high is None or iv > runtime.session.iv_day_high:
                    runtime.session.iv_day_high = iv
                if runtime.session.iv_day_low is None or iv < runtime.session.iv_day_low:
                    runtime.session.iv_day_low = iv
                feed["iv_day_high"] = runtime.session.iv_day_high
                feed["iv_day_low"] = runtime.session.iv_day_low
                pct = iv_pct_of_day_low(iv, runtime.session.iv_day_low)
                if pct is not None:
                    feed["iv_vs_day_low"] = pct

        # IVP from notebook's IVP key
        samples = ivp_sample_values(self.iv_history, runtime.config.ivp_key)
        iv_for_ivp = None
        if runtime.atm and runtime.universe:
            iv_for_ivp = self._greeks_iv(
                runtime,
                self.book.get(runtime.atm.ce_symbol),
                self.book.get(runtime.atm.pe_symbol),
            )
        if iv_for_ivp is None and feed.get("iv") is not None:
            iv_for_ivp = float(feed["iv"])
        if iv_for_ivp is not None:
            ivp = compute_ivp(samples, iv_for_ivp)
            if ivp is not None:
                feed["ivp"] = ivp
            elif len(samples) >= IVP_MIN_SAMPLES:
                warnings.append("IVP unavailable for current IV")
            chg = iv_change_n_days(self.iv_history, iv_for_ivp, n=5)
            if chg is not None:
                feed["iv_chg_5d"] = chg
        ivp_stats = ivp_history_stats(self.iv_history, runtime.config.ivp_key)
        if ivp_stats["total"] > 0:
            feed["ivp_proxy_days"] = ivp_stats["proxy"]
            feed["ivp_real_days"] = ivp_stats["real"]
            if ivp_stats["real"] == 0:
                warnings.append(
                    "IVP history is VIX-scaled proxy — improves as EOD ATM IV is captured"
                )
        elif len(samples) < IVP_MIN_SAMPLES:
            if not self._iv_history_seeded:
                warnings.append("Loading IVP history from Kite…")
            else:
                warnings.append(
                    f"IVP needs {IVP_MIN_SAMPLES}+ daily IV samples ({len(samples)} so far)"
                )
        elif feed.get("iv") is None:
            warnings.append("Waiting for ATM IV (CE/PE)…")

        if spot is None:
            if self._kite_auth_error:
                warnings.append(self._kite_auth_error)
            elif not self.book.connected:
                warnings.append("Kite WebSocket disconnected — check network or refresh token")
            else:
                warnings.append(f"Waiting for {runtime.config.label} tick…")
        if runtime.adx is None:
            warnings.append("Warming ADX from Kite 1m closed bars…")

        runtime.adx_warnings = list(warnings)
        self.warnings = warnings
        log_feed_snapshot(self._log, feed)
        return feed

    def health_status(self) -> dict[str, Any]:
        """Lightweight health snapshot — does not mutate session baselines."""
        age = self.book.last_tick_age_s()
        auth_error = self._kite_auth_error
        connected = self.book.connected
        live = (
            connected
            and age is not None
            and age <= HEALTH_TICK_MAX_AGE_S
        )
        # Live WS ticks keep ok=True even when REST auth is sticky-failed
        # (token expired for historical/quote while the open socket still works).
        healthy = live or (connected and not auth_error)
        body: dict[str, Any] = {
            "ok": healthy,
            "spot": self._spot(),
            "atm_strike": self.atm.strike if self.atm else None,
            "ticker": {
                "path": "ws" if connected else "…",
                "connected": connected,
                "last_tick_age_s": age,
                "subscribed": self.book.subscribed,
            },
        }
        if auth_error:
            body["auth_error"] = auth_error
            if healthy:
                body["degraded"] = True
            else:
                body["error"] = auth_error
        return body

    def build_option_chain(
        self,
        nb: str = "nifty",
        *,
        wing_strikes: int | None = None,
        extras: bool = False,
    ) -> dict[str, Any]:
        """Live option chain snapshot from Kite WS quote book for a notebook."""
        runtime = self.notebooks.get(nb)
        if not runtime or not runtime.enabled or not runtime.universe:
            return {"ok": False, "error": f"Notebook {nb} not available"}
        
        spot = self._spot(runtime)
        atm_strike = runtime.atm.strike if runtime.atm else None
        if spot is not None and runtime.universe is not None:  # display: the strike nearest the spot (books keep the forward ATM)
            atm_strike = round_atm_strike(float(spot), int(runtime.universe.strike_step))
        strikes, ce_syms, pe_syms = self._metrics_chain(runtime)
        ce_rows = [self.book.get(s) for s in ce_syms]
        pe_rows = [self.book.get(s) for s in pe_syms]
        chain_metrics = chain_pcr_max_pain(strikes, ce_rows, pe_rows)
        rows = option_chain_rows(
            strikes,
            ce_rows,
            pe_rows,
            atm_strike=atm_strike,
            wing_strikes=wing_strikes,
            extras=extras,
            spot=spot,
            expiry=runtime.universe.expiry,
        )
        totals = chain_accumulated_totals(rows)
        return {
            "ok": True,
            "underlying": runtime.config.symbol,
            "expiry": runtime.universe.expiry.isoformat(),
            "spot": spot,
            "atm_strike": atm_strike,
            "pcr": chain_metrics.get("pcr"),
            "max_pain": chain_metrics.get("max_pain"),
            "strike_count": len(strikes),
            "rows": rows,
            "totals": totals,
            "extras": extras,
            "computed_at_ms": int(time.time() * 1000),
        }

    def _spot_atm(self, runtime: Any, spot: Any) -> dict[str, Any] | None:
        """Display-only ATM: the strike nearest the spot and its CE / PE prices. The books keep `atm_strike`
        (the synthetic-forward ATM), and recordings keep it too."""
        try:
            if spot is None or runtime.universe is None:
                return None
            k = round_atm_strike(float(spot), int(runtime.universe.strike_step))
            ce_sym, pe_sym = runtime.universe.option_symbol(k, "CE"), runtime.universe.option_symbol(k, "PE")
            return {"strike": k, "ce_symbol": ce_sym, "pe_symbol": pe_sym,
                    "ce": quote_ltp(self.book.get(ce_sym)), "pe": quote_ltp(self.book.get(pe_sym))}
        except Exception:  # noqa: BLE001 — display helper, never breaks the frame
            return None

    def build_frame(self, nb: str = "nifty") -> dict[str, Any]:
        """Build frame for a specific notebook (nifty or sensex)."""
        runtime = self.notebooks.get(nb)
        if not runtime or not runtime.enabled:
            return {
                "ok": False,
                "error": f"Notebook {nb} not enabled",
                "computed_at_ms": int(time.time() * 1000),
            }
        
        feed = self.build_feed(nb)
        warnings: list[str] = list(runtime.adx_warnings)
        spot = feed.get("spot")
        if spot is None and feed.get("nifty_ltp") is not None:
            spot = feed.get("nifty_ltp")
        if spot is None and f"Waiting for {runtime.config.label} tick…" not in warnings:
            warnings.append(f"Waiting for {runtime.config.label} tick…")
        age = self.book.last_tick_age_s()
        path = "ws" if self.book.connected else "…"
        hint = suggest_strategy(feed)
        return {
            "ok": True,
            "notebook": {
                "id": runtime.config.id,
                "label": runtime.config.label,
                "symbol": runtime.config.symbol,
            },
            "underlying": {"symbol": runtime.config.symbol, "label": runtime.config.label},
            "engine_enabled": True,
            "engine_computing": spot is None,
            "feed": feed,
            "specs": [dict(s) for s in SHEET_SPECS],
            "live_warnings": warnings,
            "spot": spot,
            "expiry": feed.get("expiry"),
            "atm_strike": feed.get("atm"),
            "ce_symbol": feed.get("ce_symbol"),
            "pe_symbol": feed.get("pe_symbol"),
            "spot_atm": self._spot_atm(runtime, spot),
            "adx_hint": runtime.adx_hint,
            "live_bars": self.live_chart_bars(nb, 2),
            "strategy_hint": hint,
            "indices": self._build_indices(),
            "ticker": {
                "path": path,
                "connected": self.book.connected,
                "last_tick_age_s": age,
                "subscribed": self.book.subscribed,
            },
            "stream_interval_ms": STREAM_INTERVAL_MS,
            "computed_at_ms": int(time.time() * 1000),
        }
