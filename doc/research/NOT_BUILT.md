# Tested but not built — register

Every test that did **not** become a paper book: why not, and what would make it worth looking at again. The code and
the full result of each are listed in `doc/research/INDEX.md`; numbers here are per trade / per day, 1 lot, after Kite
charges, search period → test period.

Rule for building a book: it passed its pre-set bar on data it was not tuned on (or the operator chose to run it to
watch). Anything else stays here. **Revisit** = the condition under which re-testing is worth the time.

## Leads — right sign everywhere, not built (operator 4 Dec: no more books for now)

| Test | Best result | Why not built | Revisit when | Script |
|---|---|---|---|---|
| Results drift in stocks (PEAD) | Beat NIFTY 8 of 8 years, +2.84% a trade (t 4.8), 60-day hold | Needs a daily results-calendar + stock-price job; operator declined for now | Operator wants a stock book; or a 2027 results season to re-check | (gone — see todo.md 24 Nov) |
| Turn-of-month | +1.16% / +0.89% / +0.51% per decade (t 4.1 / 2.5 / 2.3), L−2 → 3rd day | Flat 2024-26; 2 checks pending (month-end vs F&O expiry week; synthetic-long cost) | After 6 more month-ends, if 2027 months are positive again | `buy_turn_of_month.py` |

## Weak leans — real but smaller than costs

| Test | Best result | Why not built | Revisit when | Script |
|---|---|---|---|---|
| Afternoon stretch (14:00, ≥ ±0.5–0.75% from the open) | NIFTY +7 to +20 pts by 15:14, 5 of 6 years; options ≈ ₹0 in 2025-26 | Option cost (~10 pts) and futures STT (~15 pts) eat it | A cheaper vehicle (lower STT, tighter spreads) | `buy_stretch.py` |
| OI writing flow (puts written faster than calls → up) | +4.6 pts / 60 min (t 4.2) 2023-24 | < option cost; no out-of-sample OI data (empty from 2025) | After 2–3 months of the size + colour book's OI readings | `oi_direction.py`, `oi_flow_v2.py` |
| TRIN breadth, next day intraday | +0.08% 09:15 → 15:10 (t 1.7, 2021-26); ATM option +₹1,714 / +₹682, medians negative | Not significant; a few big days | Combined with another signal, never alone | `repo_ideas.py` |
| Put / call volume flow, last 15 min | +3.3 pts / 60 min (t 2.7) 2023-24 → +0.5 2025-26 | Faded; options lose | — | `literature_setups.py` |
| Candle-type GPT: next-candle SIZE | Size corr 0.58 (vs ATR 0.48) | Direction AUC 0.508; size already in the option price | As a stop-width / skip filter for the selling books | `candle_tokens.py` |
| LightGBM + Greeks + regimes (v1), + XGBoost / HMM / IV forecast / risk engine (v2), 96-combination search (v3) | v1 top 5% CE +₹5, straddle −₹27 (vs −₹173 / −₹400 all); v2 PE 60 min +₹223 (t 1.1); v3 chosen-on-2024 CE −₹33 on 2025-26 | No combination positive in every 2024 fold for PE / straddle; CE winner fails the test period | A new input that the models lack (signed flow, order book, news) | `greeks_lgbm.py`, `greeks_stack_v2.py`, `greeks_stack_search.py` |
| Model vote aggressive copy, −25% option stop | +₹19k on recorded days (t 1.7) | Offline: 2025 −₹33k / 2026 +₹18k | — (book kept as is) | `vote_exits.py`, `vote_exits_offline.py` |

## Clear fails — documented, no book, no revisit unless something changes

| Family | Tests | Why it fails | Scripts |
|---|---|---|---|
| Supertrend (all forms) | 60 + 40 settings, CE only, PE only, 171 exits × 2 sides | 1-min flips carry no direction; costs ≈ ₹160 a flip | `st_grid*.py`, `st_ce_*.py` |
| Other indicators | UT Bot, Darvas, squeeze (×2), EMA pullback, Williams, candlesticks, 1,152 rules, 110k combos | Gross ≈ 0; costs make it negative | `ut_bot.py`, `darvas_st.py`, `squeeze_*.py`, `ema_pullback_scalp.py`, `williams_fut.py`, `candle_ce_pe.py` |
| Buying volatility | Straddle atlas (276 cells), open straddle, squeeze straddle, wide first hour, event days, Muravyev-Ni, plain Goyal-Saretto | Options are priced above the move (0 / 276 in 2025-26) | `buy_straddle_atlas.py`, `buy_studies_345.py`, `open_straddle.py`, `event_buy.py`, `literature_setups.py` |
| Timing and regimes | Regime filters, buy fear (VIX spike), expiry-afternoon momentum, trend-day follow | Worked in trending 2023-24, can't be timed | `buy_regime.py`, `repo_ideas.py`, `buy_studies_345.py` |
| ML on direction | 14 models, RL, foundation models, candle GPT, image CNN, ai_agent retrain | AUC 0.50–0.53 on unseen data | `candle_*.py`, `ai_agent_retrain.py` (older: todo.md) |
| Intraday selling | Selling scalper (36), expiry decay scalper (80), final 2025-26 selling candidates | Costs over 30–120 min; edges faded after 2024 | `sell_scalp_1m.py`, `expiry_theta_scalp.py`, `sell_final.py` |
| Micro-structure | Quote-gap, session, chain mispricing, aggressor flow, passive spread capture | Real deviations, gone at the next second's prices | `quote_gap_scalp_test.py`, `session_buy_test.py`, `chain_mispricing_deeper.py` |
| Positioning / literature | FII / Pro / Client OI, Maurer-Mueller opening volume, SSRN papers | No out-of-sample effect after costs | `buy_fii.py` (older: todo.md), `literature_setups.py` |

## Live paper book that does NOT clear the bar

- **Vol-buy** (paper since 4 Dec): Deflated Sharpe 0.26–0.52 (bar 0.95), t 1.42 (bar 3) — see INDEX.md protocol and
  mind map study 20. Its paper trades from 7 Dec 2026 on are the only clean evidence; no real money on it.

## What would reopen the buying question at all

- A **new data source** not in any test: signed (buyer / seller initiated) option trades, full order-book history,
  timestamped news.
- A **cost change**: lower STT, tighter spreads, or a broker with cheaper fills.
- A **regime change**: a long trending stretch like 2023-24 (the setups that failed in 2025-26 worked then — but this
  can only be seen afterwards).
