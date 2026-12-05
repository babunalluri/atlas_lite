# Research index — every test, its code, its result

One row per test. **Code** lives in `research/scripts/` (copied from the working scratchpad on 4 Dec 2026, paths fixed).
**Details** of each result are in `doc/todo.md`, `doc/research/buying-mindmap.md` (buying deep-dive, studies 1–20) and
`doc/research/selling-search.md` (selling search). Protocol unless noted: rules frozen before running, real prices,
Kite charges, 1 lot, a search period and a test period looked at once.

How to run: most scripts use the repo venv (`.venv/bin/python research/scripts/<name>.py`). Scripts that need
torch / sklearn / LightGBM / XGBoost say so in their docstring (they were run with `../AI-trader/.venv`). Minute-data
caches are built from the HF parquet files with pyarrow (`ema_pullback_scalp.build()`, `build_oi_cache.py`,
`build_sensex_cache.py`); daily NIFTY / VIX history comes from Kite (`data/kite_history/`).

Verdicts: **PASS** (passed its pre-set bar) · **LEAD** (right sign everywhere, not yet significant) · **FAIL**.
Tests that did not become books — why not, and when to revisit each: `doc/research/NOT_BUILT.md`.

## Backtest protocol (from 5 Dec 2026)

Checked against the backtesting literature on 5 Dec 2026. What we already did matches it: rules frozen before running,
time split with one look, walk-forward, real costs and fills, random-timing baseline, year-by-year, rolling folds for
model choice, paper book before money. Two gaps found and closed from now on:

1. **The pass bar is t ≥ 3, not t ≥ 2** (Harvey, Liu & Zhu 2016, *RFS*: hundreds of strategies have been tried, so a
   new one needs t ≥ 3). For anything picked from a grid, also report the **Deflated Sharpe Ratio** (Bailey & López de
   Prado 2014, *JPM*) with the number of variants tried; bar DSR ≥ 0.95. Script: `vol_buy_dsr.py`.
2. **The Jan 2025 – Jul 2026 test period is used up.** Each study looked at it once, but 40+ buying studies (and the
   selling finals) all looked at the same 19 months, so together it is no longer unseen data (the "reused holdout"
   problem). A FAIL on it still stands; a PASS on it is only a candidate. **Clean evidence from now on = days after
   4 Dec 2026** (paper books, or a frozen re-test on new months). Every new study states how many times its test
   period had already been used.

Also: when a grid of variants is searched, compute the **probability of backtest overfitting** (Bailey, Borwein,
López de Prado & Zhu 2017, *J. Computational Finance*, CSCV; script `greeks_stack_pbo.py`); count every variant tried,
including ones dropped after a peek; prefer t on per-day totals when several trades share a day.

Reading list: Bailey & López de Prado, *The Deflated Sharpe Ratio* (2014); Bailey, Borwein, López de Prado & Zhu,
*The Probability of Backtest Overfitting* (2017) and *Pseudo-Mathematics and Financial Charlatanism* (Notices AMS,
2014); Harvey & Liu, *Backtesting* (JPM 2015); Harvey, Liu & Zhu, *…and the Cross-Section of Expected Returns* (RFS
2016); White, *A Reality Check for Data Snooping* (Econometrica 2000); Hansen, *A Test for Superior Predictive Ability*
(JBES 2005); Sullivan, Timmermann & White, *Data-Snooping, Technical Trading Rule Performance, and the Bootstrap* (JF
1999); Arnott, Harvey & Markowitz, *A Backtesting Protocol in the Era of Machine Learning* (JFDS 2019); López de Prado,
*Advances in Financial Machine Learning* (2018, ch. 7, 11–12); McLean & Pontiff, *Does Academic Research Destroy Stock
Return Predictability?* (JF 2016).

## Shared kits and data builders

| Script | What it is |
|---|---|
| `buy_research_kit.py` | Real 1-min option fills (buy at open + 0.5, sell at close − 0.5, stops on minute highs / lows), stats, splits |
| `sellkit.py` | Option-selling backtest kit on NSE daily prices (weekly expiries) |
| `build_oi_cache.py` | Minute open interest by strike → `data/hf_options/_nifty_oi_15m.pkl` (OI complete only to Dec 2024) |
| `build_sensex_cache.py` | SENSEX minute cache in the NIFTY format |
| `export_vol_buy_model.py` | Trains and exports the Vol-buy forecaster to `atlas_lite/vol_buy_model.json` |

## Buying — indicators and price patterns

| Test | Script | Result | Verdict |
|---|---|---|---|
| Supertrend stop-and-reverse, 60 settings × 5 / 15 min | `st_grid.py` | 0 of 60 positive in all periods | FAIL |
| Supertrend on 1-min, 40 settings | `st_grid_1m.py` | ST(10,3) −₹2,167 / −₹1,938 / −₹1,963 a day; 0 of 40 positive | FAIL |
| Supertrend CE only / PE only / both sides | `st_ce_only.py` | CE −₹330 / −₹712 a day; same loss per trade as both sides | FAIL |
| Supertrend CE / PE with 144 option-based exits | `st_ce_exits.py` (`SIDE=PE` for puts) | 0 of 144 positive, either side | FAIL |
| Supertrend CE / PE with 27 chart-based exits | `st_ce_exits2.py` | Best = hold to 15:10 (+₹148 / −₹235 CE; +₹5 / −₹150 PE) | FAIL |
| Darvas box + Supertrend(10, 3) | `darvas_st.py` | ≈ break-even −₹70 / −₹248 / +₹2 a trade | FAIL |
| UT Bot (ATR trailing stop) | `ut_bot.py` | Loses in every bar size and period | FAIL |
| LazyBear Squeeze Momentum | `squeeze_momentum.py` | No positive cell in both periods | FAIL |
| Squeeze → buy straddle | `squeeze_straddle.py` | Straddles lose after squeezes | FAIL |
| Larry Williams volatility breakout / Oops!, futures | `williams_fut.py` | Loses after costs | FAIL |
| EMA9/21 pullback scalper (operator's screenshots) | `ema_pullback_scalp.py`, `buy_scalper_ema_vwap_bt.py` | Loses every year after costs | FAIL |
| Candlestick patterns → CE / PE | `candle_ce_pe.py` | 208 cells, 0 PASS | FAIL |
| NIFTY CE / PE, 1–2 min holds | `nifty_cepe_scalp_search.py` | 66 cells, 0 PASS (+0.4 pt drift ≈ −₹76 a trade) | FAIL |
| NIFTY CE / PE, full intraday holds | `nifty_cepe_hold_search.py` | 2 PASS, both the 14:00 ±0.75% stretch (index points) | → stretch below |
| Afternoon stretch on real option prices | `buy_stretch.py`, `day_stretch_buy_test.py` | 0 / 54; NIFTY drift real (+7 to +20 pts) but options ≈ ₹0 in 2025-26 | FAIL |
| 5-min open scalp: side from the previous 5-min candle, exit at ±10 / 20 / 30 NIFTY pts (5 Dec) | `scalp_5m_20pts.py` | ±20: −₹129 / −₹139 a trade, ~25 trades a day = −₹2,900 / −₹3,700 a day; target hit 49% = coin flip; follow = fade = random | FAIL |
| … same on 1-min candles (`BAR=1`), exit ±5 / 10 / 20 pts (5 Dec) | `scalp_5m_20pts.py` | −₹125 to −₹150 a trade in every version; ±5: ~210 trades a day = −₹26k to −₹29k a day; target hit 45–51% | FAIL |
| Gap exhaustion + VWAP reversal (outside write-up, Setup A; 5 Dec) | `gap_vwap_squeeze.py` | NIFTY pts 2019-26: best gross +5.5 / +2.0 / −4.7 a trade vs 15 cost, 0 of 12 positive; options: 1 of 48 cells positive both periods, chosen +₹342 → −₹289 (n 15 / 20) | FAIL |
| Compression → expansion breakout (Setup B; 5 Dec) | `gap_vwap_squeeze.py` | NIFTY pts best gross +8.4 / −3.6 / −0.9; options: 0 of 64 cells positive both periods, every 2023-24 cell negative | FAIL |
| Buy at 09:15 with a target only | `open_buy_target.py` | Loses | FAIL |
| Opening long straddle 09:15 → 09:25 | `open_straddle.py` | Loses | FAIL |
| Session / quote-gap / chain-mispricing scalps | `session_buy_test.py`, `quote_gap_scalp_test.py`, `chain_mispricing_deeper.py` | Deviations real but gone at the next second's prices | FAIL |

## Buying — volatility, regimes, calendar

| Test | Script | Result | Verdict |
|---|---|---|---|
| Long straddle atlas (276 time × hold × day-type cells) | `buy_straddle_atlas.py` | **0 of 276 positive in 2025-26** — options over-priced everywhere | FAIL |
| Wide first hour / gap → straddle; expiry-afternoon momentum; trend-day follow | `buy_studies_345.py` | 0 / 18, 0 / 81, 0 / 12 | FAIL |
| Regime timing (trend, efficiency, own momentum) | `buy_regime.py` | No filter separates good years in advance | FAIL |
| Event-day ATM buy (RBI / Budget / FOMC / election) | `event_buy.py` | Fails its bar | FAIL |
| Turn-of-month (L−2 → 3rd day), NIFTY daily 1995-2026 | `buy_turn_of_month.py` | +1.16% / +0.89% / +0.51% per decade (t 4.1 / 2.5 / 2.3); flat 2024-26 | **LEAD** (later) |
| Size model vs straddle price, held to the close | `deep_buy_size.py` (`RICH=1`) | Top 10%, one a day: +₹151 / +₹484; positive every year 2023-26 | **LEAD** |
| … exits for it (48) | `deep_buy_exits.py` | +50% / −25%: +₹272 / +₹512, less best-day dependent | LEAD |
| … robustness (5 model settings × cut-offs) | `deep_buy_robust.py` | Top 10% positive in all 5 settings, both periods; top 15–20% ≈ 0 | **LEAD → Vol-buy paper book** |
| … Deflated Sharpe (5 Dec, protocol check) | `vol_buy_dsr.py` | 119 trades, t 1.42, Sharpe 0.130 = the best-of-48 luck level (0.125); DSR 0.52 / 0.38 / 0.26 for 48 / 210 / 1,000 tries; needs ~535 trades for t 3 | **Not distinguishable from luck** — paper only |
| Buy fear (VIX spike → long NIFTY 5 / 10 / 20 days) | `repo_ideas.py` (A) | No excess with t ≥ 2; −17% to −34% worst trades | FAIL |
| Muravyev-Ni intraday long volatility on NIFTY | (inline check, 4 Dec; see mind map 17) | Gross ≈ 0 in 2023-26; negative after costs | FAIL |
| Goyal-Saretto realised vs implied, no ML | `literature_setups.py` (L3) | Top 10% / 20% −₹299 / −₹601 and −₹484 / −₹511 | FAIL (model needed) |

## Buying — flow, open interest, volume, breadth

| Test | Script | Result | Verdict |
|---|---|---|---|
| OI walls / writing flow / PCR change | `oi_direction.py` | Writing flow +4.1 pts / 60 min (t 3.7) 2023-24; options lose; OI data empty from 2025 | FAIL (colour real, small) |
| Writing flow re-scaled; as a selling side-chooser | `oi_flow_v2.py` | +4.6 pts (t 4.2) 2023-24; side-chooser −₹15k / −₹1k | FAIL |
| Size + colour combined | `size_colour.py` | −₹21 a trade (independent slots), −₹44 (one at a time, 30% bands) | FAIL → paper book (data collector) |
| Opening put / call volume (Maurer & Mueller) | `literature_setups.py` (L1) | The paper's direction wrong in 2023-24, gone in 2025-26 | FAIL |
| Intraday put / call volume flow (Pan-Poteshman style) | `literature_setups.py` (L2) | +3.3 pts (t 2.7) 2023-24 → +0.5 2025-26; options lose | FAIL |
| TRIN breadth (Arms index) | `repo_ideas.py` (B) | Close → close ≈ 0; intraday +0.08% (t 1.7) | FAIL (weak lean) |
| FII / Pro / Client positioning | `buy_fii.py` (stopped: already tested 23 Nov) | Rejected 23 Nov | FAIL |

## Buying — machine learning and models

| Test | Script | Result | Verdict |
|---|---|---|---|
| Candle-type GPT (64 types, transformer) | `candle_tokens.py` | Size corr 0.58; 15-min direction AUC 0.508 | FAIL (size only) |
| Chart-image CNN | `candle_images.py` | AUC 0.510 | FAIL |
| Size forecast vs straddle price, 30 / 60 min | `size_vs_implied.py` | Flat across deciles; both sides lose to costs | FAIL |
| ai_agent (ridge per action) retrained on 42k rows | `ai_agent_retrain.py` | Never buys; sells −₹142 out of sample; no skill | FAIL |
| LightGBM + Greeks + regimes (v1) | `greeks_lgbm.py` | Top 5%: CE +₹5, straddle −₹27 (vs −₹173 / −₹400 all) — skill, no profit | FAIL |
| LightGBM + XGBoost + HMM + IV forecast + risk engine (v2) | `greeks_stack_v2.py` | PE 60 min +₹223 (t 1.1, 109 trades); CE −₹92; straddle −₹518; IV forecast corr +0.08; risk engine cuts drawdown, not loss | FAIL |
| v3: 96 combinations × 3 targets, chosen on rolling 2024 folds | `greeks_stack_search.py` | CE winner −₹33 on 2025-26 (walk-forward +₹211, t 0.8); PE and straddle: no combination positive in all 3 folds | FAIL — no book |
| v3 overfitting check (PBO, 12,870 halvings, quarterly-refit out-of-sample P&L 2024-26) | `greeks_stack_pbo.py` | PBO 0.61 / 0.59 / 0.56 (CE / PE / straddle): picking the best combo is worse than a coin flip; CE family positive only from 2026 (2025 median +₹1/day) | FAIL (confirms) |

## Model-vote books

| Test | Script | Result | Verdict |
|---|---|---|---|
| Gap / big-move stress test | `vote_gap_stress.py` | Money only on ≥ 250-pt days; bleeds on quiet days | — |
| Exit rules on recorded days | `vote_exits.py` | Option stop −25% helps the aggressive copy (+₹19k, t 1.7) | FAIL (no change) |
| Exit rules offline, 712 days | `vote_exits_offline.py` | Aggressive opt25 2025 −₹33k / 2026 +₹18k; **both books lose on unseen 2025-26** | FAIL |

## Selling

| Test | Script | Result | Verdict |
|---|---|---|---|
| Families A–G (strangles, condors, asymmetric, rich-only, management, eve variants) | `sell_A.py`, `sell_A_validate.py`, `sell_B.py` … `sell_G.py` | See selling-search.md | mostly FAIL |
| Final 2025-26, run once | `sell_final.py` | All 3 candidates FAIL (2026 −₹66.9k for k3 ±1.5%) | FAIL |
| SENSEX weekly selling (BSE prices) | `sell_sensex.py` | Eve-close ±0.5% strangle +₹1,043 / +₹1,201 a week (t 3.2 / 3.3) | **PASS → SENSEX eve book** |
| SENSEX eve on real minute data / modelled stops / why SENSEX | `eve_intraday.py`, `eve_stop_model.py`, `sensex_vs_nifty_iv.py` | +₹705 a week on real minutes (t 3.2) | PASS (confirms) |
| Expiry-afternoon straddle on recorded expiries | `sell_pm.py` | 13:00 → 15:10 +₹676 an expiry (10 expiries) | small sample |
| Stress test of the expiry-selling core | `sell_stress.py` | See todo.md | — |
| Intraday selling scalper (36 cells) | `sell_scalp_1m.py` | None passes | FAIL |
| Expiry-day decay scalper (80 cells) | `expiry_theta_scalp.py` | Strong 2023-24, faded 2025-26 | FAIL |
| Calm-filtered straddle selling | `deep_sell_calm.py` | Not run (operator: buying only) | — |
| Today's short straddle from the depth tape | `today_short_straddle.py` | One-day check | — |

## LLM books

| Test | Script | Result |
|---|---|---|
| LLM buyer vs G2T10 guards, tracked | `llm_g2t10_guards_track.py` | Baseline 11–16 Nov: as is −₹6,076, + guards −₹782 |
| Scout + code risk veto on historical LLM buys | `scout_risk_code_veto.py` | Paper check (see todo.md) |

## Earlier tests whose scripts are gone

Before ~1 Dec the scratch scripts lived in each session's temporary folder and were lost when sessions ended. Their
rules and results are recorded in `doc/todo.md` (search the name): the 14-model vote and model zoo (`vote.py`,
`trees_only.py`, `dl_only.py`, `fm_forecast.py`, `zoo2.py`), all-inputs and post-2023 ML (`rich_models.py`, `post23.py`),
RL buyer (`rl_buyer.py`), 1,152-rule and 110,000-combination scans (`universe_scan.py`, `universe_combos.py`), ICT and
the operator's 8-item list (`ict2.py`, `stretch_spread.py`, `stretch_real.py`, `pead_calls.py`, `buy_regimes.py`,
`calendar_real.py`), results drift (`pead.py`, `pead8.py` — **PASS, 8 of 8 years**), institutional flow (`inst_flow.py`),
SSRN papers (`ssrn_stock.py`, `ssrn_nifty.py`, `ssrn_intraday.py`), long / short iron flies, equal-premium strangles,
expiry hedged strangles, real-price expiry checks, trade-flow and OI scalps, passive spread capture, ETF and option
arbitrage, Kronos on other markets.
