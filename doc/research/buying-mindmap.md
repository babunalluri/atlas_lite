# Option buying — mind map (started 4 Dec 2026)

Working map for the search for a buying edge. Each branch: what drives it, what was tested (with the result), what is
still open. Update it as studies finish. Protocol for every new study: rules frozen before running, real 1-minute option
prices (HF, Aug 2023 – Jul 2026), search Aug 2023 – Dec 2024, test Jan 2025 – Jul 2026 once, Kite charges, 1 lot.

## The equation

A bought option's P&L over a holding time:

    P&L ≈ delta × NIFTY move my way  +  ½ gamma × move²  +  vega × IV change  −  theta × time  −  spread  −  charges

So a buyer can only win from one of four sources:

1. **Direction** — predicting the sign (and size) of the move better than chance (delta).
2. **Volatility** — the move is bigger than the option price assumed (gamma, vega): realised > implied.
3. **Cost** — paying less spread / charges / decay for the same exposure.
4. **Convexity** — rare large moves that pay many times the premium (tails).

## 1. Direction (delta)

| Branch | Tested | Result |
|---|---|---|
| Indicators / chart patterns (Supertrend, Darvas, UT Bot, squeeze, EMA pullback, ICT sweeps / FVG, ADX / DI, volume breakout) | Nov – Dec | all FAIL after costs |
| Rule scans (1,152 rules; ~110,000 combinations) | 30 Nov | FAIL (best rules die out of sample) |
| Machine learning on price (14 models, RL, breadth inputs, foundation models) | 26 – 28 Nov | AUC 0.50 – 0.53 = coin flip |
| LLMs (Sonnet, GPT, Gemini, free models) | Nov – Dec | no edge shown; V3 on paper |
| Time-of-day drift: afternoon stretch (≥ 0.5 – 0.75% from open at 14:00, follow) | 4 Dec, real prices | **real but small NIFTY drift (+7 to +20 pts a trade, 5 of 6 years)**; ATM / ITM options ≈ 0 in 2025 – 26, futures cost ~15 pts (STT 0.05%) — FAIL |
| Order flow (aggressor ticks), intraday OI / PCR / max pain | 30 Nov | FAIL |
| Cross-market: SENSEX spillover, US overnight fade | Nov | FAIL / retired |
| Results drift (PEAD) — **stocks, shares, 20 – 60 days** | 24 Nov | **PASSED 8 of 8 years (+2.8% a trade vs NIFTY, t 4.8)**; via stock calls FAIL (1 in 18 have options, decay) |
| **Open:** volatility-conditioned direction (follow only on days the first hour says "trend day") | — | study 5 |
| **Open:** daily positioning (NSE participant-wise OI: FII index futures / options net change → next-day direction) | — | needs NSE archive download |
| **Open:** index events with forced flows (index rebalancing, MSCI / FTSE review days at 15:30) | — | few events a year |

## 2. Volatility (gamma / vega): realised > implied?

| Branch | Tested | Result |
|---|---|---|
| Long ATM straddle at every 15-min slot × 15 / 30 / 60 min / to 15:14 × expiry / day-before / other (276 cells) | 4 Dec, real prices | **0 of 276 positive in 2025 – 26** — options are over-priced everywhere (variance risk premium) |
| Buy when IV cheap vs realised; after sellers lose; multi-day; overnight; calendars; event days | 25 – 28 Nov | FAIL |
| IV pop after spot jumps; IV mean-reversion scalps | 30 Nov | FAIL |
| **Open:** conditional — days whose first hour is unusually wide (vol clusters; does intraday IV lag it?) | — | study 3 |

## 3. Cost

| Branch | Tested | Result |
|---|---|---|
| Deep ITM (delta ~1, little time value, STT on premium only) | 4 Dec | helps a little; no edge to carry |
| Futures | 3 – 4 Dec | ~₹950 a round trip at today's STT — kills small edges |
| Debit spreads | 28 Nov | two legs of cost — worse |
| Passive (limit) buying / market making | 1 Dec | FAIL |

## 4. Convexity (tails)

| Branch | Tested | Result |
|---|---|---|
| Long straddles / strangles for tail days | Nov | FAIL (tails too rare to pay the decay) |
| **Open:** expiry-day afternoon OTM in the direction of a strong day ("zero-hero" with a trend filter) | — | study 4 |

## Where this points

- Unconditional buying loses everywhere: the price of options already includes the average move, plus a premium.
- A buyer needs a *conditional* edge: a situation where the market under-prices the coming move (vol) or its direction.
- The only setups that ever passed a pre-set bar were a *selling* premium (expiry-week, SENSEX eve) and a *stock*
  drift held for weeks (PEAD). Both are slow, structural effects, not intraday patterns.

## Study log (4 Dec 2026 deep-dive)

1. Afternoon stretch on real prices (scratchpad/buy_stretch.py): 0 / 54 cells pass; index drift real but small.
2. Long straddle atlas (scratchpad/buy_straddle_atlas.py): 0 / 276 cells pay in 2025 – 26.
3. Wide first hour (top 20% / 10%) or gap ≥ 0.7% → ATM straddle (scratchpad/buy_studies_345.py): 0 / 18 pass;
   search +₹978 to +₹2,168, test −₹44 to −₹639 a trade.
4. Expiry-day afternoon momentum, ATM / OTM (same script): 0 / 81 pass; search best +₹904, test −₹533.
5. Trend-day follow from 10:15 (wide first hour, close near its extreme): 0 / 12 pass; ≈ 0 search, −₹400 to −₹900 test.

**Pattern across 1 – 5: buying made money in 2023 – 24 and loses in 2025 – 26 — every setup.** 2023 – 24 was a strong
trending market (election year rally and fall); 2025 – 26 is choppier and quieter. The edge looks like the *regime*, not
the pattern. New branch → **6. Regime timing:** can a real-time measure (trailing realised vs implied volatility, trailing
trend strength, trailing P&L of a simple buying rule) say when buying works? Must be judged on the regime switch itself.

6. Regime timing (scratchpad/buy_regime.py): previous-20-day trend size, efficiency, own P&L momentum — none separates the
   good years in advance (own-momentum filter worse). FAIL.
7. FII / Pro / Client positioning → next day: ALREADY TESTED 23 Nov (inst_flow.py, 1,861 days, REJECTED) — skipped.
8. **Turn-of-month (scratchpad/buy_turn_of_month.py; NIFTY daily 1995-2026 from Kite) — LEAD, the first of the deep-dive.**
   Long from the close two days before a month's last trading day (L-2) to the close of the 3rd trading day of the next
   month (5 days; grid of 9 windows frozen first):

   | Period | TOM avg | normal 5 days | excess t | up |
   |---|---|---|---|---|
   | 1995-2005 (unseen when frozen) | +1.16% | −0.29% | 4.1 | 62% |
   | 2006-2015 (unseen when frozen) | +0.89% | +0.14% | 2.5 | 66% |
   | 2016-2026 | +0.51% | +0.08% | 2.3 | 58% |

   All 27 window × period cells positive. Futures cost ≈ 0.15% (15 pts + carry). Per-trade sd 2.2% (≈ ±₹36k a lot),
   worst −4.6% (Sep 2024). **Weak spot: 2024 −0.17%, 2025 −0.09%, 2026 +0.24% — the last three years ≈ 0** (shrinking:
   1.16 → 0.89 → 0.51 → ~0?). Diagnostic (not used to choose): starting L-4 is stronger (+0.93% 2006-26, t 4.6) — the
   monthly F&O expiry / rollover week and SIP dates fall there.
   Open: is it the monthly expiry week rather than the calendar month end? cheapest vehicle (synthetic long CE − PE vs
   futures vs ITM call) on real option prices; paper book only on the operator's call.

**Map update:** the only buying-side effects that survive are slow and flow-driven (results drift in stocks, turn of
month in the index), measured in days, not minutes. Intraday, option costs and the volatility premium beat every signal.

## Candle types, images and size (4 Dec night, operator's idea)

9. **Candle-type language model** (scratchpad/candle_tokens.py, ../AI-trader/.venv torch): 696,655 NIFTY 1-min candles
   → 64 types (k-means on body / wicks / range / gap scaled by ATR + VIX move), 4-layer causal transformer, train 2019-22,
   test 2025-26. Next type: CE 3.737 vs bigram 3.854 / unigram 3.908, no overfitting (train 3.770). Next 1-min direction
   AUC 0.540 (bigram 0.526; tiny 1-min reversal). **Next-candle size corr 0.577 vs ATR 0.479 — size is predictable.**
   15-min direction (probe) AUC 0.508 vs 0.506 baseline; top decile +0.25 / +0.91 pts vs ~10 cost. KILL for direction.
10. **Chart-image CNN** (scratchpad/candle_images.py; Jiang-Kelly-Xiu style 20-candle images + VIX strip, 207,759
    images): best VAL AUC 0.515, TEST AUC 0.510, top decile +0.20 / +0.42 pts. KILL.
11. **Size forecast vs the option price** (scratchpad/size_vs_implied.py; gradient-boosting forecast of |move| over 30 /
    60 min vs the ATM straddle's implied move, every 15 min on real option prices): R deciles are flat — long straddles
    lose −₹238 to −₹392, short straddles −₹115 to −₹295 in EVERY decile (TEST). The option price already knows the size
    as well as our model; and at 30-60 min both sides lose to the round trip (4 legs × spread + charges ≈ ₹250) — the
    volatility premium is only collectable over longer holds (the selling books hold to the close / overnight). FAIL.

**Map update:** direction from candles — coin flip in every representation (numbers, tokens, images). Size —
predictable, but already in the option price, so no short-horizon trade pays either way. Remaining open uses of the size
forecast: stop widths / skip days for the long-hold selling books (not a buying edge).

## Colour from non-price information (4 Dec night, operator: "use any other logic to find the color")

12. **Open interest** (scratchpad/build_oi_cache.py → data/hf_options/_nifty_oi_15m.pkl, 714 days of minute OI by
    strike; scratchpad/oi_direction.py; every 15 min 10:00-14:30, follow and fade both counted):
    - S1 OI walls (near max-PE-OI support → up, near max-CE-OI resistance → down): no colour in SEARCH (+0.1 / +0.3 pts);
      TEST the opposite way (fade +4.0 pts / 60 min, t 2.3) — unstable. FAIL.
    - **S2 writing flow (puts written faster than calls within ±200 pts since 09:20 → up): real colour in BOTH periods —
      60 min +4.1 pts (t 3.7, hit 56%) SEARCH, +4.0 pts (t 1.1, hit 57%) TEST** (TEST has only 215 signals: OI scale
      changed after the Nov 2024 SEBI lot / expiry rules, so the SEARCH cut-off rarely fires). But +4 pts < ~10 pts
      option cost: ATM option −₹89 / −₹62 a trade. FAIL as a buy; **a real but small colour signal**.
    - S3 PCR change: SEARCH +3.7 pts (t 3.2), TEST −1.4 — flipped. FAIL.
    Open: S2 with a per-day normalisation (fires as often in 2025-26); S2 as a side-chooser for the SELLING books (sell the
    side writers are adding to) — where a 4-pt lean is worth having and costs are already paid.

12b / 12c (scratchpad/oi_flow_v2.py) — **DATA LIMIT FOUND:** the HF dataset's open interest is complete only to Dec 2024
(every month 100% of days usable); Jan 2025 – Apr 2026 has 2 usable days in 16 months, May – Jul 2026 a few. So every OI
"TEST" figure above (study 12's 215 signals, 12b's 150) comes from a handful of days — **OI logic has NO valid
out-of-sample test in this data.** Kite gives minute OI only for live contracts; our recorder keeps OI for the ATM
strike only (feed ce_oi / pe_oi, chain PCR), not per strike.
- 12b S2 re-scaled by trailing-20-day percentiles: 2023-24 60 min +4.6 pts (t 4.2, hit 56%), 30 min +2.1 (t 2.9) —
  consistent with study 12; 2025-26 untestable.
- 12c S2 as the side-chooser of the expiry-afternoon straddle (13:00 → 15:10, +100% leg stop), judged on 2023-24 where
  OI exists: shift ±50 −₹15,317 vs base over 74 expiry days; one side only −₹958; non-expiry days worse too (−₹7.8k /
  −₹21k). **A 4-pt hourly lean does not help the seller** (stops and gamma swamp it). FAIL.
Open: record per-strike OI (±200 pts, every minute) from now on in the recorder, and re-test S2 on 2-3 months of fresh
data (the only clean out-of-sample left).

## Deep research 2 — buying with the trained models (4 Dec night)

13. **Size model vs option price, held to the close** (scratchpad/deep_buy_size.py; forecaster of |NIFTY move to 15:10|
    trained 2019-22 on NIFTY + VIX only; R = forecast / straddle-implied move; buy ATM straddle or ±200 strangle at
    09:30-14:00, sell 15:10). First version: 0 cells pass, but non-expiry R deciles slope the right way in TEST (−₹618 →
    −₹121 per straddle). **Richer forecaster (RICH=1: previous 1 / 5-day range, previous open-close and close-close moves,
    overnight VIX change, today's range so far vs normal) — chosen after seeing the first run:**
    - non-expiry straddle, R top 10%: +₹231 (t 1.4) SEARCH / +₹145 (t 0.7) TEST; top 5%: +₹374 / +₹287.
    - ONE TRADE A DAY (first slot over the cut): top 10% +₹151 / +₹484 (52 test days, 44% won); top 5% +₹321 / +₹1,045
      (27 test days, 52% won). **Positive in every year 2023, 2024, 2025, 2026** (top 10%: +110 / +180 / +592 / +127).
    - But t ≈ 0.5-1.5 and long-volatility shaped: top 10% made +₹35,281 over 119 days, only +₹218 without its best 3 days.
    - Expiry days: no signal (noisy, negative).
    **Status: LEAD — the first buying signal positive in both periods and every year, with a reason (buy volatility only
    when a better forecaster expects more movement than the price). Not an edge yet (t < 2, best-days dependent).**
    Next: replicate on SENSEX options (independent-ish data); exits for the straddle (keep the convex tail); then a
    paper book if it holds.
    - **Exits** (scratchpad/deep_buy_exits.py, 48 cells on the top-10% one-a-day signals, picked on SEARCH): target +50% of
      the straddle with stop −25% → +₹272 / +₹512 a trade (hold-to-close +₹147 / +₹484); total +₹44,894 over 119 days and
      +₹10,085 without the best 3 days (hold-to-close −₹9). 3 of 48 exits beat hold-to-close in both periods. t ≈ 1.2.
    - **Robustness** (scratchpad/deep_buy_robust.py; 5 forecaster settings × cut-offs): the top 10% is positive in BOTH
      periods for all 5 settings with the +50% / −25% exit (+₹192 to +₹599 SEARCH, +₹164 to +₹516 TEST); the top 15–20% is
      ≈ 0 or negative. The edge lives only in the extreme tail. Rough size: +₹300–500 a trade, ~40 trades a year, 1 lot.
    - Data limit: real option prices only from Aug 2023 (119 signal days); the forecaster can't be re-tested on older
      option data (it was trained on 2019-22). More evidence can only come from new days → paper book.

## Ideas from the GitHub repo check (4 Dec night; scratchpad/repo_ideas.py)

Repos read: je-suis-tm/quant-trading, goldspanlabs/optopsy, PyPatel/Options-Trading-Strategies-in-Python,
mcf-long-short/ibkr-options-volatility-trading, RajeshSivadasan/alice-blue-options-buying, umeshkedimi/ema_vwap,
himanshisharmaa/Algo-Trading, ayushk2s/IndianOptionsStrategy (independently finds buying loses, short strangle the only
sound idea, and a look-ahead "100% win" fake), zuxfoucault/optlab-py (VRP real, retail frictions remove it). Only two
untested ideas, both from PyPatel:
14. **Buy fear** (VIX spike → long NIFTY 5 / 10 / 20 days; India VIX daily 2009-2026 from Kite →
    data/kite_history/vix_daily_long.json): no signal beats normal drift with t ≥ 2 in either period; VIX ≥ 22 is above
    normal in both (+0.65 / +0.82% over 5 days vs +0.33 / +0.26%) but t ≈ 1; worst trades −17% to −34% (2020). FAIL.
15. **TRIN** (Arms index from the NSE cash bhavcopy, 2015-2026; |z| ≥ 1.5 vs 20 days; high TRIN → long next day):
    close → close ≈ 0 (t 0.1 / 0.5) — FAIL as a daily signal. Next day 09:15 → 15:10 +0.08% (t 1.7, 261 days 2021-26) and
    a real ATM option bought 09:16 → 15:10 +₹1,714 / +₹682 a trade (2023-24 / 2025-26, t 1.6 / 0.9, medians negative):
    a weak intraday lean (after heavy selling the next day gaps down then recovers?), not an edge.

16. **ai_agent retrained** (scratchpad/ai_agent_retrain.py; the retired ridge-per-action design, 11 of its 12 inputs — PCR
    dropped, no OI after 2024 — on 42,351 five-minute rows of real option prices, 30-min holds, ₹150 predicted-net gate):
    it **never chose a buy** (no long CE / PE ever predicted ≥ ₹150 net); its sells: +₹228 in-sample, **−₹142 TEST**
    (walk-forward −₹63), not better than a random side. Prediction vs outcome correlation on TEST +0.005 / +0.016 (buys),
    +0.012 / +0.021 (sells) — no skill. REJECT; it stays retired.

## Literature (4 Dec night) — the famous option-buying papers and what our data says

Global: Coval & Shumway 2001 (ATM straddles lose ~3% a week), Bakshi & Kapadia 2003 (negative volatility risk premium),
Broadie-Chernov-Johannes 2009, Goyal & Saretto 2009 (buy straddles when realised > implied), Pan & Poteshman 2006
(signed option volume predicts returns), Boyer & Vorkink 2014 (lottery-like options lose most), Muravyev & Ni 2020
(options cheap intraday, dear overnight), Beckmeyer-Branger-Gayda 2023 (retail 0DTE loses, ~60% costs),
Bryzgalova-Pavlova-Sikorskaya 2023. India: SEBI studies 2023-2026 (~9 in 10 individuals lose; FY25 ≈ ₹1.06 lakh crore;
97% mainly option buyers), Agarwal-Ghosh-Prabhala-Zhao 2025 "Animal Spirits on Steroids" (retail day-trades index
options, losses near expiry), Bhat-Pandey-Rao 2024 (Muravyev-Ni on NIFTY 2017-20).
17. **Muravyev & Ni on NIFTY 2023-26** (ATM straddle 09:16 → 15:14): non-expiry gross +₹34 / +₹141 / −₹632 (t −2.6) / +₹168
    a day (2023 / 24 / 25 / 26), after costs negative every year; expiry worse. The intraday premium is gone. FAIL.
18. **Literature setups** (scratchpad/literature_setups.py; option volume complete for all 2023-26):
    - L1 Maurer & Mueller opening put-heavy volume → down: the opposite held in 2023-24 (fade +10.5 pts 09:30-10:30, t 1.9)
      and vanished in 2025-26 (+2.3, t 0.4); every option version loses. FAIL.
    - L2 put / call share of the last 15 min: put-heavy → down +3.3 pts / 60 min (t 2.7) in 2023-24, +0.5 (t 0.5) in
      2025-26; options lose (−₹82 to −₹218). FAIL.
    - L3 Goyal & Saretto without ML (20-day realised move vs implied): top 10% / 20% straddles −₹299 / −₹601 and −₹484 /
      −₹511 — worse than nothing. **The plain ratio fails where the trained forecaster (Vol-buy) works: the model is what
      finds the cheap days.**

19. **LightGBM / XGBoost / HMM / IV forecast / risk engine** (research/scripts/greeks_lgbm.py, greeks_stack_v2.py,
    greeks_stack_search.py; 34,884 five-minute rows of real option prices; inputs: Greeks from real prices — IV, skew,
    delta, gamma, vega, theta % per hour, gamma-theta breakeven move — realised vol, ADX, efficiency, ranges, gap, VIX,
    k-means / 3-state HMM regimes, an IV-change forecast):
    - v1 LightGBM: top 5% of predictions cut the buyer's loss (CE −₹173 → +₹5; straddle −₹400 → −₹27) but no profit;
      most useful inputs are regime ones (gap, previous ranges, range so far, VIX), Greeks rank lower.
    - v2 ensemble: PE 60 min +₹223 a trade (t 1.1, 109 trades, median +₹153); CE −₹92; straddle −₹518. IV forecast skill
      ≈ 0 (corr +0.08). Risk engine: CE drawdown −₹44k → −₹31k, but PE profit +₹24k → +₹9k — it shapes losses only.
    - v3 search (96 combinations per target, chosen on 3 rolling 2024 folds, judged once on 2025-26): CE winner −₹33
      (2025 −₹334, 2026 +₹398; walk-forward +₹211, t 0.8); PE and straddle: **no combination positive in all three
      2024 folds** — v2's PE +₹223 was a lucky configuration. **FAIL — no book.**

20. **Backtest protocol check against the literature** (5 Dec; operator: "is our way of backtesting correct?").
    Method matches the standard (frozen rules, one-look time split, walk-forward, real costs, random baseline, rolling
    folds). Gaps: t ≥ 2 is too low for hundreds of tries (Harvey-Liu-Zhu: t ≥ 3), and the 2025-26 test period has been
    reused by 40+ studies. Applied to what we have:
    - **Vol-buy, Deflated Sharpe** (research/scripts/vol_buy_dsr.py): 119 trades, +₹377 avg, per-trade Sharpe 0.130,
      t 1.42, skew +2.0. Expected best-of-N Sharpe from luck alone: 0.125 (N 48, the exit grid only), 0.154 (N ~210, the
      whole Vol-buy path), 0.181 (N ~1,000, all buying research). **DSR 0.52 / 0.38 / 0.26 — bar 0.95.** Even counting
      only the final exit grid, Vol-buy's result is what the luckiest of 48 random variants would show. ~535 trades are
      needed for t 3 at this Sharpe (≈ 13 years at ~40 a year). Keep the paper book (it costs nothing) but read it as
      unproven; no real money on it.
    - **v3 search, probability of backtest overfitting** (research/scripts/greeks_stack_pbo.py; 96 combos, quarterly
      refit, out-of-sample daily P&L Jan 2024 - Jul 2026, 16 blocks, 12,870 halvings): PBO 0.61 CE / 0.59 PE / 0.56
      straddle — the half-sample winner lands in the bottom half of the other half more often than not. CE: 83 of 96
      combos positive over 2024-26, but by year 55 / 49 / 81 of 96 with median +₹5 / +₹1 / +₹112 a day — a 2026 effect,
      not skill. FAIL confirmed.
    **Conclusion: no buying setup in this research clears the literature's bar. The buying question is closed until
    one of the reopen conditions in NOT_BUILT.md happens.**

21. **Candle-open scalp, exit at ±N NIFTY pts** (5 Dec; operator: "take position on open, exit 20 points up or down";
    research/scripts/scalp_5m_20pts.py, `BAR=1` for 1-min): side from the previous candle (follow / fade / coin flip),
    ATM option, exit at ±N pts or 15:10, one at a time. 5-min ±20: −₹129 / −₹139 a trade, ~25 a day = −₹2,900 / −₹3,700
    a day; 1-min ±5: ~210 a day = −₹26k / −₹29k a day. Target first 45–51% in every version, follow = fade = random,
    cost ≈ ₹130 a trade. Size and OI colour (studies 11–12) don't rescue it: size is priced, colour is +4.6 pts an hour
    (< 1 pt in 5 min). FAIL.

22. **Outside write-up: gap exhaustion + VWAP reversal (A) and compression → expansion (B)** (5 Dec;
    research/scripts/gap_vwap_squeeze.py; staged as the write-up asks — NIFTY points first, then real options; no
    historical futures minutes, so VWAP = TWAP on the index 2019-26 and option-volume-weighted on 2023-26).
    - Stage 2, NIFTY points (2019-22 / 2023-24 / 2025-26, gross): A best +5.5 / +2.0 / −4.7, B best +8.4 / −3.6 / −0.9 —
      a few points at most against ~15 pts futures cost; random entries with the same exits are within noise of them.
    - Stage 3, options (non-expiry, ATM or 1 ITM, R-based stop, 1.5R target, 30-45 min or close): A 1 of 48 cells positive
      in both periods (chosen +₹342 → −₹289, 15 / 20 trades); B 0 of 64, every cell negative in 2023-24.
    - The write-up's own findings agree with ours (ORB fails; opening reversals shrink after costs). Its staged plan
      (underlying edge → options → ML ranking) is right, and it stops at stage 2: there is no underlying edge to rank.
    FAIL.
