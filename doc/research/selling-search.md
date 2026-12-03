# Option-selling strategy search (started 2 Dec 2026)

Operator, 2 Dec 2026 night: "Do research, even days. Find a wonderful strategy in options selling."

## Goal

A NIFTY option-selling rule that earns a good **return on margin** after real costs, with a worst week and a drawdown
that ₹2.5 lakh of margin can carry, and that holds up out of sample. "Wonderful" is judged on:

1. Average ₹ per expiry week per lot, and per ₹1 lakh of margin (hedged books need far less margin, so can run more lots).
2. t-stat of weekly P&L ≥ 3 in the search period and ≥ 2 in each later period.
3. Worst week, worst 4 weeks, max drawdown, every year's total.
4. Still positive with **stressed fills** (stops 20% worse, sales 3% cheaper).

## Data (all real NSE prices)

- `data/nifty_opt_eod.pkl`: closing price of every strike, **nearest and next weekly expiry**, Feb 2019 – Nov 2026.
- `data/nifty_opt_ohlc_wide.pkl`: open / high / low / close per strike, nearest expiry, Apr 2019 – Nov 2026.
- NIFTY and India VIX 1-minute, Apr 2019 – Nov 2026.
- Recorder depth / structure tapes (Oct – Dec 2026): real bid / ask, for a final intraday check only.

## Realism rules (fixed)

- **Sell at the close**, not the open, unless a test is explicitly about the open: opening prints overstate what a 09:16
  sale gets (the daily strangle lost ₹1,553 a day on real 09:16 prices). The close since Aug 2026 is the closing-auction
  price, which can be traded.
- 1 pt slippage on every fill; Kite charges (today's STT) on every fill, all years.
- Stops: on the option's daily high where O/H/L/C exists (filled at the stop level + 1 pt, or at the open if it gapped
  through), otherwise on closes only (marked as such).
- Margin: approximate exchange SPAN + exposure (naked short ≈ ₹1.5 lakh a straddle / strangle lot; defined-risk
  spreads ≈ the width at risk + ₹15k), to be checked against Kite's basket-margin API before anything goes to paper.

## Overfitting guard (fixed before any result)

- **Search** on 2019-04 – 2022-12 only. **Validate** the few best on 2023-01 – 2024-12. **Final test** on 2025-01 –
  2026-11, used once per family; a rule that is changed after seeing it starts over.
- Every family's full grid is reported, not only the winner; the count of variants tried is written next to the result.
- Prefer simple rules with few knobs; a neighbourhood of settings must work, not one cell.

## Families to search

A. **Expiry-week short strangles / straddles**: entry day (1–4 sessions before expiry, at the close), strike distance
   (ATM, ±0.5 / 1 / 1.5 / 2 / 3%), stop (none, leg 1×, leg 2×, whole position 1.5×), wings (none, +2% further out).
B. **Iron condors / butterflies** (defined risk, low margin): short strikes and wing widths, return on margin.
C. **Skewed / directional selling**: put-only or call-only spreads, strikes shifted with the trend, sell the richer
   side (put skew).
D. **Volatility-conditioned**: trade only when implied is rich vs realised (VIX / realised ratio, IV percentile).
E. **Calendars and next-week selling**: sell the next expiry, buy the near; or hold the next-week strangle across the
   near expiry.
F. **Management**: profit-taking at 50–80% of credit, rolling the tested side, time exits.

## Log

| Date | Family | Variants | Result |
|---|---|---|---|
| 2 Dec | A: expiry-week naked strangles / straddles, close entries (`scratchpad/sell_A.py`, `sell_A_validate.py`, kit `sellkit.py`) | 192 searched, 7 validated | **Search 2019-22:** best neighbourhood = sell at the close **3 sessions before expiry**, strikes ±0.5–1.5%, **per-leg stop at 2× the sale** (+₹1,190–1,721 / week, t 3.9–4.9). Without a stop the same strangles earn ~₹0 with −₹72k weeks: the stop is the edge (options that double tend to keep running). Wings 2% further out cost more than they save (t ≤ 2.1). **Validation 2023-24:** k3 ±1.5% +₹525 / week (t 3.0, worst week −₹5.1k, dd −₹7.9k), k3 ±1% +₹598 (t 2.5); k2 cells and the ATM k2 straddle fail. **Fill-sensitive:** with stops filled 10% worse and sales 1% cheaper k3 ±1.5% keeps +₹400 (t 2.2), with 20% / 3% it falls to +₹245 (t 1.3). The current eve book's rule entered at the CLOSE instead of 09:16 is ~₹0 (+₹325 / +₹58): its backtest edge came from the opening print. Final 2025-26 test not yet run. |
| 2 Dec | Fill realism (`scratchpad/expiry_opens.jsonl`, NSE bhavcopy 9 Nov – 1 Dec) | 9 real entries, 23 real stops | Real 09:16 sales of the eve / day books came in **−5.8% below NSE's opening prints** in total (single legs −46% to +32%): open-print backtests overstate the credit. Real paper stop fills: **median +2%, mean +3% of the stop distance** beyond the level (worst +24% at 09:16). Realistic stress from here: stops 5% worse, sales 1% cheaper. |
| 2 Dec | Margin (Kite `/margins/basket`, 8 Dec expiry, NIFTY ~25,670) | 11 baskets | Naked straddle / strangle **₹2.07–2.18L** a lot; ±1.5% strangle + wings 1% beyond ₹79k, ±3–3.5% wings ₹91–94k, ±5% ₹1.18L; put spread ₹46k. ≈ ₹64k + ₹60 × wing width (pts). |
| 2 Dec | B: iron condors / flies (`sell_B.py`) | 160 | Wings cost ₹600–800 a week in premium, slippage and charges; every winged cell has t ≤ 2.1 in the search (a few wide condors average +₹3.6–4k but win 17–36% of weeks, t ≈ 1: crash-week payoffs). Defined risk halves the margin but not enough to beat the naked lead. |
| 2 Dec | C: asymmetric / one-sided (`sell_C.py`) | 72 + 8 validated | Search favours puts (put-only ±1% +₹1,482, call 2% / put 1% t 4.7) but they fade in 2023-24 (t 0.5–1.9); symmetric ±1.5% is the steadiest (valid +₹447, t 2.5, dd −₹9k). |
| 2 Dec | D: volatility filters (`sell_D.py`) | 14 | VIX / realised ≥ 1.2–1.4 HURTS; VIX ≥ 15 raises the per-trade edge (valid +₹1,442, n 22) but trades ~11 weeks a year. |
| 2 Dec | F: management (`sell_F.py`) | 14 | Profit takes (50 / 70%), exiting the day before expiry, and close-based position stops all lower the result; close-based stops without leg stops lose (dd −₹1L+). The intraday leg stop is the edge. E (calendars / next-week) not testable: no intraday highs for the next expiry. |
| 2 Dec | **FINAL 2025-26, run once** (`sell_final.py`) | 3 candidates | **ALL FAIL.** k3 ±1.5%: 2025 +₹9.2k, **2026 −₹66.9k**, avg −₹596 / week, worst week −₹37.9k, dd −₹77k (harsh fills −₹927 / week). k3 ±1%: −₹457 / week, dd −₹1.0L. VIX ≥ 15: −₹700 / week. The edge was strongest in 2019-22 (rich premiums), thin in 2023-24 and gone in 2025-26 (Tuesday expiries put the k3 entry before a weekend; 2026's strong rally ran through the call stops). **Not a book.** |
| 2 Dec | Live core re-scored with real 09:16 prices (`sell_stress.py`, sales 6% below the open print, stops 5% worse) | 2 books × 3 periods | Eve ±1% (09:16 entry): +₹602 / −₹109 / **+₹1,054** a week (t 2.4 / −0.6 / **3.4**) in 2019-22 / 2023-24 / 2025-26. Day straddle: +₹442 / +₹226 / +₹443 (t 2.1 / 0.6 / 1.0) — weak once real prices are used. Both: +₹1,044 / +₹117 / +₹1,497 (t 2.9 / 0.3 / 2.6). The eve book is the stronger of the two in the current regime; the day straddle's edge is mostly the opening print. |
| 2 Dec | G: eve-book variations (`sell_G.py`; open entries sell 6% below the open print, close entries 1%; stops 5% worse; picked on 2019-24, 2025-26 shown but already partly seen) | 60 | No robust improvement: rankings flip between periods. Best 2019-24 cells (open, 2 sessions before, ±0.75–1%, stop +100–150%) are ~₹0–340 a week in 2025-26 with **−₹43k to −₹51k weeks**; the tight eve cells (open k1 ±0.75–1%) are +₹1,000–1,570 a week in 2025-26 but negative in 2023-24. **Overnight gap tail:** 3 Feb 2026 (+4.9% gap) cost the unstopped ±1.5% strangle **−₹71k** in one week on 1 lot; the current rule escaped (worst −₹5.8k) only because its stop fired the day before. |
| 2 Dec | G + far wings (±3 / 4 / 5%) on the eve book | 12 | Wings lower every 2019-24 result to ≤ ₹0 and do not cap the gap week in this model (a stopped short's wing is held to expiry, by when the gap had faded; a live book would sell it with the stop, which daily data cannot price). Not worth it as tested. |
| 2 Dec | Expiry-afternoon straddle on all 10 recorded expiries (`sell_pm.py`, structure tape LTP ±0.5, 24 Sep – 1 Dec) | 3 entries × 4 stops | 13:00 → 15:10: no stop +₹676 an expiry (8/10, worst −₹5.6k); with the live book's +100% leg stop +₹188 (5/10); 14:00 entry with a +50% stop +₹536 (9/10). Ten expiries cannot separate these; the earlier "8/8, +₹1,578" (depth bid / ask, 8 expiries) does not repeat as cleanly. Keep it on paper; no change. |
| 2 Dec | **SENSEX on real BSE prices** (`scratchpad/sell_sensex.py`; data/bse_fo_bhav Jan 2024 – 13 Nov 2026, traded strikes only, lot 20; protocol fixed first: SEARCH Jan 2024 – Jun 2025, TEST Jul 2025 – Nov 2026, one look) | 60 | **Expiry-day OPEN entries are unusable**: they never lose in 150 weeks, i.e. BSE's opening prints are stale (worse than NSE's); all open-entry results discarded. On expiry day BSE's close column holds the settlement value: expiring options are valued at the last price. **Candidate: sell at the CLOSE the session before expiry, ±0.5% strangle, +50% leg stop, hold to expiry: +₹1,043 / +₹1,201 a week (t 3.2 / 3.3) search / test; harsh fills +₹754 / +₹999 (t 2.3 / 2.8); 82% of weeks won; worst week and max drawdown −₹17.5k; every year positive (2024 +₹31k, 2025 +₹71k, 2026 +₹65k).** Neighbours hold (ATM straddle +50% stop +₹1,677 / +₹1,404, t 3.3 / 2.9; ±1% +₹435 / +₹511). The same rule on NIFTY is weak (k1 close ±0–0.5%, t ≤ 1.6). |
| 2 Dec | SENSEX close-price check (BSE bhavcopy 11 / 18 / 25 Nov vs recorder quotes at 15:30) | 3 eve days | BSE's close overstates a 15:30 sale of the ±0.5% strangle by **+3.5% / +2.6% / +2.2%** (a time-averaged close): the harsh-fill case (sales 3% cheaper) is the realistic one, and it holds (t 2.3 / 2.8). Kite margin 1 Dec: ±0.5% strangle ₹2.04L, ATM straddle ₹2.05L a lot. **Tail not in the sample:** an overnight gap of 4–5% (as NIFTY's 3 Feb 2026) on a ±0.5% strangle would cost ~₹65–75k a lot. **Next: paper book (operator's go needed), real 15:25 sales, and a rule for event nights.** |
| 2 Dec | **Paper book built** (operator's go): `sensex_eve_close_strangle` in `atlas_lite/paper_expiry_sell.py` BOOKS | — | Sells the SENSEX CE / PE nearest F ± 0.5% at the real bids 15:25–15:29 the session before expiry, per-leg stop +50% on the last price (bought at the ask), close 15:14 on expiry day; `skip_expiries` list for event nights (empty to start). Dashboard card in Active; tests 1,106. Judge after 2–3 months of paper fills against the backtest's +₹754–1,201 a week. |
| 3 Dec | **Why SENSEX and not NIFTY?** (`scratchpad/sensex_vs_nifty_iv.py`; eve close → expiry close, ATM straddle, 2024-26) | 2 indices | **Not richer options:** implied / realised move SENSEX 1.08 vs NIFTY 1.13; same-date annualised IV SENSEX / NIFTY 1.04. Same period 2024-26, eve close ±0.5%: **no stop** SENSEX +₹211 / week (t 0.3) vs NIFTY +₹784 (t 1.6); **+50% leg stop** SENSEX +₹1,119 (t 4.6) vs NIFTY +₹450 (t 1.1). The whole SENSEX edge is the stop (one leg stopped in ~9 weeks of 10), and every stop falls on expiry day, priced from BSE's expiry-day open / high prints. |
| 3 Dec | BSE expiry-day open prints vs recorder (12 / 19 / 26 Nov) | 42 legs | Off by **−26% to +150%** from the real 09:16 price (stale, both ways): stale-low opens let a real gap through the stop fill at the cheap stop level; stale-high prints inflate the day's high (false stops). **The SENSEX candidate's backtest is not trustworthy**; the paper book's real fills decide. Possible check: model expiry-day option prices from SENSEX's own minute path (Kite historical index data) instead of BSE prints. |
| 3 Dec | **Modelled-stop check** (`scratchpad/eve_stop_model.py`; Kite 1-min SENSEX index history downloaded to `data/kite_history/sensex_1m_long.json`, 26 Dec 2023 – 2 Dec 2026; each leg's vol implied from the real eve close, expiry day repriced each minute from the index's own high / low, stop at 1.5x, 2024-26) | 2 indices × 4 rules × 3 overnight-variance settings | **Without stops the model reproduces the daily data almost exactly (week-by-week corr 0.98).** With stops the model is harsher than reality even on NIFTY's good data (NIFTY ±0.5% +50%: model −₹325 vs data +₹450 a week at overnight 0.4; constant-vol pricing ignores the expiry-day vol crush, so it over-triggers stops). SENSEX ±0.5% +50%: model +₹173 / +₹434 / +₹704 a week (t 0.5 / 1.4 / 2.2 at overnight 0.25 / 0.4 / 0.6) vs data +₹1,014. **The SENSEX-over-NIFTY gap survives the model** (+₹700–830 a week under every setting, vs +₹560 in the data): BSE's bad prints do not explain it, but the absolute edge after the model's bias is uncertain (≈ ₹0–1,200 a week). Verdict: plausible, unproven; the paper book's real fills decide. |
| 3 Dec | **Eve-close strangle on REAL 1-minute option prices** (`scratchpad/eve_intraday.py`; free HF dataset thetrademarkk/india-index-options-1m, CC-BY-NC, 304 files in `data/hf_options/` (SENSEX 148 weekly expiries Aug 2023 – Jul 2026, NIFTY 154); quality checked: near-money daily highs / lows match NSE / BSE (median 0.00–0.34%); sale = last trade at / before 15:25 − 1 pt, stops on each minute's high (gap at the 09:15 open filled at the open), stop slippage 5% of the distance + 1 pt, exit 15:14 last trade + 1 pt, Kite charges) | 2 indices × 5 rules | **SENSEX ±0.5%, +50% leg stop (the paper book's rule): +₹705 a week (t 3.2), 74% of weeks won, worst week −₹14.7k, max drawdown −₹15.2k, every year positive (2023 part +₹5.0k, 2024 +₹22.8k, 2025 +₹59.5k, 2026 to Jul +₹13.4k); 143 weeks, 5 skipped for missing bars.** Neighbours: ATM straddle +50% +₹1,311 (t 3.5, every year positive), ±0.5% +100% +₹751 (t 2.9), ±1% +50% +₹320 (t 2.1); no stop +₹471 (t 0.8). **NIFTY, same rules: no edge** (±0.5% +50% +₹125, t 0.3, worst week −₹60k; no stop +₹483, t 0.9). Confirms the daily-data finding and the model: on SENSEX the stop adds the edge; on NIFTY it does not. **Verdict: the SENSEX eve book has a real backtest edge of roughly ₹700 a week a lot (≈ 18% a year on ₹2.04L margin), smaller than the daily-data estimate (₹1,000–1,200).** Untested still: overnight gaps larger than 2023-26 had; trade prices, not bids. |
