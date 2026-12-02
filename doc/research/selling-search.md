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
