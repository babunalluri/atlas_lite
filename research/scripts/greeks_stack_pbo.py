#!/usr/bin/env python3
"""Probability of Backtest Overfitting (Bailey, Borwein, Lopez de Prado & Zhu 2017, CSCV) for the v3 96-combination
search (greeks_stack_search.py). Operator 5 Dec 2026: "1 and 2". Run with ../AI-trader/.venv.

Every combo gets out-of-sample daily P&L for Jan 2024 - Jul 2026: models refit each quarter on all earlier rows
(expanding), applied to the next quarter. Days with no trade = 0. The day x combo matrix is cut into S = 16 time
blocks; for each of the C(16, 8) = 12,870 halvings the best combo on one half (mean daily P&L) is ranked on the other.
PBO = share of halvings where the in-sample winner lands in the bottom half out of sample (> 0.5 = selection is worse
than useless). Also: how often the in-sample winner is still positive out of sample.
Caveat: the HMM prior is fitted on Aug 2023 - Aug 2024 (as in v2 / v3), a small look-ahead for 2024 rows.
"""
import itertools
import pickle
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research/scripts"))
import greeks_stack_search as s3  # noqa: E402
import greeks_stack_v2 as v2  # noqa: E402

QUARTERS = [("2024-01-01", "2024-03-31"), ("2024-04-01", "2024-06-30"), ("2024-07-01", "2024-09-30"),
            ("2024-10-01", "2024-12-31"), ("2025-01-01", "2025-03-31"), ("2025-04-01", "2025-06-30"),
            ("2025-07-01", "2025-09-30"), ("2025-10-01", "2025-12-31"), ("2026-01-01", "2026-03-31"),
            ("2026-04-01", "2026-07-31")]
S = 16


def pbo(M):
    T, N = M.shape
    blocks = np.array_split(np.arange(T), S)
    logits, oos_pos = [], 0
    for half in itertools.combinations(range(S), S // 2):
        ins = np.concatenate([blocks[i] for i in half]); oos = np.concatenate([blocks[i] for i in range(S) if i not in half])
        best = int(np.argmax(M[ins].mean(0)))
        o = M[oos].mean(0)
        rank = (o < o[best]).sum() / (N - 1)  # 0 = worst, 1 = best out of sample
        rank = min(max(rank, 1e-6), 1 - 1e-6)
        logits.append(np.log(rank / (1 - rank)))
        oos_pos += o[best] > 0
    logits = np.array(logits)
    return (logits <= 0).mean(), oos_pos / comb(S, S // 2), np.median(logits)


def main():
    rows = pickle.loads(v2.CACHE.read_bytes())
    s3.hmm_inputs(rows)
    combos = list(itertools.product(("base", "hmm", "iv", "both"), ("lgb", "xgb", "avg", "agree"), (0.98, 0.95, 0.9), (False, True)))
    import os
    for tgt in os.environ.get("TARGETS", ",".join(s3.TARGETS)).split(","):
        ok = [r for r in rows if r["y"][tgt] is not None]
        all_days = sorted({r["d"] for r in ok if r["d"] >= QUARTERS[0][0]})
        pnl = {c: defaultdict(float) for c in combos}
        for qs, qe in QUARTERS:
            train = [r for r in ok if r["d"] < qs]; ap = [r for r in ok if qs <= r["d"] <= qe]
            if not ap:
                continue
            ivp = s3.iv_forecast(ok, tgt, max(r["d"] for r in train))
            for inputs in ("base", "hmm", "iv", "both"):
                preds = s3.fit_predict(train, ap, tgt, inputs, ivp)
                for c in combos:
                    if c[0] != inputs:
                        continue
                    for r in s3.policy(ap, s3.select(preds, c[1], c[2]), tgt, c[3]):
                        pnl[c][r["d"]] += r["y"][tgt]
            print(f"  {tgt}: quarter {qs} done", flush=True)
        M = np.array([[pnl[c][d] for c in combos] for d in all_days])
        p, pos, med = pbo(M)
        means = M.mean(0)
        print(f"\n== {tgt}: {len(all_days)} days x {len(combos)} combos (out-of-sample, quarterly refit)")
        print(f"   PBO {p:.2f} | in-sample winner positive out of sample in {pos:.0%} of halvings | median logit {med:+.2f}")
        print(f"   combos with positive mean daily P&L over 2024-26: {(means > 0).sum()} of {len(combos)}; best ₹{means.max():+,.0f}/day, "
              f"median ₹{np.median(means):+,.0f}/day", flush=True)
        for y in ("2024", "2025", "2026"):
            ym = M[[d.startswith(y) for d in all_days]].mean(0)
            print(f"   {y}: combos positive {(ym > 0).sum()} of {len(combos)}, median ₹{np.median(ym):+,.0f}/day", flush=True)
        pickle.dump((all_days, combos, M), open(ROOT / f"research/scripts/greeks_stack_pbo_{tgt}.pkl", "wb"))


if __name__ == "__main__":
    main()
