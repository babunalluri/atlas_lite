#!/usr/bin/env python3
"""Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) and a multiple-testing t bar (Harvey, Liu & Zhu 2016) for the
Vol-buy rule: non-expiry, first slot with R in the SEARCH top 10%, ATM straddle, +50% / -25% / 15:10, one a day.
Operator 5 Dec 2026: "1 and 2" (check the one survivor against the backtesting literature).

Per-trade Sharpe (not annualised) over all 119 signal days (Aug 2023 - Jul 2026). Trial count N is uncertain, so it is
shown at three levels: 48 (exit grid only), ~210 (the whole Vol-buy path: 2 x 72 grid cells + exits + robustness),
~1,000 (all buying research). Variance of the trials' Sharpe ratios is measured on the 48 exit cells (same days).
DSR = P(true Sharpe > 0) after accounting for N trials, skew and fat tails. Literature bar: DSR >= 0.95.
"""
import itertools
import json
import math
import sys
from statistics import NormalDist, mean, pstdev

sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, "/Users/babunalluri/MyWork/atlas_lite/research/scripts")
from buy_research_kit import HM, load, mins  # noqa: E402
from deep_buy_exits import run  # noqa: E402

N01 = NormalDist()
GAMMA = 0.5772156649


def moments(x):
    m, s = mean(x), pstdev(x)
    sk = mean(((v - m) / s) ** 3 for v in x)
    ku = mean(((v - m) / s) ** 4 for v in x)
    return m / s, sk, ku


def expected_max_sr(var_sr, n):
    return math.sqrt(var_sr) * ((1 - GAMMA) * N01.inv_cdf(1 - 1 / n) + GAMMA * N01.inv_cdf(1 - 1 / (n * math.e)))


def dsr(sr, sk, ku, T, sr0):
    return N01.cdf((sr - sr0) * math.sqrt(T - 1) / math.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2))


def main():
    rows = [r for r in json.load(open("/Users/babunalluri/MyWork/atlas_lite/research/scripts/deep_buy_size_rows_rich.json")) if not r["exp"]]
    srch = sorted(r["R"] for r in rows if r["d"] <= "2024-12-31")
    cut = srch[int(len(srch) * 0.9)]
    first = {}
    for r in sorted(rows, key=lambda r: (r["d"], r["T"])):
        if r["R"] >= cut and r["d"] not in first:
            first[r["d"]] = r
    days = load()
    cells = {}
    for cfg in itertools.product((0.3, 0.5, 1.0, None), (0.25, 0.4, None), (True, False), (None, 120)):
        out = {}
        for d, r in first.items():
            prev = HM[mins(r["T"]) - 1]
            if prev in days[d]["idx"]:
                K = round(days[d]["idx"][prev][3] / 50) * 50
                v = run(days[d], K, r["T"], *cfg)
                if v is not None:
                    out[d] = v
        cells[cfg] = out
    srs = [moments(list(o.values()))[0] for o in cells.values() if len(o) > 10]
    var_sr = pstdev(srs) ** 2
    x = list(cells[(0.5, 0.25, False, None)].values())
    T = len(x)
    sr, sk, ku = moments(x)
    t = sr * math.sqrt(T)
    psr = dsr(sr, sk, ku, T, 0.0)
    print(f"Vol-buy rule: {T} trades, avg ₹{mean(x):+,.0f}, per-trade Sharpe {sr:.3f}, t {t:.2f}, skew {sk:.2f}, kurtosis {ku:.1f}")
    print(f"48 exit cells: Sharpe mean {mean(srs):.3f}, sd {math.sqrt(var_sr):.3f}")
    print(f"Probabilistic Sharpe (one trial only, no deflation): {psr:.2f}")
    for n in (48, 210, 1000):
        sr0 = expected_max_sr(var_sr, n)
        tbar = N01.inv_cdf(1 - 0.05 / (2 * n))
        print(f"N {n:5}: expected best-of-N Sharpe by luck {sr0:.3f} | DSR {dsr(sr, sk, ku, T, sr0):.2f} | "
              f"Bonferroni t bar {tbar:.2f} (ours {t:.2f})")
    print("Harvey-Liu-Zhu bar: t >= 3.0")
    # trades needed for t = 3 at today's per-trade Sharpe
    print(f"Trades needed for t 3 at this Sharpe: {math.ceil((3 / sr) ** 2) if sr > 0 else 'n/a'} (have {T})")


if __name__ == "__main__":
    main()
