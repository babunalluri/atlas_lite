#!/usr/bin/env python3
"""Train the Vol-buy forecaster (deep_buy_size.py RICH=1, base settings: HistGradientBoosting lr 0.05, 300 iters,
2019-05..2022-12) and export it as JSON trees for atlas_lite/paper_vol_buy.py (no sklearn on the server).
Also writes the R cut-off (90th percentile of SEARCH non-expiry R from the research rows) and parity samples.
Run with ../AI-trader/.venv:  python research/scripts/export_vol_buy_model.py
Out: atlas_lite/vol_buy_model.json"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research/scripts"))
os.environ["RICH"] = "1"
import deep_buy_size as dbs  # noqa: E402
from buy_research_kit import HM, mins  # noqa: E402
from size_vs_implied import features, index_frames  # noqa: E402

FEATURES = ["range_mean_5", "range_mean_15", "range_mean_30", "range_mean_60", "day_range", "abs_move_from_open",
            "abs_gap", "vix", "vix_minus_open", "vix_minus_15min", "minute_of_day", "weekday",
            "prev_range_pct", "prev5_range_pct", "prev_abs_oc_pct", "prev_abs_cc_pct", "vix_overnight_gap",
            "range_so_far_vs_prev5", "minutes_to_1510"]


def main():
    days, vx = index_frames()
    ds = sorted(days)
    prevc = {b: days[a][-1]["c"] for a, b in zip(ds, ds[1:])}
    dstat = dbs.day_stats(days)
    ds_pos = {d: k for k, d in enumerate(ds)}
    X, Y = [], []
    for d in ds:
        if not ("2019-05-01" <= d <= "2022-12-31"):
            continue
        bs = days[d]
        hm_i = {b["t"][11:16]: i for i, b in enumerate(bs)}
        if "15:10" not in hm_i:
            continue
        for T in dbs.TS:
            p = HM[mins(T) - 1]
            if p not in hm_i:
                continue
            i = hm_i[p]
            f = features(bs, i, vx, prevc.get(d))
            rr = dbs.rich(d, ds_pos, ds, dstat, vx, bs, i, T) if f else None
            if f and rr:
                X.append(f + rr + [mins("15:10") - mins(T)]); Y.append(abs(bs[hm_i["15:10"]]["c"] - bs[i]["c"]))
    X, Y = np.array(X), np.array(Y)
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(X, Y)
    trees = []
    for it in m._predictors:
        nodes = it[0].nodes
        trees.append([[float(n["value"]), int(n["feature_idx"]), float(n["num_threshold"]), bool(n["missing_go_to_left"]),
                       int(n["left"]), int(n["right"]), bool(n["is_leaf"])] for n in nodes])
    rows = [r for r in json.load(open(ROOT / "research/scripts/deep_buy_size_rows_rich.json")) if not r["exp"]]
    srch = sorted(r["R"] for r in rows if r["d"] <= "2024-12-31")
    cut = srch[int(len(srch) * 0.9)]
    sample = X[:: max(1, len(X) // 25)][:25]
    out = {"version": "vol_buy_v1 (trained 2019-05..2022-12, NIFTY + VIX 1-min)", "features": FEATURES,
           "baseline": float(np.ravel(m._baseline_prediction)[0]), "trees": trees, "r_cut": cut,
           "parity": [{"x": s.tolist(), "y": float(m.predict(s.reshape(1, -1))[0])} for s in sample]}
    (ROOT / "atlas_lite/vol_buy_model.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"trees {len(trees)}, rows {len(Y):,}, r_cut {cut:.4f}, size {(ROOT / 'atlas_lite/vol_buy_model.json').stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
