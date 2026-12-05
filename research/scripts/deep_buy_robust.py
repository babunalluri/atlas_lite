"""Robustness of the size-model straddle buy: model settings x cut-off; exits hold-to-15:10 and +50% / -25%.
Run with ../AI-trader/.venv. Retrains the RICH forecaster with other settings (2019-22 only), rebuilds R for every slot."""
import json, math, os, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
ROOT = Path("/Users/babunalluri/MyWork/atlas_lite"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research/scripts"))
os.environ["RICH"] = "1"
import deep_buy_size as dbs
from buy_research_kit import HM, load, mins, stats
from size_vs_implied import features, index_frames
from deep_buy_exits import run
days, vx = index_frames(); ds = sorted(days); prevc = {b: days[a][-1]["c"] for a, b in zip(ds, ds[1:])}
dstat = dbs.day_stats(days); ds_pos = {d: k for k, d in enumerate(ds)}
def feat(d, bs, i, T):
    f = features(bs, i, vx, prevc.get(d))
    if f is None: return None
    rr = dbs.rich(d, ds_pos, ds, dstat, vx, bs, i, T)
    return None if rr is None else f + rr + [mins("15:10") - mins(T)]
X, Y = [], []
for d in ds:
    if not ("2019-05-01" <= d <= "2022-12-31"): continue
    bs = days[d]; hm_i = {b["t"][11:16]: i for i, b in enumerate(bs)}
    if "15:10" not in hm_i: continue
    for T in dbs.TS:
        p = HM[mins(T) - 1]
        if p in hm_i:
            f = feat(d, bs, hm_i[p], T)
            if f: X.append(f); Y.append(abs(bs[hm_i["15:10"]]["c"] - bs[hm_i[p]]["c"]))
X, Y = np.array(X), np.array(Y)
base = {(r["d"], r["T"]): r for r in json.load(open(ROOT / "research/scripts/deep_buy_size_rows_rich.json")) if not r["exp"]}
od = load()
cache = {}
for name, kw in (("lr.05 it300", dict(max_iter=300, learning_rate=0.05)), ("lr.03 it500", dict(max_iter=500, learning_rate=0.03)),
                 ("lr.1 it150", dict(max_iter=150, learning_rate=0.1)), ("depth4 it300", dict(max_iter=300, learning_rate=0.05, max_depth=4)),
                 ("seed7 subsample", dict(max_iter=300, learning_rate=0.05, random_state=7, max_features=0.7))):
    m = HistGradientBoostingRegressor(random_state=kw.pop("random_state", 0), **kw).fit(X, Y)
    rows = []
    for (d, T), r in base.items():
        bs = days[d]; hm_i = {b["t"][11:16]: i for i, b in enumerate(bs)}
        f = feat(d, bs, hm_i[HM[mins(T) - 1]], T)
        if f: rows.append({**r, "R2": float(m.predict(np.array([f]))[0]) / r["implied"]})
    srch = sorted(x["R2"] for x in rows if x["d"] <= "2024-12-31")
    line = f"{name:16}"
    for q in (0.9, 0.85, 0.8):
        cut = srch[int(len(srch) * q)]
        first = {}
        for x in sorted(rows, key=lambda x: (x["d"], x["T"])):
            if x["R2"] >= cut and x["d"] not in first: first[x["d"]] = x
        out = {}
        for d, x in first.items():
            key = (d, x["T"])
            if key not in cache:
                K = round(od[d]["idx"][HM[mins(x["T"]) - 1]][3] / 50) * 50
                cache[key] = (x["STRADDLE"], run(od[d], K, x["T"], 0.5, 0.25, False, None))
            out[d] = cache[key]
        h1 = [v[0] for d, v in out.items() if d <= "2024-12-31"]; h2 = [v[0] for d, v in out.items() if d >= "2025"]
        e1 = [v[1] for d, v in out.items() if d <= "2024-12-31" and v[1] is not None]; e2 = [v[1] for d, v in out.items() if d >= "2025" and v[1] is not None]
        line += f" | top{100 - int(q * 100)}% hold {stats(h1)[0]:+5,.0f}/{stats(h2)[0]:+5,.0f} T50S25 {stats(e1)[0]:+5,.0f}/{stats(e2)[0]:+5,.0f} (n {len(h1)}/{len(h2)})"
    print(line, flush=True)
