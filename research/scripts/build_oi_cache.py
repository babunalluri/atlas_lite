"""OI table for the direction-from-OI study: per trading day (nearest weekly expiry), per (strike, type): open interest
at 09:20 and every 15 min from 09:30 to 15:15 (last print at or before), strikes within 1,500 pts of the day's open.
Run with the pyarrow venv. Output data/hf_options/_nifty_oi_15m.pkl."""
import glob, pickle
from collections import defaultdict
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
H = "/Users/babunalluri/MyWork/atlas_lite/data/hf_options/"
ohlc = pickle.load(open(H + "_nifty_index_ohlc.pkl", "rb"))
SLOTS = [9 * 60 + 20] + list(range(9 * 60 + 30, 15 * 60 + 16, 15))
files = sorted(glob.glob(H + "options_NIFTY_*.parquet"))
exps = [f.rsplit("_", 1)[1][:10] for f in files]
out = {}
for f, e in zip(files, exps):
    prev = max([x for x in exps if x < e], default="0000")
    t = pq.read_table(f, columns=["timestamp", "open_interest", "strike", "option_type", "trading_day"])
    td = t.column("trading_day")
    t = t.filter(pc.and_(pc.greater(td, prev), pc.less_equal(td, e)))
    ns = pc.cast(pc.cast(t.column("timestamp"), pa.timestamp("ns", tz="UTC")), pa.int64())
    mm = pc.add(pc.divide(ns, 60_000_000_000), 330).to_pylist()
    c = t.to_pydict()
    by = defaultdict(lambda: defaultdict(dict))
    for d, m, k, ot, oi in zip(c["trading_day"], mm, c["strike"], c["option_type"], c["open_interest"]):
        if d not in ohlc or oi is None:
            continue
        o = ohlc[d][0][1]
        if abs(k - o) > 1500:
            continue
        by[d][(int(k), ot)][m % 1440] = oi
    for d, legs in by.items():
        rec = {}
        for key, series in legs.items():
            ms = sorted(series)
            vals, j, last = [], 0, None
            for s in SLOTS:
                while j < len(ms) and ms[j] <= s:
                    last = series[ms[j]]; j += 1
                vals.append(last)
            rec[key] = vals
        out[d] = rec
    print(e, len(by), flush=True)
pickle.dump({"slots": SLOTS, "days": out}, open(H + "_nifty_oi_15m.pkl", "wb"))
print("days", len(out))
