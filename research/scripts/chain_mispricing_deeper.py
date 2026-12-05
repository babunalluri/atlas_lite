"""Deeper research on chain-mispricing (30 Nov follow-up).

1) Live paper ledger (data/paper_chain_scalp.jsonl) — threshold / drift / charges cuts.
2) Depth-tape replay (~47 days) — threshold × delay × hold, buy cheap + sell rich,
   control, after Kite charges, lots needed to break even.

Bar set before running: retail edge needs mean pts after ask→bid and ~1 pt charges
clearly positive at delay ≥ 0.25 s (Kite is ~0.8 s behind). Instant-only does not count.
"""

from __future__ import annotations

import gzip
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atlas_lite.kite_charges import kite_nfo_charges  # noqa: E402
from atlas_lite.paper_chain_scalp import chain_deviations  # noqa: E402

LEDGER = ROOT / "data" / "paper_chain_scalp.jsonl"
REC = ROOT / "data" / "recordings"
LOT = 65
VARS = ("instant", "+0.25s", "+0.5s", "+1s")
NIFTY_LEGS = ("-1CE", "-1PE", "+0CE", "+0PE", "+1CE", "+1PE")


def _open(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open("r")


def ledger_report() -> None:
    rows = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]
    print("=" * 72)
    print(f"LIVE LEDGER  n={len(rows)}  {rows[0]['ts'][:19]} → {rows[-1]['ts'][:19]}")
    print("=" * 72)

    def cut(label, rs):
        if not rs:
            print(f"  {label}: n=0")
            return
        for v in VARS:
            pts = [r[v]["exit"] - r[v]["entry"] for r in rs]
            pnl = [r[v]["pnl"] for r in rs]
            ch = sum(r[v]["charges"] for r in rs)
            wins = sum(1 for p in pts if p > 0)
            print(
                f"  {label:18s} {v:7s} n={len(rs):3d}  pts mean={statistics.mean(pts):+.3f} "
                f"med={statistics.median(pts):+.2f}  win={wins}/{len(rs)}  "
                f"₹={sum(pnl):+.0f}  charges={ch:.0f}"
            )

    cut("all ≥1.5", rows)
    for thr in (1.5, 2.0, 2.5, 3.0, 4.0):
        cut(f"|dev|≥{thr}", [r for r in rows if abs(r["dev"]) >= thr])

    # entry drift = how much ask moved before delayed fill
    print("\nEntry ask drift vs instant (positive = worse for buyer):")
    for v in ("+0.25s", "+0.5s", "+1s"):
        d = [r[v]["entry"] - r["instant"]["entry"] for r in rows]
        same = sum(1 for x in d if x == 0)
        print(
            f"  {v}: mean={statistics.mean(d):+.3f} med={statistics.median(d):+.2f} "
            f"same_ask={same}/{len(rows)}"
        )

    # break-even charges: pts * lot must beat ~₹66
    print("\nAfter-charge pts equivalent (₹ pnl / lot):")
    for v in VARS:
        eq = [r[v]["pnl"] / LOT for r in rows]
        print(f"  {v}: mean={statistics.mean(eq):+.3f}  (need >0 for edge)")

    # how many lots for instant mean pts to clear charges (approx ₹66 / mean_pts)
    pts_i = statistics.mean(r["instant"]["exit"] - r["instant"]["entry"] for r in rows)
    ch_i = statistics.mean(r["instant"]["charges"] for r in rows)
    print(f"\nInstant mean gross {pts_i:+.3f} pts; mean charges ₹{ch_i:.1f}/lot")
    if pts_i > 0:
        # charges grow slowly with premium; rough: need pts*lot > charges
        need = ch_i / pts_i
        print(f"  Rough lots to clear charges at this mean: {need:.0f} (ignores adverse size)")
    print()


def _second_buckets(path: Path):
    """Yield (sec, {leg: (bid, ask)}) for NIFTY ATM±1 with valid markets."""
    # Prefer exchange second when present; else wall-clock ms.
    cur_sec = None
    bucket: dict[str, tuple[float, float]] = {}
    with _open(path) as fh:
        for line in fh:
            o = json.loads(line)
            if o.get("index") != "nifty":
                continue
            leg = o.get("leg")
            if leg not in NIFTY_LEGS:
                continue
            bid, ask = o.get("bid"), o.get("ask")
            if not bid or not ask or ask <= bid:
                continue
            sec = int(o["exch_ts"]) if o.get("exch_ts") else int(o["ts_ms"] // 1000)
            if cur_sec is None:
                cur_sec = sec
            if sec != cur_sec:
                if len(bucket) == 6:
                    yield cur_sec, bucket
                bucket = {}
                cur_sec = sec
            bucket[leg] = (float(bid), float(ask))
    if cur_sec is not None and len(bucket) == 6:
        yield cur_sec, bucket


def _leg_key(leg: str) -> tuple[int, str]:
    # map -1/0/+1 + CE/PE → synthetic strike rank for chain_deviations
    # Use ranks 0,1,2 so forward math is consistent (K is ordinal).
    off = {"-1": 0, "+0": 1, "+1": 2}[leg[:2]]
    return off, leg[2:]


def _deviations(bucket: dict[str, tuple[float, float]]) -> dict[str, float]:
    legs = {_leg_key(leg): ba for leg, ba in bucket.items()}
    # Need real strikes for forward? chain_deviations uses K + C - P; ordinal K works
    # as long as spacing is uniform — use 0,1,2 as ranks (unit = 1 strike step).
    # Better: recover relative using mid. Original used actual K. Use ranks * 50
    # so CE-PE scale matches points (50-pt NIFTY strikes).
    legs2 = {}
    for (off, side), (b, a) in legs.items():
        legs2[(off * 50, side)] = (b, a)
    d = chain_deviations(legs2)
    out = {}
    for (k, side), val in d.items():
        off = {0: "-1", 50: "+0", 100: "+1"}[k]
        out[off + side] = val
    return out


def replay() -> None:
    files = sorted(REC.glob("depth-*.jsonl*"))
    # Prefer one file per day (gz over plain if both)
    by_day: dict[str, Path] = {}
    for p in files:
        day = p.name.replace("depth-", "")[:10]
        if day not in by_day or p.suffix == ".gz":
            by_day[day] = p
    paths = [by_day[d] for d in sorted(by_day)]
    print("=" * 72)
    print(f"DEPTH REPLAY  days={len(paths)}")
    print("=" * 72)

    # Collect signals: list of dicts with path of (bid,ask) by absolute sec offset 0..35
    # Too heavy to store all paths — stream per day into accumulators.
    thresholds = (1.0, 1.5, 2.0, 2.5, 3.0)
    delays = (0.0, 0.25, 0.5, 1.0, 2.0)
    holds = (5, 10, 30)
    # stats[side][thr][delay][hold] -> list of pts (exit_bid - entry_ask)
    stats: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    control: dict = defaultdict(list)  # delay -> pts at hold 5, random leg each full second
    n_secs = 0
    n_sig = 0

    for pi, path in enumerate(paths):
        series: list[tuple[int, dict[str, tuple[float, float]]]] = list(_second_buckets(path))
        if len(series) < 40:
            continue
        # index by sec for lookup
        by_sec = {s: b for s, b in series}
        secs = [s for s, _ in series]
        for i, (sec, bucket) in enumerate(series):
            n_secs += 1
            # window 09:20–15:10 roughly via wall — exch_ts is epoch; skip thin
            try:
                devs = _deviations(bucket)
            except Exception:
                continue
            if len(devs) < 6:
                continue

            # control: pick a fixed leg rotation
            leg_c = NIFTY_LEGS[i % 6]
            b0, a0 = bucket[leg_c]
            for delay in (0.0, 1.0):
                # approx delay by whole seconds (0 or 1)
                dsec = sec + int(round(delay))
                if dsec not in by_sec or leg_c not in by_sec[dsec]:
                    continue
                be = by_sec[dsec][leg_c][1]
                xsec = dsec + 5
                if xsec not in by_sec or leg_c not in by_sec[xsec]:
                    continue
                xb = by_sec[xsec][leg_c][0]
                control[delay].append(xb - be)

            for leg, d in devs.items():
                # buy cheap
                if d <= -1.0:
                    n_sig += 1
                    for thr in thresholds:
                        if d > -thr:
                            continue
                        for delay in delays:
                            dsec = sec + int(delay)  # 0.25/0.5 collapse to 0 or 1 via int?
                            # Use fractional: look up floor(sec+delay) and next if needed
                            # Depth is 1 Hz buckets — for 0.25/0.5 use same second ask (optimistic)
                            # and for honest sub-second mark as same-sec; also report +1/+2.
                            if delay == 0.0:
                                dsec = sec
                            elif delay <= 0.5:
                                dsec = sec  # optimistic same-second (live book saw often same ask)
                            else:
                                dsec = sec + int(round(delay))
                            if dsec not in by_sec or leg not in by_sec[dsec]:
                                continue
                            entry = by_sec[dsec][leg][1]
                            for hold in holds:
                                xsec = dsec + hold
                                if xsec not in by_sec or leg not in by_sec[xsec]:
                                    continue
                                exit_b = by_sec[xsec][leg][0]
                                stats["buy"][thr][delay][hold].append(exit_b - entry)
                # sell rich
                if d >= 1.0:
                    for thr in thresholds:
                        if d < thr:
                            continue
                        for delay in (0.0, 1.0, 2.0):
                            dsec = sec if delay < 1 else sec + int(round(delay))
                            if dsec not in by_sec or leg not in by_sec[dsec]:
                                continue
                            entry = by_sec[dsec][leg][0]  # sell at bid
                            for hold in (5,):
                                xsec = dsec + hold
                                if xsec not in by_sec or leg not in by_sec[xsec]:
                                    continue
                                exit_a = by_sec[xsec][leg][1]  # buy back ask
                                stats["sell"][thr][delay][hold].append(entry - exit_a)

        if (pi + 1) % 10 == 0:
            print(f"  … {pi+1}/{len(paths)} days  secs={n_secs} buy_sigs~{n_sig}")

    print(f"\nSeconds with full ATM±1 chain: {n_secs}")
    print("\nBUY cheap (exit bid − entry ask), pts/unit:")
    print(f"{'thr':>5} {'delay':>6} {'hold':>4} {'n':>8} {'mean':>8} {'med':>8} {'win%':>6} {'₹/lot':>8}")
    for thr in thresholds:
        for delay in delays:
            for hold in holds:
                xs = stats["buy"][thr][delay][hold]
                if len(xs) < 50:
                    continue
                # sample if huge
                if len(xs) > 200_000:
                    xs = xs[:: max(1, len(xs) // 100_000)]
                m = statistics.mean(xs)
                md = statistics.median(xs)
                w = 100 * sum(1 for x in xs if x > 0) / len(xs)
                # net ₹ at 1 lot, mid premium ~100 for charge estimate
                # use representative: entry~100
                nets = []
                for x in xs[:: max(1, len(xs) // 5000)]:
                    entry, exit_ = 100.0, 100.0 + x
                    pnl, _ = _pnl(entry, exit_, LOT)
                    nets.append(pnl)
                net = statistics.mean(nets) if nets else float("nan")
                print(f"{thr:5.1f} {delay:6.2f} {hold:4d} {len(xs):8d} {m:+8.3f} {md:+8.3f} {w:5.1f}% {net:+8.1f}")

    print("\nSELL rich (entry bid − exit ask), pts/unit @ hold 5:")
    for thr in thresholds:
        for delay in (0.0, 1.0, 2.0):
            xs = stats["sell"][thr][delay][5]
            if len(xs) < 50:
                continue
            m = statistics.mean(xs)
            w = 100 * sum(1 for x in xs if x > 0) / len(xs)
            print(f"  thr≥{thr} delay={delay} n={len(xs)} mean={m:+.3f} win={w:.0f}%")

    print("\nCONTROL (random ATM±1 leg, hold 5):")
    for delay, xs in sorted(control.items()):
        if len(xs) < 50:
            continue
        print(
            f"  delay={delay} n={len(xs)} mean={statistics.mean(xs):+.3f} "
            f"med={statistics.median(xs):+.3f} win={100*sum(1 for x in xs if x>0)/len(xs):.0f}%"
        )

    # Lots to break even at best instant cell
    print("\nLots to clear ~₹66 charges (buy, thr≥1.5, delay0, hold5):")
    xs = stats["buy"][1.5][0.0][5]
    if xs:
        m = statistics.mean(xs)
        print(f"  mean gross {m:+.3f} pts → need lot size ≳ {66/m:.0f} if charges≈₹66 and m>0" if m > 0 else f"  mean {m:+.3f}: never clears charges")


def _pnl(entry: float, exit_: float, qty: int) -> tuple[float, float]:
    ch = kite_nfo_charges([(entry, qty, "buy"), (exit_, qty, "sell")]).get("total", 0.0)
    return round((exit_ - entry) * qty - ch, 2), round(ch, 2)


if __name__ == "__main__":
    if LEDGER.exists():
        ledger_report()
    else:
        print("No live ledger at", LEDGER)
    replay()
