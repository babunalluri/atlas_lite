#!/usr/bin/env python3
"""Scout + Risk — cheap paper test: code Risk veto on historical LLM buys.

MY CALL (27 Nov 2026): do NOT wire a dual-LLM / Agno book yet. First ask whether a
hard Risk layer on top of real llm_buyer opens would have beaten the baseline on a
frozen holdout. Scout = the LLM's actual BUY that opened. Risk = code ALLOW/BLOCK.

FROZEN before this run (do not retune on these days)
----------------------------------------------------
Baseline commit context: workspace HEAD at authoring (see git); ledger =
data/oci/paper_llm_buyer.jsonl synced from OCI 27 Nov (closes through 25 Nov).

Risk ALLOW only if ALL hold at open time:
  R1. open_hm in [09:30, 14:30] inclusive
  R2. day-direction: nifty vs day_open ≥ +0.25% and leg=CE, or ≤ −0.25% and leg=PE
      (nifty/day_open from the matching BUY decision inputs; else trade dropped
      from BOTH baseline and filtered for that comparison row — see fair set)
  R3. no open within 10 minutes after a losing close the same day
  R4. at most 2 opens kept per day after R1–R3

Exits stay as recorded (code/LLM exits unchanged). Dropped trades contribute ₹0
(as if Risk BLOCK → never entered).

PASS BAR on HOLDOUT days only (all must hold)
  Holdout: 2026-11-23, 2026-11-25
    (11–20 Nov used earlier for day-direction / pause research → contaminated)
  vs baseline on the same holdout trades:
  1) filtered mean ₹/trade ≥ baseline mean + 150
  2) filtered ahead on more holdout days than behind (tie = fail)
  3) filtered trade count ≤ 0.6 × baseline count
  4) filtered worst day ≥ baseline worst day

Fail → no dual-LLM stub, no Agno, no dashboard card.
Context lines (11–20 Nov) printed but do NOT decide.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "data" / "oci" / "paper_llm_buyer.jsonl"

DIR_PCT = 0.25
LOSS_PAUSE_MIN = 10
FIRST_HM, LAST_HM = "09:30", "14:30"
MAX_KEEP = 2
MIN_EDGE_PER_TRADE = 150.0
MAX_COUNT_RATIO = 0.6

HOLDOUT = {"2026-11-23", "2026-11-25"}
# days with LLM paper closes in the synced ledger (9 Nov = GPT live; still listed)
CONTEXT = {
    "2026-11-11", "2026-11-12", "2026-11-13", "2026-11-16", "2026-11-17",
    "2026-11-18", "2026-11-19", "2026-11-20",
}


def load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def hm_of(ts: str) -> str:
    # 2026-11-09T11:39:04… → 11:39
    if "T" in ts:
        return ts.split("T", 1)[1][:5]
    return ts[11:16]


def minutes(hm: str) -> int:
    return int(hm[:2]) * 60 + int(hm[3:5])


def pair_trades(rows: list[dict]) -> list[dict]:
    """open→close; attach nearest prior same-day BUY_* decision inputs."""
    buys: list[dict] = []
    for ev in rows:
        if ev.get("event") == "decision" and ev.get("action") in ("BUY_CE", "BUY_PE") and ev.get("valid"):
            buys.append(ev)

    out: list[dict] = []
    pending = None
    for ev in rows:
        if ev.get("event") == "open":
            pending = ev
        elif ev.get("event") == "close" and pending is not None:
            day = str(ev.get("day") or pending.get("day") or "")[:10]
            open_ts = str(pending.get("ts") or "")
            open_hm = hm_of(open_ts) if open_ts else ""
            leg = (pending.get("leg") or ev.get("leg") or "").lower()
            # nearest BUY decision same day / matching side, at or before open
            want = "BUY_CE" if leg == "ce" else "BUY_PE" if leg == "pe" else None
            inp = {}
            for b in reversed(buys):
                if str(b.get("day") or "")[:10] != day:
                    continue
                if want and b.get("action") != want:
                    continue
                bts = str(b.get("ts") or "")
                if bts and open_ts and bts > open_ts:
                    continue
                inp = b.get("inputs") or {}
                break
            nifty = inp.get("nifty")
            day_open = inp.get("day_open")
            vs = None
            if nifty is not None and day_open not in (None, 0, 0.0):
                vs = (float(nifty) / float(day_open) - 1.0) * 100.0
            out.append({
                "day": day,
                "open_hm": open_hm,
                "close_hm": hm_of(str(ev.get("ts") or "")) if ev.get("ts") else "",
                "leg": leg,
                "pnl": float(ev.get("pnl") or 0.0),
                "nifty_vs_open_pct": vs,
                "reason": ev.get("reason"),
            })
            pending = None
    return out


def risk_allow(t: dict, *, losses_paused_until: int | None, kept_today: int) -> tuple[bool, str]:
    hm = t["open_hm"]
    if not hm or hm < FIRST_HM or hm > LAST_HM:
        return False, "hours"
    vs = t["nifty_vs_open_pct"]
    if vs is None:
        return False, "no_vs_open"
    leg = t["leg"]
    if vs >= DIR_PCT and leg != "ce":
        return False, "day_direction"
    if vs <= -DIR_PCT and leg != "pe":
        return False, "day_direction"
    if abs(vs) < DIR_PCT:
        return False, "day_direction_flat"
    if losses_paused_until is not None and minutes(hm) < losses_paused_until:
        return False, "loss_pause"
    if kept_today >= MAX_KEEP:
        return False, "max_entries"
    return True, "allow"


def apply_risk(day_trades: list[dict]) -> tuple[list[dict], dict[str, int]]:
    kept: list[dict] = []
    why: dict[str, int] = defaultdict(int)
    pause_until: int | None = None
    for t in day_trades:
        ok, reason = risk_allow(t, losses_paused_until=pause_until, kept_today=len(kept))
        why[reason] += 1
        if ok:
            kept.append(t)
        # pause clock advances on every *baseline* losing close (what Risk would have seen
        # if prior losers still happened). Conservative: use baseline sequence times.
        if t["pnl"] < 0 and t["close_hm"]:
            pause_until = minutes(t["close_hm"]) + LOSS_PAUSE_MIN
    return kept, dict(why)


def score(trades: list[dict]) -> dict:
    if not trades:
        return {"n": 0, "total": 0.0, "mean": 0.0, "worst_day": 0.0, "by_day": {}}
    by: dict[str, float] = defaultdict(float)
    for t in trades:
        by[t["day"]] += t["pnl"]
    xs = [t["pnl"] for t in trades]
    return {
        "n": len(xs),
        "total": round(sum(xs), 2),
        "mean": round(sum(xs) / len(xs), 2),
        "worst_day": round(min(by.values()), 2),
        "by_day": dict(sorted((d, round(v, 2)) for d, v in by.items())),
    }


def evaluate(name: str, baseline: list[dict], filtered: list[dict]) -> dict:
    b, f = score(baseline), score(filtered)
    days = sorted(set(b["by_day"]) | set(f["by_day"]))
    ahead = behind = 0
    for d in days:
        bv, fv = b["by_day"].get(d, 0.0), f["by_day"].get(d, 0.0)
        if fv > bv:
            ahead += 1
        elif fv < bv:
            behind += 1
    mean_ok = f["mean"] >= b["mean"] + MIN_EDGE_PER_TRADE if f["n"] and b["n"] else False
    # if filtered has 0 trades, mean edge undefined → fail
    if f["n"] == 0:
        mean_ok = False
    count_ok = f["n"] <= MAX_COUNT_RATIO * b["n"] if b["n"] else False
    tail_ok = f["worst_day"] >= b["worst_day"]
    days_ok = ahead > behind
    passed = mean_ok and count_ok and tail_ok and days_ok
    return {
        "set": name,
        "baseline": b,
        "filtered": f,
        "ahead_days": ahead,
        "behind_days": behind,
        "checks": {
            "mean_plus_150": mean_ok,
            "count_le_0.6": count_ok,
            "worst_day": tail_ok,
            "more_days_ahead": days_ok,
        },
        "PASS": passed,
    }


def main() -> None:
    rows = load(LEDGER)
    trades = pair_trades(rows)
    # fair set: only trades where we could evaluate R2
    fair = [t for t in trades if t["nifty_vs_open_pct"] is not None]
    missing = len(trades) - len(fair)

    def run(days: set[str], label: str) -> dict:
        base = [t for t in fair if t["day"] in days]
        # apply risk per day in order
        filt: list[dict] = []
        reasons: dict[str, int] = defaultdict(int)
        by_day: dict[str, list[dict]] = defaultdict(list)
        for t in base:
            by_day[t["day"]].append(t)
        for d in sorted(by_day):
            kept, why = apply_risk(by_day[d])
            filt.extend(kept)
            for k, v in why.items():
                reasons[k] += v
        ev = evaluate(label, base, filt)
        ev["risk_reasons"] = dict(sorted(reasons.items(), key=lambda kv: -kv[1]))
        return ev

    holdout = run(HOLDOUT, "HOLDOUT")
    context = run(CONTEXT, "CONTEXT_11_20")
    all_paper = run(HOLDOUT | CONTEXT | {"2026-11-09"}, "ALL_IN_LEDGER")

    print("=== scout_risk code veto (Scout=LLM opens, Risk=code) ===")
    print(f"ledger: {LEDGER}  fair_trades={len(fair)} (dropped_no_vs_open={missing})")
    print(f"Risk: hours {FIRST_HM}-{LAST_HM}, |vs_open|≥{DIR_PCT}%, side match, "
          f"loss_pause {LOSS_PAUSE_MIN}m, max {MAX_KEEP}/day")
    print(f"PASS bar on {sorted(HOLDOUT)} only\n")

    for ev in (holdout, context, all_paper):
        b, f = ev["baseline"], ev["filtered"]
        print(f"-- {ev['set']} PASS={ev['PASS']} checks={ev['checks']}")
        print(f"   baseline n={b['n']} total₹={b['total']} mean₹={b['mean']} worstDay₹={b['worst_day']} by_day={b['by_day']}")
        print(f"   filtered n={f['n']} total₹={f['total']} mean₹={f['mean']} worstDay₹={f['worst_day']} by_day={f['by_day']}")
        print(f"   ahead/behind days={ev['ahead_days']}/{ev['behind_days']}  blocks={ev['risk_reasons']}")

    print()
    if holdout["PASS"]:
        print("HOLDOUT PASS → optional next: dual-LLM paper stub (still no live).")
    else:
        print("HOLDOUT FAIL → do not build Agno/dual-LLM scout_risk book.")


if __name__ == "__main__":
    main()
