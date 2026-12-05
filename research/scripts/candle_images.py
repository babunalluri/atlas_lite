#!/usr/bin/env python3
"""Candle-IMAGE pilot (operator 4 Dec 2026: "... and even images"). Run with ../AI-trader/.venv.

FROZEN before running. Jiang-Kelly-Xiu style chart images: the last 20 one-minute NIFTY candles of the same day, each
3 px wide (open tick left, high-low bar middle, close tick right), 64 px tall scaled to the window's high-low, plus a
bottom 12-px strip with India VIX closes (scaled to its window). Image 60 x 76, black / white. Samples every 3 minutes
from 09:35 to 15:10. Label: NIFTY up over the next 15 minutes (same day). TRAIN 2019-05..2022-12, VAL 2023-24 (early
stop on VAL AUC, max 6 epochs), TEST 2025-26 once. CNN: 3 blocks (conv 5x3 -> BN -> LeakyReLU -> maxpool 2x1), 32/64/128
channels, dropout 0.5, linear. Score: TEST AUC; average 15-min NIFTY points in the top / bottom 10% of predictions.
Kill rule: AUC < 0.55.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
W, HP, HV = 20, 64, 12
TRAIN, VAL, TEST = ("2019-05-01", "2022-12-31"), ("2023-01-01", "2024-12-31"), ("2025-01-01", "2026-12-31")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)


def build():
    nb = [b for b in json.load(open(ROOT / "data/kite_history/nifty_1m_long.json"))["bars"] if "09:15" <= b["t"][11:16] <= "15:29"]
    vx = {b["t"]: b["c"] for b in json.load(open(ROOT / "data/kite_history/vix_1m_long.json"))["bars"]}
    days: dict[str, list] = {}
    for b in nb:
        days.setdefault(b["t"][:10], []).append(b)
    X, y, mv, dd = [], [], [], []
    for d, bs in days.items():
        hms = [b["t"][11:16] for b in bs]
        for i in range(W, len(bs) - 15):
            if not ("09:35" <= hms[i - 1] <= "15:10") or (int(hms[i - 1][3:]) % 3):
                continue
            win = bs[i - W: i]
            hi, lo = max(b["h"] for b in win), min(b["l"] for b in win)
            if hi <= lo:
                continue
            img = np.zeros((HP + HV, 3 * W), dtype=np.uint8)
            sc = lambda p: HP - 1 - int(round((p - lo) / (hi - lo) * (HP - 1)))  # noqa: E731
            for j, b in enumerate(win):
                x = 3 * j
                img[sc(b["h"]): sc(b["l"]) + 1, x + 1] = 255
                img[sc(b["o"]), x] = 255
                img[sc(b["c"]), x + 2] = 255
            vs = [vx.get(b["t"]) for b in win]
            if all(v is not None for v in vs) and max(vs) > min(vs):
                for j, v in enumerate(vs):
                    img[HP + HV - 1 - int(round((v - min(vs)) / (max(vs) - min(vs)) * (HV - 1))), 3 * j: 3 * j + 3] = 255
            fwd = bs[i - 1 + 15]["c"] - bs[i - 1]["c"]
            if fwd == 0:
                continue
            X.append(img); y.append(fwd > 0); mv.append(fwd); dd.append(d)
    return np.stack(X), np.array(y), np.array(mv), np.array(dd)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, (5, 3), padding=(2, 1)), nn.BatchNorm2d(o), nn.LeakyReLU(0.01), nn.MaxPool2d((2, 1)))
        self.f = nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 128))
        self.out = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(128 * ((HP + HV) // 8) * 3 * W, 1))

    def forward(self, x):
        return self.out(self.f(x)).squeeze(1)


def main():
    t0 = time.time()
    X, y, mv, dd = build()
    print(f"images {len(X):,} built in {time.time() - t0:.0f}s", flush=True)
    sel = {k: (dd >= a) & (dd <= b) for k, (a, b) in (("tr", TRAIN), ("va", VAL), ("te", TEST))}
    model = CNN().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    lossf = nn.BCEWithLogitsLoss()

    def pred(mask):
        model.eval(); out = []
        idx = np.where(mask)[0]
        with torch.no_grad():
            for s in range(0, len(idx), 2048):
                xb = torch.tensor(X[idx[s: s + 2048]], dtype=torch.float32).unsqueeze(1).div(255).to(DEV)
                out.append(torch.sigmoid(model(xb)).cpu().numpy())
        return np.concatenate(out)

    best, best_state = 0, None
    tri = np.where(sel["tr"])[0]
    for ep in range(6):
        model.train()
        perm = np.random.permutation(tri)
        for s in range(0, len(perm), 256):
            b = perm[s: s + 256]
            xb = torch.tensor(X[b], dtype=torch.float32).unsqueeze(1).div(255).to(DEV)
            yb = torch.tensor(y[b], dtype=torch.float32).to(DEV)
            loss = lossf(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        auc_v = roc_auc_score(y[sel["va"]], pred(sel["va"]))
        print(f"epoch {ep + 1}: VAL AUC {auc_v:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if auc_v > best:
            best, best_state = auc_v, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    pt = pred(sel["te"])
    yt, mt = y[sel["te"]], mv[sel["te"]]
    auc = roc_auc_score(yt, pt)
    hi, lo = pt >= np.quantile(pt, 0.9), pt <= np.quantile(pt, 0.1)
    print(f"\nTEST AUC {auc:.4f} (best VAL {best:.4f}); top 10% avg 15-min move {mt[hi].mean():+.2f} pts, "
          f"bottom 10% (short) {-mt[lo].mean():+.2f} pts; costs ~10 pts for an option buy")
    print(f"verdict: {'go to P&L test' if auc >= 0.55 else 'KILL (AUC < 0.55)'}; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
