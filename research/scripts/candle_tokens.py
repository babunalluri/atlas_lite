#!/usr/bin/env python3
"""Candle-type language model pilot (operator 4 Dec 2026: "divide the 1 min candles into specific types ... a model which
learns from these types ... and gives the next best possible type"). Run with ../AI-trader/.venv (torch + sklearn).

FROZEN before running.
Data: NIFTY 1-min (data/kite_history/nifty_1m_long.json, 2019-04 .. 2026-11) + India VIX 1-min (vix_1m_long.json).
Index candles have no volume. Splits: TRAIN 2019-05..2022-12, VAL 2023-01..2024-12, TEST 2025-01..2026-11 (one look).
Candle features (ATR = mean range of the previous 20 candles): body, upper wick, lower wick, range (all / ATR), gap from
the previous close / ATR, VIX change over the candle (pts); clipped at +-6, standardised on TRAIN. Types: k-means K=64
fitted on TRAIN. Side inputs: 15-min time bucket (25), position in the day's range so far (5 bins).
Model: causal transformer, context 64, d 128, 4 layers, 4 heads, next-type cross-entropy, 3 epochs, AdamW 3e-4.
Scores on TEST (each vs a baseline):
  A next-type cross-entropy vs unigram and vs bigram (type -> next type counts from TRAIN, add-1 smoothing).
  B next-candle direction: AUC of the expected next body (sum p(type) x the type's mean TRAIN body) vs next body sign.
  C next-candle size: correlation of the expected next range with the actual next range; baseline = ATR persistence.
  D 15-min direction: logistic probe on the model's last hidden state (fitted on VAL), AUC on TEST for
    sign(close[i+15] - close[i]); baseline = logistic on the last 15 one-minute returns (fitted on VAL).
Kill rule: D's AUC < 0.55 -> no P&L test.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path("/Users/babunalluri/MyWork/atlas_lite")
OUT = ROOT / "research/scripts"
K, CTX, D, LAYERS, HEADS, EPOCHS = 64, 64, 128, 4, 4, 3
TRAIN, VAL, TEST = ("2019-05-01", "2022-12-31"), ("2023-01-01", "2024-12-31"), ("2025-01-01", "2026-12-31")
torch.manual_seed(0)
np.random.seed(0)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def build():
    nb = json.load(open(ROOT / "data/kite_history/nifty_1m_long.json"))["bars"]
    vx = {b["t"]: b for b in json.load(open(ROOT / "data/kite_history/vix_1m_long.json"))["bars"]}
    nb = [b for b in nb if "09:15" <= b["t"][11:16] <= "15:29"]
    n = len(nb)
    o = np.array([b["o"] for b in nb]); h = np.array([b["h"] for b in nb])
    lo = np.array([b["l"] for b in nb]); c = np.array([b["c"] for b in nb])
    day = np.array([b["t"][:10] for b in nb]); hm = [b["t"][11:16] for b in nb]
    vchg = np.array([(vx[b["t"]]["c"] - vx[b["t"]]["o"]) if b["t"] in vx else 0.0 for b in nb])
    rng = h - lo
    atr = np.convolve(rng, np.ones(20) / 20, mode="full")[:n]
    atr = np.concatenate([[rng[0]], atr[:-1]])  # previous 20 candles (approx at the start)
    atr = np.maximum(atr, 0.5)
    prevc = np.concatenate([[o[0]], c[:-1]])
    feats = np.stack([(c - o) / atr, (h - np.maximum(o, c)) / atr, (np.minimum(o, c) - lo) / atr, rng / atr,
                      (o - prevc) / atr, vchg], 1)
    feats = np.clip(feats, -6, 6)
    tb = np.array([min(24, ((int(x[:2]) * 60 + int(x[3:])) - 555) // 15) for x in hm])
    pos = np.zeros(n, dtype=np.int64)
    dh = dl = None
    for i in range(n):
        if i == 0 or day[i] != day[i - 1]:
            dh, dl = h[i], lo[i]
        else:
            dh, dl = max(dh, h[i]), min(dl, lo[i])
        pos[i] = min(4, int(5 * (c[i] - dl) / (dh - dl))) if dh > dl else 2
    return dict(c=c, day=day, feats=feats, tb=tb, pos=pos, rng=rng, atr=atr)


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(K, D); self.tbe = nn.Embedding(25, D); self.pe = nn.Embedding(5, D)
        self.posemb = nn.Parameter(torch.zeros(CTX, D))
        layer = nn.TransformerEncoderLayer(D, HEADS, 4 * D, dropout=0.1, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, LAYERS)
        self.ln = nn.LayerNorm(D); self.head = nn.Linear(D, K)
        self.register_buffer("mask", torch.triu(torch.full((CTX, CTX), float("-inf")), 1))

    def forward(self, t, tb, p):
        x = self.tok(t) + self.tbe(tb) + self.pe(p) + self.posemb[: t.shape[1]]
        hdn = self.ln(self.tr(x, mask=self.mask[: t.shape[1], : t.shape[1]], is_causal=True))
        return self.head(hdn), hdn


def idx_range(day, a, b):
    sel = np.where((day >= a) & (day <= b))[0]
    return sel[sel >= CTX]


def batches(tokens, tb, pos, ends, bs, shuffle):
    ends = np.random.permutation(ends) if shuffle else ends
    for s in range(0, len(ends), bs):
        e = ends[s: s + bs]
        ix = e[:, None] + np.arange(-CTX + 1, 1)[None, :]  # window ending at e (inclusive); target = token e+1
        yield (torch.tensor(tokens[ix]), torch.tensor(tb[ix]), torch.tensor(pos[ix]),
               torch.tensor(tokens[np.minimum(ix + 1, len(tokens) - 1)]), e)


def main():
    t0 = time.time()
    d = build()
    day, feats = d["day"], d["feats"]
    tr = (day >= TRAIN[0]) & (day <= TRAIN[1])
    mu, sd = feats[tr].mean(0), feats[tr].std(0) + 1e-9
    z = (feats - mu) / sd
    km = MiniBatchKMeans(K, random_state=0, batch_size=4096, n_init=3).fit(z[tr])
    tokens = km.predict(z).astype(np.int64)
    body_k = np.array([feats[tr][tokens[tr] == k, 0].mean() for k in range(K)])
    rng_k = np.array([feats[tr][tokens[tr] == k, 3].mean() for k in range(K)])
    print(f"candles {len(tokens):,}; built in {time.time() - t0:.0f}s; type sizes min {np.bincount(tokens[tr]).min()} max {np.bincount(tokens[tr]).max()}", flush=True)
    tb, pos = d["tb"].astype(np.int64), d["pos"].astype(np.int64)
    tr_e = idx_range(day, *TRAIN)[:-2]; va_e = idx_range(day, *VAL); te_e = idx_range(day, *TEST)
    te_e = te_e[te_e < len(tokens) - 16]; va_e = va_e[va_e < len(tokens) - 16]

    model = GPT().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    lossf = nn.CrossEntropyLoss()
    stride_train = tr_e[::4]  # windows every 4 minutes (each window trains all 64 positions)
    for ep in range(EPOCHS):
        model.train(); tot = nb_ = 0
        for x, a, p, y, _ in batches(tokens, tb, pos, stride_train, 256, True):
            x, a, p, y = x.to(DEV), a.to(DEV), p.to(DEV), y.to(DEV)
            logits, _ = model(x, a, p)
            loss = lossf(logits.reshape(-1, K), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb_ += 1
        print(f"epoch {ep + 1}: train CE {tot / nb_:.4f} ({time.time() - t0:.0f}s)", flush=True)

    @torch.no_grad()
    def run(ends):
        model.eval(); probs, hid = [], []
        for x, a, p, _, _ in batches(tokens, tb, pos, ends, 512, False):
            lg, hd = model(x.to(DEV), a.to(DEV), p.to(DEV))
            probs.append(torch.softmax(lg[:, -1], -1).cpu().numpy()); hid.append(hd[:, -1].cpu().numpy())
        return np.concatenate(probs), np.concatenate(hid)

    pv, hv = run(va_e)
    pt, ht = run(te_e)
    nxt = tokens[te_e + 1]
    # A
    ce_model = -np.mean(np.log(pt[np.arange(len(nxt)), nxt] + 1e-12))
    uni = np.bincount(tokens[tr], minlength=K) + 1; uni = uni / uni.sum()
    bi = np.ones((K, K))
    trs = np.where(tr)[0][:-1]
    np.add.at(bi, (tokens[trs], tokens[trs + 1]), 1); bi = bi / bi.sum(1, keepdims=True)
    ce_uni = -np.mean(np.log(uni[nxt])); ce_bi = -np.mean(np.log(bi[tokens[te_e], nxt]))
    print(f"\nA next-type cross-entropy (TEST, lower is better): model {ce_model:.4f} | bigram {ce_bi:.4f} | unigram {ce_uni:.4f}")
    # B
    nbody = feats[te_e + 1, 0]
    m = nbody != 0
    eb_model = pt @ body_k; eb_bi = bi[tokens[te_e]] @ body_k
    print(f"B next-candle direction AUC: model {roc_auc_score(nbody[m] > 0, eb_model[m]):.4f} | bigram {roc_auc_score(nbody[m] > 0, eb_bi[m]):.4f}")
    # C
    nr = d["rng"][te_e + 1]
    er_model = (pt @ rng_k) * d["atr"][te_e + 1]
    print(f"C next-candle size corr: model {np.corrcoef(er_model, nr)[0, 1]:.4f} | ATR persistence {np.corrcoef(d['atr'][te_e + 1], nr)[0, 1]:.4f}")
    # D
    c = d["c"]
    def fwd(ends):
        same = day[ends + 15] == day[ends]
        return same, (c[ends + 15] - c[ends])
    sv, yv = fwd(va_e); st_, yt = fwd(te_e)
    def lagret(ends):
        return np.stack([(c[ends - k] - c[ends - k - 1]) / d["atr"][ends] for k in range(15)], 1)
    keep_v, keep_t = sv & (yv != 0), st_ & (yt != 0)
    probe = LogisticRegression(max_iter=2000, C=0.1).fit(hv[keep_v], yv[keep_v] > 0)
    auc_probe = roc_auc_score(yt[keep_t] > 0, probe.predict_proba(ht[keep_t])[:, 1])
    base = LogisticRegression(max_iter=2000, C=0.1).fit(lagret(va_e)[keep_v], yv[keep_v] > 0)
    auc_base = roc_auc_score(yt[keep_t] > 0, base.predict_proba(lagret(te_e)[keep_t])[:, 1])
    print(f"D 15-min direction AUC (TEST): model probe {auc_probe:.4f} | last-15-returns baseline {auc_base:.4f}")
    # top-decile check: average 15-min NIFTY points when the probe is most confident
    pr = probe.predict_proba(ht[keep_t])[:, 1]
    hi, lo_ = pr >= np.quantile(pr, 0.9), pr <= np.quantile(pr, 0.1)
    print(f"  probe top 10% (long) avg 15-min move {yt[keep_t][hi].mean():+.2f} pts, bottom 10% (short) {-yt[keep_t][lo_].mean():+.2f} pts "
          f"(costs ~10 pts for an option buy)")
    print(f"  verdict: {'go to P&L test' if auc_probe >= 0.55 else 'KILL (AUC < 0.55)'}; total {time.time() - t0:.0f}s")
    np.save(OUT / "candle_tokens.npy", tokens)


if __name__ == "__main__":
    main()
