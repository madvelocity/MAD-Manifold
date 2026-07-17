#!/usr/bin/env python3
"""
02_maa_spy.py  --  Moving Average Area (MAA): rolling signed area under the MAD curve.

Self-contained. Pulls full SPY history (yfinance) and builds the MAD-Velocity stack
(MAD, sigma, z, regimes -- identical math to the published pipeline), then the new
quantity: MAA, the rolling signed area under MAD. Because MAD is signed, each window
splits into positive area (time spent above trend, weighted by how far) and negative
area (below trend). For each rolling window W (trading days; dt = 1 day, so area = sum):

  maa_W    signed (net) area          sum of MAD over the window
  apos_W   positive area              sum of positive MAD values
  aneg_W   negative area (magnitude)  sum of |negative MAD values|
  gross_W  total swept area           apos + aneg
  bal_W    area balance = maa/gross   in [-1, +1]: +1 = entirely above trend,
                                      -1 = entirely below, 0 = balanced window
  zaa_W    signed area of z           volatility-standardized area, comparable
                                      across eras (MAD-points area is not)

Console diagnostics answer three questions before anything gets traded:
  1. SHAPE     -- how is area distributed? A+ vs A- per window; one-sided window share.
  2. NEW INFO  -- how redundant is MAA with the level? corr(maa/bal, MAD and z). A rolling
                  sum of MAD is close kin to a longer moving-average displacement; this
                  prints how much genuinely new content the area carries.
  3. ASYMMETRY -- the manifold teaser: net z-area per FULL CYCLE (between successive
                  upward zero-crossings of z). A time-reversible process balances its
                  lobes: per-cycle net area ~ 0. A genuinely asymmetric cycle does not.

Plus a strictly-gapped forward-return probe (enter next close, no shared endpoint):
mean forward return by quintile of bal_W and zaa_W. EVAL only.

    pip install yfinance pandas numpy
    python3 02_maa_spy.py
Output -> results/02_maa_spy.csv  (+ console diagnostics)
"""
import os

import numpy as np
import pandas as pd
import yfinance as yf

OUTDIR = "results"
OUT = os.path.join(OUTDIR, "02_maa_spy.csv")
TICKER = "SPY"
ASOF = "2026-07-16"                  # paper data vintage; set to None for latest data
SMA_W, VOL_W = 20, 255               # pipeline constants (paper eqs. 1-4)
WINDOWS = [5, 10, 20, 40, 60]        # rolling area windows (trading days)
FWD = (10, 20)                       # gapped forward horizons (EVAL only)
os.makedirs(OUTDIR, exist_ok=True)

# ---------------------------------------------------------------- data + MAD stack
data = yf.download(TICKER, period="max", auto_adjust=True, progress=False)
if isinstance(data.columns, pd.MultiIndex):
    data = data.droplevel(1, axis=1)
data = data[["Open", "Close"]].dropna()
if ASOF:
    data = data[data.index <= ASOF]
dates = pd.to_datetime(data.index)
C = data["Close"].astype(float)
n = len(C)

sma = C.rolling(SMA_W).mean()
mad = 100 * (C - sma) / C
sigma = mad.rolling(VOL_W).std()
z = mad / sigma
zv = z.to_numpy()
regime = np.select([zv > 2, zv > 1, zv > 0, zv > -1, zv > -2],
                   [3, 2, 1, -1, -2], default=-3).astype(float)
regime[np.isnan(zv)] = np.nan

# ---------------------------------------------------------------- MAA per window
out = pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"),
                    "Close": C.round(4).to_numpy(),
                    "sma_20": sma.round(4).to_numpy(),
                    "mad": mad.round(4).to_numpy(),
                    "sigma": sigma.round(4).to_numpy(),
                    "z": np.round(zv, 4)})
out["regime"] = [int(x) if x == x else np.nan for x in regime]

pos = mad.clip(lower=0.0)
neg = (-mad.clip(upper=0.0))
for W in WINDOWS:
    maa = mad.rolling(W).sum()
    apos = pos.rolling(W).sum()
    aneg = neg.rolling(W).sum()
    gross = apos + aneg
    bal = (maa / gross).where(gross > 0)
    out[f"maa_{W}"] = maa.round(4).to_numpy()
    out[f"apos_{W}"] = apos.round(4).to_numpy()
    out[f"aneg_{W}"] = aneg.round(4).to_numpy()
    out[f"bal_{W}"] = bal.round(4).to_numpy()
    out[f"zaa_{W}"] = z.rolling(W).sum().round(4).to_numpy()

out.to_csv(OUT, index=False)
print(f"wrote {OUT}  ({n} rows, {out['Date'].iloc[0]} -> {out['Date'].iloc[-1]})\n")

# ---------------------------------------------------------------- 1. SHAPE
print("=" * 92)
print("1. AREA SHAPE per window (all valid days)")
print(f"{'W':>4} {'mean maa':>10} {'std maa':>9} {'mean A+':>9} {'mean A-':>9} "
      f"{'%net>0':>8} {'%|bal|>0.9':>11}")
for W in WINDOWS:
    m = out[f"maa_{W}"].dropna()
    ap = out[f"apos_{W}"].dropna()
    an = out[f"aneg_{W}"].dropna()
    b = out[f"bal_{W}"].dropna()
    print(f"{W:>4} {m.mean():>10.3f} {m.std():>9.3f} {ap.mean():>9.3f} {an.mean():>9.3f} "
          f"{100 * (m > 0).mean():>7.1f}% {100 * (b.abs() > 0.9).mean():>10.1f}%")

# ---------------------------------------------------------------- 2. NEW INFO
print("\n" + "=" * 92)
print("2. REDUNDANCY -- correlation of area measures with the level (is MAA new info?)")
print(f"{'W':>4} {'corr(maa,MAD)':>14} {'corr(maa,z)':>12} {'corr(zaa,z)':>12} "
      f"{'corr(bal,z)':>12} {'corr(bal,MAD)':>14}")
for W in WINDOWS:
    d = out[[f"maa_{W}", f"zaa_{W}", f"bal_{W}", "mad", "z"]].dropna()
    print(f"{W:>4} {d[f'maa_{W}'].corr(d['mad']):>14.3f} {d[f'maa_{W}'].corr(d['z']):>12.3f} "
          f"{d[f'zaa_{W}'].corr(d['z']):>12.3f} {d[f'bal_{W}'].corr(d['z']):>12.3f} "
          f"{d[f'bal_{W}'].corr(d['mad']):>14.3f}")
print("(high correlation = the area is mostly a smoothed level; low = genuinely new content)")

# ---------------------------------------------------------------- 3. PER-CYCLE ASYMMETRY
print("\n" + "=" * 92)
print("3. MANIFOLD TEASER -- net z-area per FULL CYCLE (upward zero-crossing to the next)")
up_cross = [t for t in range(1, n)
            if zv[t] == zv[t] and zv[t - 1] == zv[t - 1] and zv[t] > 0 >= zv[t - 1]]
areas, lengths = [], []
for a, b in zip(up_cross[:-1], up_cross[1:]):
    seg = zv[a:b]
    if np.isnan(seg).any():
        continue
    areas.append(float(seg.sum()))
    lengths.append(b - a)
areas = np.array(areas)
if len(areas):
    se = areas.std(ddof=1) / np.sqrt(len(areas))
    print(f"cycles: {len(areas)}   median length: {np.median(lengths):.0f}d")
    print(f"net z-area per cycle: mean {areas.mean():+.3f}  median {np.median(areas):+.3f}  "
          f"(se {se:.3f}; mean/se = {areas.mean() / se:+.2f})")
    print(f"% cycles net-positive: {100 * (areas > 0).mean():.1f}%")
    print("(time-reversible null -> per-cycle net area ~ 0; a persistent sign is the")
    print(" asymmetry the closed-loop test will formalize in 02)")

# ---------------------------------------------------------------- 4. FORWARD PROBE (EVAL)
print("\n" + "=" * 92)
print("4. GAPPED FORWARD RETURNS by quintile (EVAL only; enter next close, no shared endpoint)")
Cv = C.to_numpy()
fwd = {}
for h in FWD:
    f = np.full(n, np.nan)
    for t in range(n - h - 1):
        f[t] = Cv[t + 1 + h] / Cv[t + 1] - 1.0
    fwd[h] = f
for sig_name in [f"bal_{W}" for W in (20, 40)] + [f"zaa_{W}" for W in (20, 40)]:
    s = out[sig_name].to_numpy()
    ok = ~np.isnan(s)
    for h in FWD:
        m = ok & ~np.isnan(fwd[h])
        sv, fv = s[m], fwd[h][m]
        qs = np.quantile(sv, [0.2, 0.4, 0.6, 0.8])
        bins = np.digitize(sv, qs)
        row = "  ".join(f"Q{q + 1} {100 * fv[bins == q].mean():+.2f}%" for q in range(5))
        print(f"{sig_name:>8} fwd_{h:<3} {row}   (n={m.sum()})")
print("\ndone. next: 03_loop_spy.py -- phase portrait, loop asymmetry, AR(1) surrogates.")
