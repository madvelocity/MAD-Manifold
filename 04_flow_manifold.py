#!/usr/bin/env python3
"""
04_flow_manifold.py  --  the flow-manifold test, cross-sectional: does ONE vector field
fit every name?

Reads the 20-year raw Polygon pull (728 tickers) and builds each name's MAD stack
(pipeline eqs. 1-4), embeds every name in the SAME normalized phase plane

    x = z / std(z)          v = (z_t - z_{t-K}) / std   (per-ticker normalization)

and pools ~3.5M daily steps into one empirical vector field: mean one-step motion
(dx, dv) per grid cell. Four verdicts, in rising order of ambition:

  1. COHERENCE     -- share of well-populated cells whose mean flow exceeds 2x its own
                      standard error. A structureless cloud scores ~5-10%; a real flow
                      field scores high. Reference band from AR(1) surrogate universes
                      (phi matched per ticker) shows the mechanical baseline.
  2. TIME STABILITY-- build the field on the first half of time and the second half;
                      cosine similarity between the two fields. A manifold that drifts
                      is a regime, not a manifold.
  3. SHARED FIELD  -- split the UNIVERSE into random halves (names, not time), build a
                      field from each, cosine similarity, repeated N_SPLIT times. High
                      similarity = one common field fits all names: the manifold
                      hypothesis, tested directly.
  4. LOOP ASYMMETRY, NAME BY NAME -- 03 proved the SPY loop is asymmetric; here
                      loop_asym is computed independently for every ticker. The
                      cross-sectional mean, t-statistic, and %-positive answer whether
                      the asymmetric circulation is a market-wide property or an index
                      artifact. Surrogate band shows what phi-matched AR(1) names score.

Optional figures (skipped if matplotlib is absent):
  fig_04_field.png      the pooled field (quiver), colored by significance
  fig_04_asym_hist.png  per-ticker loop_asym distribution vs surrogate band

    pip install pandas numpy [matplotlib]
    python3 04_flow_manifold.py
Inputs  <- RAWDIR/<TICKER>.csv  (Date, Close, ... from the 03_data.py pull)
Outputs -> results/04_flow_stats.csv     the four verdicts + supporting numbers
           results/04_field.csv          the pooled grid field (plot-ready)
           results/04_perticker.csv      per-name phi, loop_asym, TR_5, TR_20
"""
import glob
import os

import numpy as np
import pandas as pd

RAWDIR = os.environ.get("MANIFOLD_RAWDIR", os.path.join("data", "raw"))
ASOF = "2026-07-16"                  # paper data vintage; set to None for latest data
OUTDIR = "results"
SMA_W, VOL_W = 20, 255               # pipeline constants (paper eqs. 1-4)
K = 5                                # velocity horizon
GRID = 16                            # field grid is GRID x GRID over [-LIM, LIM]
LIM = 3.0
MIN_CELL = 200                       # min pooled points per cell to score it
NBINS_T = 14                         # per-ticker loop bins
XLIM_T = 2.5
MIN_BIN_T = 20
N_SPLIT = 20                         # random universe-half splits
N_SUR_UNI = 5                        # AR(1) surrogate universes (reference band)
MIN_ROWS = 600                       # ~ warm-up + 1y usable
SEED = 7
os.makedirs(OUTDIR, exist_ok=True)
rng = np.random.default_rng(SEED)


# ---------------------------------------------------------------- per-ticker machinery
def z_series(close):
    sma = close.rolling(SMA_W).mean()
    mad = 100 * (close - sma) / close
    sigma = mad.rolling(VOL_W).std()
    z = (mad / sigma).to_numpy()
    z = z[~np.isnan(z)]
    return z


def phase(z):
    v = z[K:] - z[:-K]
    x = z[K:]
    sx, sv = x.std(), v.std()
    if sx == 0 or sv == 0:
        return None, None
    return x / sx, v / sv


def loop_asym(x, v):
    edges = np.linspace(-XLIM_T, XLIM_T, NBINS_T + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    ix = np.digitize(x, edges) - 1
    tot, used = 0.0, 0
    dxw = mids[1] - mids[0]
    for b in range(NBINS_T):
        m = ix == b
        up = v[m & (v > 0)]
        dn = v[m & (v < 0)]
        if len(up) >= MIN_BIN_T and len(dn) >= MIN_BIN_T:
            tot += (up.mean() + dn.mean()) * dxw
            used += 1
    return (tot, used) if used >= 5 else (np.nan, used)


def tr_stat(z, k):
    dz = z[k:] - z[:-k]
    s2 = np.mean(dz ** 2)
    return float(np.mean(dz ** 3) / s2 ** 1.5) if s2 > 0 else np.nan


def ar1_like(z, reps):
    """AR(1) surrogates matched to z's phi and variance: (reps, len(z)) matrix."""
    phi = float(np.corrcoef(z[1:], z[:-1])[0, 1])
    se = z.std() * np.sqrt(max(1.0 - phi ** 2, 1e-8))
    out = np.empty((reps, len(z)))
    out[:, 0] = 0.0
    eps = rng.normal(0.0, se, (reps, len(z)))
    for t in range(1, len(z)):
        out[:, t] = phi * out[:, t - 1] + eps[:, t]
    return out, phi


# ---------------------------------------------------------------- field machinery
def build_field(X, V, DX, DV):
    """Grid the plane; per cell: mean (dx, dv), count, and 2-SE significance flag."""
    edges = np.linspace(-LIM, LIM, GRID + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    ix = np.digitize(X, edges) - 1
    iv = np.digitize(V, edges) - 1
    ok = (ix >= 0) & (ix < GRID) & (iv >= 0) & (iv < GRID)
    ix, iv, dx, dv = ix[ok], iv[ok], DX[ok], DV[ok]
    cell = ix * GRID + iv
    rows = []
    for c in np.unique(cell):
        m = cell == c
        n = int(m.sum())
        if n < MIN_CELL:
            continue
        u, w = dx[m].mean(), dv[m].mean()
        seu = dx[m].std() / np.sqrt(n)
        sew = dv[m].std() / np.sqrt(n)
        sig = bool(np.hypot(u, w) > 2.0 * np.hypot(seu, sew))
        rows.append({"x": mids[c // GRID], "v": mids[c % GRID],
                     "u": u, "w": w, "n": n, "sig": sig})
    return pd.DataFrame(rows)


def field_cosine(fa, fb):
    m = fa.merge(fb, on=["x", "v"], suffixes=("_a", "_b"))
    if len(m) < 10:
        return np.nan
    a = np.concatenate([m["u_a"], m["w_a"]])
    b = np.concatenate([m["u_b"], m["w_b"]])
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# ---------------------------------------------------------------- load universe
files = sorted(f for f in glob.glob(os.path.join(RAWDIR, "*.csv"))
               if not os.path.basename(f).startswith("_"))
print(f"raw files: {len(files)}  ({RAWDIR})")
if not files:
    raise SystemExit(
        "no raw data found. Either run 01_data.py first, or point this script at an "
        "existing archive:\n  export MANIFOLD_RAWDIR=/path/to/data/raw\n"
        "and run from the project directory (paths are relative to the working directory).")

per, pool = [], {"x": [], "v": [], "dx": [], "dv": [], "half": []}
sur_asym, sur_pool = [], {"x": [], "v": [], "dx": [], "dv": []}
n_used = 0
for i, path in enumerate(files, 1):
    tk = os.path.basename(path)[:-4]
    try:
        d = pd.read_csv(path, usecols=["Date", "Close"])
        if ASOF:
            d = d[d["Date"] <= ASOF]
        c = d["Close"].dropna().astype(float)
    except (ValueError, KeyError):
        continue
    if len(c) < MIN_ROWS:
        continue
    z = z_series(c)
    if len(z) < MIN_ROWS - VOL_W:
        continue
    x, v = phase(z)
    if x is None:
        continue
    n_used += 1
    asym, used = loop_asym(x, v)
    per.append({"ticker": tk, "days": len(x),
                "phi": round(float(np.corrcoef(z[1:], z[:-1])[0, 1]), 4),
                "loop_asym": round(asym, 4) if asym == asym else np.nan,
                "tr5": round(tr_stat(z, 5), 4), "tr20": round(tr_stat(z, 20), 4)})
    half = len(x) // 2
    pool["x"].append(x[:-1]); pool["v"].append(v[:-1])
    pool["dx"].append(np.diff(x)); pool["dv"].append(np.diff(v))
    pool["half"].append(np.arange(len(x) - 1) < half)
    if n_used <= 999 and N_SUR_UNI:                # surrogate universe (same names)
        sims, _ = ar1_like(z, N_SUR_UNI)
        for s in range(N_SUR_UNI):
            xs, vs = phase(sims[s])
            if xs is None:
                continue
            if s == 0:                             # pool one universe for field baseline
                sur_pool["x"].append(xs[:-1]); sur_pool["v"].append(vs[:-1])
                sur_pool["dx"].append(np.diff(xs)); sur_pool["dv"].append(np.diff(vs))
            a, _ = loop_asym(xs, vs)
            if a == a:
                sur_asym.append(a)
    if i % 100 == 0:
        print(f"  [{i}/{len(files)}] processed ({n_used} usable)")

X = np.concatenate(pool["x"]); V = np.concatenate(pool["v"])
DX = np.concatenate(pool["dx"]); DV = np.concatenate(pool["dv"])
HALF = np.concatenate(pool["half"])
print(f"\npooled steps: {len(X):,} from {n_used} names")

# ---------------------------------------------------------------- verdicts
field = build_field(X, V, DX, DV)
coh = 100 * field["sig"].mean()
sX = np.concatenate(sur_pool["x"]); sV = np.concatenate(sur_pool["v"])
sDX = np.concatenate(sur_pool["dx"]); sDV = np.concatenate(sur_pool["dv"])
sur_field = build_field(sX, sV, sDX, sDV)
coh_sur = 100 * sur_field["sig"].mean()

fa = build_field(X[HALF], V[HALF], DX[HALF], DV[HALF])
fb = build_field(X[~HALF], V[~HALF], DX[~HALF], DV[~HALF])
cos_time = field_cosine(fa, fb)

cos_names = []
starts = np.cumsum([0] + [len(a) for a in pool["x"]])
for _ in range(N_SPLIT):
    coins = rng.integers(0, 2, n_used)
    mask = np.zeros(len(X), bool)
    for t in range(n_used):
        if coins[t]:
            mask[starts[t]:starts[t + 1]] = True
    if mask.sum() < 1000 or (~mask).sum() < 1000:
        continue
    f1 = build_field(X[mask], V[mask], DX[mask], DV[mask])
    f2 = build_field(X[~mask], V[~mask], DX[~mask], DV[~mask])
    cos_names.append(field_cosine(f1, f2))
cos_names = np.array([c for c in cos_names if c == c])

perdf = pd.DataFrame(per)
asyms = perdf["loop_asym"].dropna().to_numpy()
sur_asym = np.array(sur_asym)
t_asym = asyms.mean() / (asyms.std(ddof=1) / np.sqrt(len(asyms)))

print("\n" + "=" * 92)
print("FLOW-MANIFOLD VERDICTS")
print(f"1. COHERENCE      {coh:5.1f}% of {len(field)} cells significant "
      f"(surrogate universe: {coh_sur:.1f}% of {len(sur_field)})")
print(f"2. TIME STABILITY cosine(first half, second half) = {cos_time:+.3f}")
print(f"3. SHARED FIELD   cosine(random name-halves) = {cos_names.mean():+.3f} "
      f"(min {cos_names.min():+.3f}, {len(cos_names)} splits)")
print(f"4. LOOP ASYMMETRY per name: mean {asyms.mean():+.4f}  t = {t_asym:+.2f}  "
      f"%>0 = {100 * (asyms > 0).mean():.1f}%  (n = {len(asyms)})")
print(f"   surrogate names:        mean {sur_asym.mean():+.4f}  "
      f"%>0 = {100 * (sur_asym > 0).mean():.1f}%  (n = {len(sur_asym)})")
tr5 = perdf["tr5"].dropna(); tr20 = perdf["tr20"].dropna()
print(f"   TR_5  per name: mean {tr5.mean():+.4f}  %<0 = {100 * (tr5 < 0).mean():.1f}%")
print(f"   TR_20 per name: mean {tr20.mean():+.4f}  %>0 = {100 * (tr20 > 0).mean():.1f}%")

pd.DataFrame([
    {"stat": "coherence_pct", "value": round(coh, 2), "reference": round(coh_sur, 2)},
    {"stat": "cosine_time_halves", "value": round(cos_time, 4), "reference": ""},
    {"stat": "cosine_name_halves_mean", "value": round(float(cos_names.mean()), 4),
     "reference": round(float(cos_names.min()), 4)},
    {"stat": "loop_asym_mean", "value": round(float(asyms.mean()), 4),
     "reference": round(float(sur_asym.mean()), 4)},
    {"stat": "loop_asym_t", "value": round(float(t_asym), 3), "reference": ""},
    {"stat": "loop_asym_pct_pos", "value": round(100 * float((asyms > 0).mean()), 1),
     "reference": round(100 * float((sur_asym > 0).mean()), 1)},
]).to_csv(os.path.join(OUTDIR, "04_flow_stats.csv"), index=False)
field.to_csv(os.path.join(OUTDIR, "04_field.csv"), index=False)
perdf.to_csv(os.path.join(OUTDIR, "04_perticker.csv"), index=False)
pd.DataFrame({"sur_loop_asym": sur_asym}).to_csv(
    os.path.join(OUTDIR, "04_surrogate_asym.csv"), index=False)
print(f"\nwrote {OUTDIR}/04_flow_stats.csv, 04_field.csv, 04_perticker.csv, "
      f"04_surrogate_asym.csv")

# ---------------------------------------------------------------- optional figures
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    col = np.where(field["sig"], "purple", "lightgray")
    ax.quiver(field["x"], field["v"], field["u"], field["w"], color=col,
              angles="xy", scale_units="xy", scale=1.0, width=0.0035)
    ax.axhline(0, color="k", lw=0.6, ls=":")
    ax.axvline(0, color="k", lw=0.6, ls=":")
    ax.set_xlabel("x = z (std units)"); ax.set_ylabel(f"v = z_t - z_(t-{K}) (std units)")
    ax.set_title(f"Pooled empirical flow field, {n_used} names x 20y "
                 f"({coh:.0f}% coherent; gray = not significant)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "fig_04_field.png"), dpi=150)

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.hist(asyms, bins=40, color="purple", alpha=0.75, label="real names")
    ax2.hist(sur_asym, bins=40, color="gray", alpha=0.55, label="AR(1) surrogates")
    ax2.axvline(0, color="k", lw=0.8)
    ax2.set_xlabel("per-ticker loop_asym"); ax2.set_ylabel("names")
    ax2.set_title(f"Loop asymmetry across the universe (t = {t_asym:+.1f}, "
                  f"{100 * (asyms > 0).mean():.0f}% positive)")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(os.path.join(OUTDIR, "fig_04_asym_hist.png"), dpi=150)
    print("wrote results/fig_04_field.png, fig_04_asym_hist.png")
except ImportError:
    print("(matplotlib not installed -- skipped figures; CSVs carry everything)")
