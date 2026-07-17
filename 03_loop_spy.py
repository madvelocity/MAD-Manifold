#!/usr/bin/env python3
"""
03_loop_spy.py  --  is the MAD cycle a closed loop? Phase portrait + surrogate tests.

Self-contained. Pulls full SPY history (yfinance), builds the MAD stack (pipeline
eqs. 1-4), and embeds the system in the phase plane:

    x = z (standardized displacement)      v = z_t - z_{t-K}  (displacement velocity)

both axes normalized by their own std. ANY mean-reverting series orbits clockwise in
this plane mechanically, so "there is a loop" proves nothing. The tests below measure
what a LINEAR, TIME-REVERSIBLE process (the AR(1)/OU null) cannot produce, with
p-values from N_SUR AR(1) surrogates fitted to z's actual persistence:

  1. CONDITIONAL MEAN LOOP  u(x) = E[v | x, v>0] (up branch), d(x) = E[v | x, v<0]
       loop_area = integral of (u - d) dx     size of the mean orbit (exists under null)
       loop_asym = integral of (u + d) dx     ZERO for any time-reversible process --
                                              the up branch must mirror the down branch.
                                              Nonzero = the asymmetric velocity curve.
  2. TIME IRREVERSIBILITY   TR_k = E[(z_t - z_{t-k})^3] / E[(z_t - z_{t-k})^2]^1.5
       for k = 1, 5, 10, 20. Zero under the null (Gaussian linear = reversible).
  3. RADIAL DRIFT           E[delta r | r],  r = sqrt(x^2 + v^2)
       limit-cycle signature: outward drift near the center, inward outside, zero
       crossing at a preferred radius r*. The null also mean-reverts radially, so r*
       and the drift profile are reported AGAINST the surrogate distribution rather
       than as a standalone test.
  4. ROTATION               mean wrapped angular step E[delta theta] and its
       consistency |mean| / mean|step|; direction (clockwise expected mechanically).
  5. STABILITY              loop_asym, TR_5, r* recomputed on each half of the sample.

Optional figures (skipped gracefully if matplotlib is absent on the server):
  fig_03_phase_portrait.png   trajectory density + the two-branch mean loop
  fig_03_flow_field.png       binned empirical vector field with the loop overlaid

    pip install yfinance pandas numpy [matplotlib]
    python3 03_loop_spy.py
Outputs -> results/03_loop_stats.csv      every statistic, observed vs surrogates, p
           results/03_loop_branches.csv   the binned up/down branches (plot-ready)
           results/03_radial_drift.csv    E[delta r | r] table
           results/fig_03_*.png           if matplotlib is available
"""
import os

import numpy as np
import pandas as pd
import yfinance as yf

OUTDIR = "results"
TICKER = "SPY"
ASOF = "2026-07-16"                  # paper data vintage; set to None for latest data
SMA_W, VOL_W = 20, 255               # pipeline constants (paper eqs. 1-4)
K = 5                                # velocity horizon (matches the paper's k)
N_SUR = 200                          # AR(1) surrogates
NBINS = 22                           # x-bins for the conditional loop
XLIM = 2.75                          # loop measured on |x| <= XLIM (std units)
MIN_BIN = 30                         # min points per bin
TR_KS = (1, 5, 10, 20)
SEED = 7
os.makedirs(OUTDIR, exist_ok=True)
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- data + z series
data = yf.download(TICKER, period="max", auto_adjust=True, progress=False)
if isinstance(data.columns, pd.MultiIndex):
    data = data.droplevel(1, axis=1)
if ASOF:
    data = data[data.index <= ASOF]
C = data["Close"].dropna().astype(float)
sma = C.rolling(SMA_W).mean()
mad = 100 * (C - sma) / C
sigma = mad.rolling(VOL_W).std()
z_full = (mad / sigma).to_numpy()
z = z_full[~np.isnan(z_full)]                      # contiguous after warm-up
n = len(z)
print(f"{TICKER}: {n} valid z days ({C.index[len(C)-n].date()} -> {C.index[-1].date()})")


# ---------------------------------------------------------------- machinery
def phase(zs):
    """Normalized phase-plane coordinates (x, v) from a z series."""
    v = zs[K:] - zs[:-K]
    x = zs[K:]
    return x / x.std(), v / v.std()


def branches(x, v):
    """Binned conditional mean loop: (bin centers, up branch, down branch, counts)."""
    edges = np.linspace(-XLIM, XLIM, NBINS + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    u = np.full(NBINS, np.nan)
    d = np.full(NBINS, np.nan)
    cu = np.zeros(NBINS, int)
    cd = np.zeros(NBINS, int)
    ix = np.digitize(x, edges) - 1
    for b in range(NBINS):
        m = ix == b
        up = v[m & (v > 0)]
        dn = v[m & (v < 0)]
        cu[b], cd[b] = len(up), len(dn)
        if len(up) >= MIN_BIN:
            u[b] = up.mean()
        if len(dn) >= MIN_BIN:
            d[b] = dn.mean()
    return mids, u, d, cu, cd


def loop_stats(x, v):
    """loop_area = integral(u-d), loop_asym = integral(u+d) over bins where both exist."""
    mids, u, d, _, _ = branches(x, v)
    ok = ~np.isnan(u) & ~np.isnan(d)
    if ok.sum() < 5:
        return np.nan, np.nan
    dx = mids[1] - mids[0]
    return float(np.sum((u - d)[ok]) * dx), float(np.sum((u + d)[ok]) * dx)


def tr_stat(zs, k):
    dz = zs[k:] - zs[:-k]
    s2 = np.mean(dz ** 2)
    return float(np.mean(dz ** 3) / s2 ** 1.5) if s2 > 0 else np.nan


def radial_profile(x, v, nb=12):
    """E[delta r | r] in radius bins; returns (bin centers, drift, counts, r*)."""
    r = np.sqrt(x ** 2 + v ** 2)
    dr = r[1:] - r[:-1]
    rb = r[:-1]
    edges = np.quantile(rb, np.linspace(0, 1, nb + 1))
    mids, drift, cnt = [], [], []
    for i in range(nb):
        m = (rb >= edges[i]) & (rb < edges[i + 1])
        if m.sum() < MIN_BIN:
            continue
        mids.append(float(rb[m].mean()))
        drift.append(float(dr[m].mean()))
        cnt.append(int(m.sum()))
    mids, drift = np.array(mids), np.array(drift)
    rstar = np.nan
    for i in range(len(mids) - 1):                 # first + -> - crossing
        if drift[i] > 0 >= drift[i + 1]:
            f = drift[i] / (drift[i] - drift[i + 1])
            rstar = float(mids[i] + f * (mids[i + 1] - mids[i]))
            break
    return mids, drift, np.array(cnt), rstar


def rotation(x, v):
    """Mean wrapped angular step and its consistency."""
    th = np.arctan2(v, x)
    dth = np.diff(th)
    dth = (dth + np.pi) % (2 * np.pi) - np.pi
    return float(dth.mean()), float(np.abs(dth.mean()) / np.mean(np.abs(dth)))


def ar1_surrogate(zs, size):
    phi = float(np.corrcoef(zs[1:], zs[:-1])[0, 1])
    se = zs.std() * np.sqrt(max(1.0 - phi ** 2, 1e-8))
    out = np.empty(size)
    out[0] = zs.mean()
    eps = rng.normal(0.0, se, size)
    for t in range(1, size):
        out[t] = phi * out[t - 1] + eps[t]
    return out


# ---------------------------------------------------------------- observed stats
x, v = phase(z)
area_o, asym_o = loop_stats(x, v)
tr_o = {k: tr_stat(z, k) for k in TR_KS}
rm, rd, rc, rstar_o = radial_profile(x, v)
rot_o, rotc_o = rotation(x, v)

half = n // 2
xa, va = phase(z[:half])
xb, vb = phase(z[half:])
_, asym_a = loop_stats(xa, va)
_, asym_b = loop_stats(xb, vb)
_, _, _, rstar_a = radial_profile(xa, va)
_, _, _, rstar_b = radial_profile(xb, vb)

# ---------------------------------------------------------------- surrogates
sur = {"area": [], "asym": [], "rstar": [], "rotc": []}
sur_tr = {k: [] for k in TR_KS}
for i in range(N_SUR):
    zs = ar1_surrogate(z, n)
    xs, vs = phase(zs)
    a, s = loop_stats(xs, vs)
    sur["area"].append(a)
    sur["asym"].append(s)
    for k in TR_KS:
        sur_tr[k].append(tr_stat(zs, k))
    _, _, _, rs = radial_profile(xs, vs)
    sur["rstar"].append(rs)
    _, rc_ = rotation(xs, vs)
    sur["rotc"].append(rc_)
sur = {k: np.array(v_, float) for k, v_ in sur.items()}
sur_tr = {k: np.array(v_, float) for k, v_ in sur_tr.items()}


def pval(obs, dist):
    d = dist[~np.isnan(dist)]
    return float((np.abs(d) >= abs(obs)).mean()) if len(d) else np.nan


# ---------------------------------------------------------------- report
rows = []
def rep(name, obs, dist, note=""):
    d = dist[~np.isnan(dist)] if dist is not None else np.array([])
    p = pval(obs, dist) if dist is not None else np.nan
    mu = d.mean() if len(d) else np.nan
    rows.append({"stat": name, "observed": round(obs, 4) if obs == obs else np.nan,
                 "surrogate_mean": round(mu, 4) if mu == mu else np.nan,
                 "p_two_sided": round(p, 4) if p == p else np.nan, "note": note})
    star = " **" if p == p and p < 0.05 else ""
    print(f"  {name:<22} obs {obs:>+9.4f}   sur {mu:>+9.4f}   p {p:>7.4f}{star}  {note}")

print("\n" + "=" * 92)
print(f"CLOSED-LOOP TESTS vs {N_SUR} AR(1) surrogates (phi fitted to z)   ** = p < 0.05")
rep("loop_area", area_o, sur["area"], "orbit size (exists under null)")
rep("loop_asym", asym_o, sur["asym"], "ZERO if time-reversible <- the key stat")
for k in TR_KS:
    rep(f"TR_{k}", tr_o[k], sur_tr[k], "irreversibility skew")
rep("rot_consistency", rotc_o, sur["rotc"],
    f"mean step {np.degrees(rot_o):+.2f} deg ({'CW' if rot_o < 0 else 'CCW'})")
rep("r_star", rstar_o, sur["rstar"], "preferred radius (descriptive vs null)")

print("\nSTABILITY (split halves):")
print(f"  loop_asym  first half {asym_a:+.4f}   second half {asym_b:+.4f}   "
      f"(same sign: {'YES' if asym_a * asym_b > 0 else 'NO'})")
print(f"  r_star     first half {rstar_a:.3f}    second half {rstar_b:.3f}")

print("\nRADIAL DRIFT PROFILE  E[dr | r]:")
for m_, d_, c_ in zip(rm, rd, rc):
    bar = "+" * int(max(d_, 0) * 400) + "-" * int(max(-d_, 0) * 400)
    print(f"  r={m_:>5.2f}  drift {d_:>+8.5f}  (n={c_:>6})  {bar}")

pd.DataFrame(rows).to_csv(os.path.join(OUTDIR, "03_loop_stats.csv"), index=False)
mids, u, d, cu, cd = branches(x, v)
pd.DataFrame({"x_bin": mids, "up_branch": u, "down_branch": d,
              "n_up": cu, "n_down": cd}).to_csv(
    os.path.join(OUTDIR, "03_loop_branches.csv"), index=False)
pd.DataFrame({"r": rm, "drift": rd, "n": rc}).to_csv(
    os.path.join(OUTDIR, "03_radial_drift.csv"), index=False)
print(f"\nwrote {OUTDIR}/03_loop_stats.csv, 03_loop_branches.csv, 03_radial_drift.csv")

# ---------------------------------------------------------------- optional figures
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.hexbin(x, v, gridsize=45, bins="log", cmap="Blues")
    ax.plot(mids, u, "-o", color="purple", lw=2.5, ms=4, label="up branch  E[v|x, v>0]")
    ax.plot(mids, d, "-o", color="teal", lw=2.5, ms=4, label="down branch E[v|x, v<0]")
    ax.axhline(0, color="k", lw=0.6, ls="--")
    ax.axvline(0, color="k", lw=0.6, ls="--")
    ax.set_xlabel("x = z (std units)")
    ax.set_ylabel(f"v = z_t - z_(t-{K}) (std units)")
    ax.set_title(f"SPY phase portrait -- loop_asym {asym_o:+.3f} "
                 f"(p={pval(asym_o, sur['asym']):.3f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "fig_03_phase_portrait.png"), dpi=150)

    fig2, ax2 = plt.subplots(figsize=(8, 7))
    gb = 16
    ex = np.linspace(-3, 3, gb + 1)
    XX, VV, UU, WW = [], [], [], []
    ixx = np.digitize(x[:-1], ex) - 1
    ivv = np.digitize(v[:-1], ex) - 1
    dx_, dv_ = np.diff(x), np.diff(v)
    for i in range(gb):
        for j in range(gb):
            m = (ixx == i) & (ivv == j)
            if m.sum() >= 15:
                XX.append(0.5 * (ex[i] + ex[i + 1]))
                VV.append(0.5 * (ex[j] + ex[j + 1]))
                UU.append(dx_[m].mean())
                WW.append(dv_[m].mean())
    ax2.quiver(XX, VV, UU, WW, color="gray", angles="xy", scale_units="xy", scale=1.2,
               width=0.003)
    ax2.plot(mids, u, "-", color="purple", lw=2.5, label="mean loop")
    ax2.plot(mids, d, "-", color="purple", lw=2.5)
    ax2.axhline(0, color="k", lw=0.6, ls=":")
    ax2.axvline(0, color="k", lw=0.6, ls=":")
    ax2.set_xlabel("x = z (std units)")
    ax2.set_ylabel("v (std units)")
    ax2.set_title("SPY empirical flow field with mean loop")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(os.path.join(OUTDIR, "fig_03_flow_field.png"), dpi=150)
    print("wrote results/fig_03_phase_portrait.png, fig_03_flow_field.png")
except ImportError:
    print("(matplotlib not installed -- skipped figures; CSVs carry everything)")
