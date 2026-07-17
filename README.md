# MAD-Manifold

**Mapping and Testing the Phase-Space Flow of Moving Average Distance**

The shape of mean reversion is ordinary; the flow on it is not. This repository
contains the full analysis pipeline for the third paper in the MAD series: a
phase-space study of Moving Average Distance (MAD) that finds a clockwise,
time-irreversible circulation shared by 715 S&P 500 names across two decades of
daily data — while the geometry itself (loop size, radial profile) stays
indistinguishable from a linear mean-reverting null.

📄 **Paper:** `MAD-Manifold.pdf` (included in this repo)

---

## Headline results

| Test | SPY | Cross-section (715 names, 2.89M daily steps) |
|---|---|---|
| Loop asymmetry S_loop | **+0.467** (p < 0.005 vs 200 AR(1) surrogates) | mean +0.232, **89.5% of names positive** (t = +35.0); surrogates: 50.2% |
| Rotation direction | clockwise, p = 0.005 | field cosine **0.988** across disjoint decades, **0.993** across disjoint name halves |
| Time-reversibility TR_5 / TR_20 | −0.171 / +0.182 (both p < 0.01) | 70.3% negative / 79.0% positive |
| Loop area (geometry) | ~1.1× null — **not distinguishable** | — |

Fast moves stretch the distribution one way at 5 days and the opposite way at
20 — a two-timescale signature no time-reversible process can produce. The
asymmetry is a property of the *flow*, not the *shape*.

## Repository contents

| File | What it does |
|---|---|
| `01_data.py` | Builds the survivorship-aware S&P 500 universe and pulls 20 years of daily bars from Polygon.io (optional — see below) |
| `02_maa_spy.py` | Moving Average Area (MAA): rolling signed area under MAD, lobe balance, z-area — SPY, self-contained via yfinance |
| `03_loop_spy.py` | Closed-loop test battery on SPY: conditional branches, loop area/asymmetry, rotation, time-reversibility — all vs 200 AR(1) surrogates |
| `04_flow_manifold.py` | Cross-sectional flow field: pooled vector field over 715 names, coherence, half-sample cosines, per-name asymmetry vs surrogates |
| `results/` | Every CSV and figure exactly as published in the paper |

## Reproducibility

This work is pinned to a data vintage (`ASOF = "2026-07-16"`) and fixed seeds
(`SEED = 7`), so reruns reproduce the paper's numbers **digit for digit** —
including every surrogate p-value.

**Tier 1 — no credentials needed.** Scripts `02` and `03` download SPY from
yfinance on their own. Every SPY result in the paper, including the headline
loop-asymmetry test, reproduces for free:

```bash
pip install numpy pandas matplotlib yfinance
python 02_maa_spy.py
python 03_loop_spy.py
```

**Tier 2 — full cross-section.** Script `04` needs the 715-name daily archive.
Either build it with `01_data.py` (requires a free Polygon.io API key — read
from the `POLYGON_API_KEY` environment variable, never stored or logged):

```bash
export POLYGON_API_KEY=your_key_here
python 01_data.py
python 04_flow_manifold.py
```

or point `04` at an existing per-ticker CSV archive:

```bash
export MANIFOLD_RAWDIR=/path/to/data/raw
python 04_flow_manifold.py
```

Raw price data is **not** redistributed in this repo (`data/` is gitignored);
all derived results are.

## Method in one paragraph

MAD is the percent distance between price and its 20-day moving average,
standardized by its own 255-day volatility (z). We embed each series in a 2-D
phase plane — position z against its 5-day change — and ask whether the
trajectory is a closed loop traversed in a preferred direction. Conditional
up/down branches give two integrals: their *difference* (loop area) measures
size, and their *sum* measures directional asymmetry, which is exactly zero for
any time-reversible process. Significance comes from AR(1) surrogates matched
in mean, variance, and autocorrelation (Theiler-style), so anything that
survives is structure beyond linear mean reversion.

## The MAD series

1. **[MAD-Markov](https://github.com/madvelocity/MAD-Markov-Model)** — regime transitions: position in the band predicts the next
   regime move, calibrated out of sample.
2. **[MAD-Velocity](https://github.com/madvelocity/MAD-Velocity-Signal)** —
   velocity decomposition: who moves the gap (price vs the average), and the
   velocity-gated entry rule.
3. **[MAD-Manifold](https://github.com/madvelocity/MAD-Manifold)** (this repo) — the phase-space geometry and flow of the
   indicator itself.

## Citation

> Arrington, L. (2026). *MAD-Manifold: Mapping and Testing the Phase-Space
> Flow of Moving-Average Distance.*

## License

MIT — see `LICENSE`.

*Nothing in this repository is investment advice.*
