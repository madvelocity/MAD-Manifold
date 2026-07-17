#!/usr/bin/env python3
"""
01_data.py  --  raw daily price data from polygon.io for the MAD-Manifold universe.

Builds the ticker universe (every S&P 500 constituent 2016-2025, from the fja05680
point-in-time membership history) and pulls the LAST 20 YEARS of daily aggregates per
name. Polygon serves DELISTED securities, so failed and acquired members (SIVB, FRC,
AABA, ...) are included -- the cross-sectional tests of 04 run on a survivorship-free
universe. This consolidates the universe + fetch steps of the companion repository
(MAD-Velocity-Signal, scripts 02-03) into one file; the manifold analysis needs full
histories but not membership flags, so the per-year membership table is not rebuilt here.

For each historical ticker the script tries, in order, and MERGES by date:
  1. the historical symbol itself           (Polygon keeps delisted history under it)
  2. its dot/dash variant                    (class shares: BRK.B / BRK-B)
  3. its PREDECESSOR symbol                  (the membership file records renamed
     companies under their new symbol; Polygon stores the old era under the old one:
     PCLN -> BKNG, DPS -> KDP, ...)
  4. its renamed successor                   (FB -> META)
Earlier candidates win on duplicate dates. source_ticker records where each row came from.

NOTES
  - adjusted=true on Polygon adjusts for SPLITS ONLY (no dividend reinvestment).
  - Ticker-symbol reuse exists in history (one symbol, two companies). The manifold
    statistics are computed per contiguous series and are robust to the era splice;
    see the paper's data section.
  - RESUMABLE: tickers whose csv already exists in data/raw/ are skipped.
  - The membership file is freshness-guarded: if its last snapshot is stale the script
    refuses to run rather than silently build a survivorship-biased universe.

API key: read from the POLYGON_API_KEY environment variable
(export POLYGON_API_KEY=...). Never printed or logged. The free tier works (the pull
auto-throttles on 429s); a paid plan finishes in minutes.

    python3 01_data.py
Output -> data/raw/<TICKER>.csv   (Date,Open,High,Low,Close,Volume,VWAP,Transactions,source_ticker)
          data/raw/_missing.csv   (tickers with no data + reason)
"""
import csv
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone

RAWDIR = os.path.join("data", "raw")
MISSING = os.path.join(RAWDIR, "_missing.csv")
MEMBERSHIP_SRC = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
                  "S%26P%20500%20Historical%20Components%20%26%20Changes%20%28Updated%29.csv")
UA = "Mozilla/5.0"
YEAR_LO, YEAR_HI = 2016, 2025
FRESH_MIN = "2025-06-01"     # membership file must be at least this current
YEARS_BACK = 20
SLEEP = 0.15                 # pacing between requests (paid plans tolerate far more)
RETRIES = [2, 5, 15, 60]     # backoff on 429/5xx
RENAME = {                   # historical symbol -> current fetchable symbol
    "ABC": "COR", "ANTM": "ELV", "BHGE": "BKR", "ADS": "BFH", "FB": "META",
    "WLTW": "WTW", "UTX": "RTX", "HFC": "DINO", "FISV": "FI", "FBHS": "FBIN",
    "COG": "CTRA", "PKI": "RVTY", "RE": "EG",
    "FLT": "CPAY", "TMK": "GL", "CTL": "LUMN", "KORS": "CPRI", "WYND": "TNL", "HCP": "DOC",
}
PREDECESSOR = {              # membership records the NEW symbol; Polygon stores the old era
    "AABA": "YHOO", "CCEP": "CCE", "WYND": "WYN", "JEF": "LUK", "ANDV": "TSO",
    "KDP": "DPS", "BHGE": "BHI", "CBRE": "CBG", "WELL": "HCN", "BKNG": "PCLN",
    "APTV": "DLPH", "TPR": "COH", "UAA": "UA", "CPRI": "KORS",
}
os.makedirs(RAWDIR, exist_ok=True)


# ---------------------------------------------------------------- API key
def load_key():
    key = os.environ.get("POLYGON_API_KEY", "").strip()
    if key:
        return key
    sys.exit("POLYGON_API_KEY not set. Get a key at polygon.io, then:  "
             "export POLYGON_API_KEY=yourkey")


KEY = load_key()
END = date.today()
START = END - timedelta(days=round(YEARS_BACK * 365.25))


# ---------------------------------------------------------------- universe (fja05680)
def build_universe():
    """Unique historical tickers touching the S&P 500 during [YEAR_LO, YEAR_HI]."""
    req = urllib.request.Request(MEMBERSHIP_SRC, headers={"User-Agent": UA})
    raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(raw)))
    rows.sort(key=lambda r: r["date"])
    last = rows[-1]["date"][:10]
    if last < FRESH_MIN:
        sys.exit(f"STALE MEMBERSHIP FILE: last snapshot {last} < {FRESH_MIN} -- "
                 "refusing to build a survivorship-biased universe.")
    lo, hi = f"{YEAR_LO}-01-01", f"{YEAR_HI}-12-31"
    universe = set()
    prev_tickers = None
    for i, r in enumerate(rows):
        d = r["date"][:10]
        nxt = rows[i + 1]["date"][:10] if i + 1 < len(rows) else "9999-12-31"
        if nxt >= lo and d <= hi:                       # snapshot overlaps the window
            universe |= {t.strip().upper() for t in r["tickers"].split(",") if t.strip()}
        prev_tickers = r["tickers"]
    print(f"membership: {len(rows)} snapshots (latest {last}); "
          f"universe {YEAR_LO}-{YEAR_HI}: {len(universe)} tickers")
    return sorted(universe)


# ---------------------------------------------------------------- fetch one symbol
def fetch_symbol(sym):
    """All daily bars for sym over [START, END]. Follows next_url pagination.
    Retries on 429/5xx; 404/no-data -> empty."""
    url = (f"https://api.polygon.io/v2/aggs/ticker/{sym}/range/1/day/{START}/{END}"
           f"?adjusted=true&sort=asc&limit=50000&apiKey={KEY}")
    rows = []
    while url:
        payload = None
        for wait in RETRIES + [None]:
            try:
                with urllib.request.urlopen(url, timeout=60) as resp:
                    payload = json.loads(resp.read().decode())
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return rows
                if e.code in (429, 500, 502, 503, 504) and wait is not None:
                    time.sleep(wait)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError):
                if wait is None:
                    raise
                time.sleep(wait)
        for b in payload.get("results") or []:
            d = datetime.fromtimestamp(b["t"] / 1000, tz=timezone.utc).date()
            rows.append({"Date": d.isoformat(),
                         "Open": b.get("o"), "High": b.get("h"), "Low": b.get("l"),
                         "Close": b.get("c"), "Volume": b.get("v"),
                         "VWAP": b.get("vw"), "Transactions": b.get("n"),
                         "source_ticker": sym})
        url = payload.get("next_url")
        if url:
            url += f"&apiKey={KEY}"
        time.sleep(SLEEP)
    return rows


def candidates(tk):
    """Symbols to try, in priority order, deduped: the historical symbol, its dot/dash
    variant, the PREDECESSOR (pre-rename) symbol, then the renamed successor."""
    pred = PREDECESSOR.get(tk, "")
    succ = RENAME.get(tk, "")
    cands = [tk]
    for v in (tk.replace(".", "-") if "." in tk else tk.replace("-", "."),
              pred, pred.replace(".", "-"),
              succ, succ.replace(".", "-")):
        if v and v not in cands:
            cands.append(v)
    return cands


# ---------------------------------------------------------------- run
todo = build_universe()
print(f"window {START} -> {END}   out {RAWDIR}/")

done = skipped = empty = 0
missing = []
t0 = time.time()
for i, tk in enumerate(todo, 1):
    path = os.path.join(RAWDIR, f"{tk}.csv")
    if os.path.exists(path):
        skipped += 1
        continue
    merged = {}                                        # date -> row (first candidate wins)
    used = []
    for sym in candidates(tk):
        try:
            rows = fetch_symbol(sym)
        except Exception as e:                         # hard failure on this candidate
            missing.append({"ticker": tk, "symbol": sym, "reason": f"error: {e}"})
            continue
        fresh = 0
        for r in rows:
            if r["Date"] not in merged:
                merged[r["Date"]] = r
                fresh += 1
        if fresh:
            used.append(f"{sym}:{fresh}")
    if not merged:
        empty += 1
        missing.append({"ticker": tk, "symbol": "|".join(candidates(tk)),
                        "reason": "no data returned"})
        print(f"  [{i}/{len(todo)}] {tk:<8} EMPTY")
        continue
    rows = [merged[d] for d in sorted(merged)]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Date", "Open", "High", "Low", "Close",
                                          "Volume", "VWAP", "Transactions", "source_ticker"])
        w.writeheader()
        w.writerows(rows)
    done += 1
    if done % 25 == 0 or i == len(todo):
        rate = done / max(time.time() - t0, 1)
        print(f"  [{i}/{len(todo)}] {tk:<8} {len(rows):>5} rows "
              f"({', '.join(used)})   {rate:.1f} tickers/s")

with open(MISSING, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["ticker", "symbol", "reason"])
    w.writeheader()
    w.writerows(missing)

print(f"\nfetched {done}   skipped(existing) {skipped}   empty {empty}   "
      f"elapsed {(time.time()-t0)/60:.1f} min")
print(f"missing log -> {MISSING} ({len(missing)} entries)")
