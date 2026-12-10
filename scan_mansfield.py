#!/usr/bin/env python3
"""
Mansfield Relative Strength (Stan Weinstein) for the RELATIVE STRENGTH tab: Indian stocks, Indian ETFs, Global ETFs.

   RP  = Close / Benchmark Close x 100
   MRS = (RP / SMA(RP, n) - 1) x 100          weekly: n = 52, daily: n = 200
   Stage MA = 30-week SMA (daily: 150-day SMA)

Both time frames are calculated: Weekly (1 week bars, Friday close) and Daily (1 day bars).
For every security and time frame the file keeps: MRS now / one bar ago / 4 (weekly) or 20 (daily) bars ago, bars since MRS last crossed above zero,
"MRS at a new high over N bars" and "price % below its N-bar high" for 5 history lengths, Weinstein stage 1-4, close vs stage MA, stage MA slope,
whether the 52/200-bar average of RP is rising, and the latest breakout above the prior 26-week (daily: 130-day) closes with its volume multiple.

Writes data/mansfield_<universe>.json.   Usage: python scan_mansfield.py stocks india_etf     or     python scan_mansfield.py global_etf
"""
import os, sys
from datetime import datetime, timezone

os.environ.setdefault("GMP_DOWNLOAD_FROM", "2015-01-01")

import numpy as np
import pandas as pd

import scan_global_mp as G
import scan_buy_watchlist as B

OUT_DIR = os.environ.get("MRS_OUT_DIR", "data")
STALE_DAYS = 7
UNIVERSES = B.UNIVERSES
# benchmark for each universe: taken from the BUY watchlist (Nifty 500 for India, Nasdaq Composite for global ETFs).
# To use the S&P 500 for global ETFs (Weinstein's own choice) change the next line to:  BENCH_OVERRIDE = {"global_etf": ("^GSPC", "S&P 500")}
BENCH_OVERRIDE = {}

# TradingView charts use prices that are NOT adjusted for dividends (only for splits). Yahoo's default "adjusted" closes lower every old price by the dividends paid
# since, which shifts the 52 / 200-bar average of the ratio and so the Mansfield value. To match TradingView the prices are downloaded unadjusted here.
# Set the environment variable MRS_ADJUSTED=1 to go back to dividend-adjusted prices.
if os.environ.get("MRS_ADJUSTED", "0") != "1" and G.yf is not None:
    _orig_download = G.yf.download

    def _unadjusted(*a, **k):
        k["auto_adjust"] = False
        return _orig_download(*a, **k)
    G.yf.download = _unadjusted

TF = {
    "W": dict(n=52, stage=30, k=4, lens=(13, 26, 52, 104, 156), base=26, voln=10),
    "D": dict(n=200, stage=150, k=20, lens=(63, 126, 252, 504, 756), base=130, voln=50),
}


def _f(v, d=2):
    return None if v is None or not np.isfinite(v) else round(float(v), d)


def frame(df, bser, tf):
    """aligned Close / Bench / Volume on daily or weekly bars"""
    d = pd.DataFrame({"c": df["Close"], "v": df["Volume"] if "Volume" in df.columns else 0.0})
    d["b"] = bser.reindex(d.index.union(bser.index)).ffill().reindex(d.index)
    d = d.dropna(subset=["c", "b"])
    if tf == "W":
        d = pd.DataFrame({"c": d["c"].resample("W-FRI").last(), "b": d["b"].resample("W-FRI").last(), "v": d["v"].resample("W-FRI").sum()}).dropna(subset=["c", "b"])
    return d


def one_tf(d, tf):
    p = TF[tf]
    n, k = p["n"], p["k"]
    if len(d) < n + 2 * k + 5:
        return None
    c, b, v = d["c"].to_numpy(float), d["b"].to_numpy(float), d["v"].to_numpy(float)
    t = len(c) - 1
    rp = pd.Series(c / b * 100)
    sma = rp.rolling(n).mean()
    m = ((rp / sma - 1) * 100).to_numpy()
    if not np.isfinite(m[t]):
        return None
    pos = np.nan_to_num(m, nan=-1) > 0
    prev = np.concatenate([[False], pos[:-1]])
    up = pos & ~prev & np.isfinite(np.concatenate([[np.nan], m[:-1]]))      # first bar above zero after a bar at or below zero
    idx = np.nonzero(up)[0]
    xa = int(t - idx[-1]) if (pos[t] and len(idx)) else None
    sc = pd.Series(c)
    mh, pdv = [], []
    for L in p["lens"]:
        if t + 1 < L:
            mh.append(0); pdv.append(None); continue
        mh.append(int(m[t] >= np.nanmax(m[t - L + 1:t + 1]) - 1e-12 and m[t] > 0))
        pdv.append(_f((c[t] / np.max(c[t - L + 1:t + 1]) - 1) * 100))
    ma = sc.rolling(p["stage"]).mean().to_numpy()
    slope = (ma[t] / ma[t - k] - 1) * 100 if np.isfinite(ma[t]) and np.isfinite(ma[t - k]) else np.nan
    if not np.isfinite(slope):
        return None
    above = c[t] > ma[t]
    stage = 2 if (above and slope > 0) else 4 if (not above and slope < 0) else 3 if above else 1
    rr = int(sma.iloc[t] > sma.iloc[t - k]) if np.isfinite(sma.iloc[t - k]) else 0
    # latest close above the highest close of the previous `base` bars (fresh), within the last 2*k bars, and its volume multiple
    base = p["base"]
    lv = sc.shift(1).rolling(base, min_periods=int(base * 0.8)).max().to_numpy()
    cond = np.nan_to_num(c > lv, nan=0).astype(bool)
    fresh = cond & ~np.concatenate([[False], cond[:-1]])
    bb = bv = None
    fi = np.nonzero(fresh[max(0, t - 2 * k):])[0]
    if len(fi):
        f = max(0, t - 2 * k) + int(fi[-1])
        bb = int(t - f)
        av = np.mean(v[max(0, f - p["voln"]):f]) if f > 0 else 0
        bv = _f(v[f] / av) if av and av > 0 else None
    return dict(m=_f(m[t]), mp=_f(m[t - 1]), mk=_f(m[t - k]), xa=xa, mh=mh, pd=pdv, st=stage, dm=_f((c[t] / ma[t] - 1) * 100), sl=_f(slope), rr=rr, bb=bb, bv=bv)


def scan_universe(uid):
    meta = UNIVERSES[uid]
    bid, bname = BENCH_OVERRIDE.get(uid, (meta["bench"], meta["bench_name"]))
    uni = B.build_universe(uid)
    info = {u[0]: u for u in uni}
    print(f"\n===== Mansfield RS: {meta['label']} ({len(uni)} securities, benchmark {bname}) =====", flush=True)
    bser = G.bench(bid)
    frames, failed = G.download([u[0] for u in uni])
    last = bser.index[-1]
    fresh = {s: df for s, df in frames.items() if (last - df.index[-1]).days <= STALE_DAYS}
    if len(fresh) < max(20, 0.3 * len(uni)):
        raise SystemExit("only %d of %d securities downloaded for %s - stopping so the old file is kept" % (len(fresh), len(uni), uid))
    rows = []
    for sym, df in fresh.items():
        try:
            row = {}
            for tf in ("W", "D"):
                r = one_tf(frame(df, bser, tf), tf)
                if r:
                    row[tf] = r
            if not row:
                continue
            _, disp, name, grp = info[sym]
            C = df["Close"].to_numpy(float)
            row.update(s=disp, n=name, g=grp, c=_f(C[-1], 4), ch=_f((C[-1] / C[-2] - 1) * 100) if len(C) > 1 else None)
            rows.append(row)
        except Exception as e:
            print("  skipped", sym, type(e).__name__, e, flush=True)
    out = dict(updated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), asof=str(last.date()), id=uid, label=meta["label"], bench=bname,
               universe=len(uni), scanned=len(rows), failed=failed,
               tf={k: dict(n=v["n"], stage=v["stage"], k=v["k"], lens=list(v["lens"]), base=v["base"]) for k, v in TF.items()}, rows=rows)
    size = G.write_json(os.path.join(OUT_DIR, "mansfield_%s.json" % uid), out)
    print("Done %s: %d securities | %d KB" % (meta["label"], len(rows), size // 1024), flush=True)


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    todo = [a for a in argv if a in UNIVERSES] or list(UNIVERSES)
    if G.yf is None:
        raise SystemExit("yfinance is not installed")
    bad = 0
    for uid in todo:
        try:
            scan_universe(uid)
        except SystemExit as e:
            print("ERROR:", e, file=sys.stderr); bad += 1
        except Exception as e:
            print("ERROR in %s: %s: %s" % (uid, type(e).__name__, e), file=sys.stderr); bad += 1
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
