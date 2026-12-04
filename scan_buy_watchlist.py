#!/usr/bin/env python3
"""
BUY watchlist scanner - every security that has ALL THREE conditions good on the latest daily close (no limit on the number shown):
  1. Relative strength: it has gained MORE than the benchmark since the benchmark's latest confirmed swing HIGH and since its latest swing LOW.
  2. RRG: RS-Ratio > 100 AND RS-Momentum > 100 (weekly, the Leading quadrant only).
  3. Daily COT bullish: the daily Dow trend is up (the last change of trend was a bullish one).
This is the entry rule of the GLOBAL model portfolio (version V0), applied to three universes:
  stocks      every stock in the repo's stock list                         benchmark: Nifty 500
  india_etf   every Indian ETF in index.html (TREE)                        benchmark: Nifty 500
  global_etf  every ETF in index.html (GLOBAL_ETFS)                        benchmark: Nasdaq Composite
Writes data/buy_watchlist_<universe>.json (read by the BUY Watchlist tab).
Usage:  python scan_buy_watchlist.py stocks india_etf        or      python scan_buy_watchlist.py global_etf        (no argument = all three)
"""
import json, math, os, re, sys
from datetime import datetime, timedelta, timezone

# the download starts about 3 years back (the RRG needs ~64 weeks of history); set before scan_global_mp is imported
os.environ.setdefault("GMP_DOWNLOAD_FROM", (datetime.now(timezone.utc) - timedelta(days=3 * 365 + 20)).strftime("%Y-%m-%d"))

import numpy as np
import pandas as pd

import scan_global_mp as G          # the same engine as the GLOBAL model portfolio (COT, relative strength, RRG)

OUT_DIR = os.environ.get("BWL_OUT_DIR", "data")
STALE_DAYS = 7                      # a security whose last price is older than this (against its benchmark) is left out
MARKETS = {"TO": "Canada", "KS": "Korea", "DE": "Germany", "AX": "Australia", "T": "Japan", "L": "UK", "SA": "Brazil", "HK": "Hong Kong",
           "SW": "Switzerland", "PA": "France", "NZ": "New Zealand", "MX": "Mexico", "SI": "Singapore", "BK": "Thailand", "CO": "Denmark",
           "TW": "Taiwan", "MI": "Italy", "WA": "Poland", "MC": "Spain", "NS": "India", "AS": "Netherlands", "ST": "Sweden", "HE": "Finland",
           "OL": "Norway", "VI": "Austria", "BR": "Belgium", "IR": "Ireland", "LS": "Portugal", "SS": "China", "SZ": "China", "TA": "Israel"}
UNIVERSES = {
    "stocks":     {"label": "Indian Stocks", "bench": "^CRSLDX", "bench_name": "Nifty 500"},
    "india_etf":  {"label": "Indian ETFs", "bench": "^CRSLDX", "bench_name": "Nifty 500"},
    "global_etf": {"label": "Global ETFs", "bench": "^IXIC", "bench_name": "Nasdaq Composite"},
}


def page_list(var_name):
    text = open("index.html", encoding="utf-8").read()
    m = re.search(r"var\s+%s\s*=\s*(\[.*?\]);\s*\n" % var_name, text, re.S)
    if not m:
        raise RuntimeError("could not find %s inside index.html" % var_name)
    return json.loads(m.group(1))


def build_universe(uid):
    """[(yahoo ticker, display symbol, name, market/category)]"""
    out = []
    if uid == "stocks":
        from scan_dow_trend import load_symbols
        for sym, name in load_symbols():
            out.append((sym + ".NS", sym, name, "NSE"))
    elif uid == "india_etf":
        for a in page_list("TREE"):
            t = str(a.get("t", "")).strip().upper()
            if t:
                out.append((t + ".NS", t, a.get("sub") or t, str(a.get("cat") or a.get("group") or "ETF")))
    elif uid == "global_etf":
        for a in page_list("GLOBAL_ETFS"):
            t = str(a.get("t", "")).strip()
            if t:
                suf = t.rsplit(".", 1)[1] if "." in t else ""
                out.append((t, t, a.get("n", t), (MARKETS.get(suf, "Other") if suf else "US") + "|" + str(a.get("cat") or "")))
    seen, res = set(), []
    for u in out:
        if u[0] not in seen:
            seen.add(u[0]); res.append(u)
    return res


def run_streak(col, end):
    """number of consecutive True values of a boolean column ending at index `end`"""
    n = 0
    i = end
    while i >= 0 and col[i]:
        n += 1
        i -= 1
    return n


def scan_matrices(P, cal, uni):
    """From the signal matrices to one row per security that passes all three conditions on the last bar."""
    t = len(cal) - 1
    elig = P["cot"] & P["both"] & P["rrg"] & ~np.isnan(P["score_swing"])
    meta = {u[0]: u for u in uni}
    rows = []
    for k in np.nonzero(elig[t])[0]:
        sym = P["syms"][k]
        _, disp, name, grp = meta[sym]
        C = P["C"][:, k]
        prev = C[t - 1] if t > 0 else float("nan")
        rows.append(dict(
            sym=disp, yahoo=sym, name=name, group=grp, cmp=round(float(C[t]), 4), chg=round(float((C[t] / prev - 1) * 100), 2) if prev == prev and prev else None,
            score=round(float(P["score_swing"][t, k]), 2), exH=round(float(P["exH"][t, k]), 2), exL=round(float(P["exL"][t, k]), 2),
            R=round(float(P["R"][t, k]), 2), M=round(float(P["M"][t, k]), 2),
            days_all=run_streak(elig[:, k], t), days_cot=run_streak(P["cot"][:, k], t),
            since=str(cal[t - run_streak(elig[:, k], t) + 1].date())))
    rows.sort(key=lambda r: -r["score"])
    return rows, int(elig[t].sum())


def scan_universe(uid, G_bench=None):
    meta = UNIVERSES[uid]
    uni = build_universe(uid)
    print(f"\n===== BUY watchlist: {meta['label']} ({len(uni)} securities, benchmark {meta['bench_name']}) =====", flush=True)
    bser = G.bench(meta["bench"])
    frames, failed = G.download([u[0] for u in uni])
    cal = bser.index
    last_bench = cal[-1]
    # drop stale securities
    fresh = {s: df for s, df in frames.items() if (last_bench - df.index[-1]).days <= STALE_DAYS}
    stale = len(frames) - len(fresh)
    if len(fresh) < max(20, 0.3 * len(uni)):
        raise SystemExit("only %d of %d securities downloaded for %s - stopping so the old file is kept" % (len(fresh), len(uni), uid))
    P = G.prepare(fresh, bser, cal, perf_bench=bser, cash_px=None, meta=None)
    rows, n = scan_matrices(P, cal, uni)
    try:                                # raw strength data of EVERY security for the PORTFOLIO SCANNER tab
        import scan_strength
        sd = scan_strength.build(fresh, bser, cal, P, uni)
        sd.update(updated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), id=uid, label=meta["label"], bench=meta["bench_name"])
        sz = G.write_json(os.path.join(OUT_DIR, "strength_%s.json" % uid), sd)
        print(f"Strength data: {len(sd['rows'])} securities, {sz // 1024} KB", flush=True)
    except Exception as e:
        print("WARNING: strength data not written:", type(e).__name__, e, flush=True)
    out = dict(updated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), asof=str(last_bench.date()), id=uid, label=meta["label"],
               bench=meta["bench_name"], universe=len(uni), scanned=len(fresh), failed=failed, stale=stale, count=len(rows),
               new_today=sum(1 for r in rows if r["days_all"] == 1), rows=rows)
    path = os.path.join(OUT_DIR, "buy_watchlist_%s.json" % uid)
    size = G.write_json(path, out)
    print(f"Done {meta['label']}: scanned {len(fresh)} of {len(uni)} | {len(rows)} pass all three | {out['new_today']} new today | {size // 1024} KB", flush=True)
    return out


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
