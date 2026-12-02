#!/usr/bin/env python3
"""
Dorsey Wright relative strength (the "relative strength matrix").

Every security in a universe is compared with every other one. For a pair (A, B) a Point & Figure chart is drawn of the price RATIO A / B
(3-box reversal, 1% boxes by default). If that relative-strength chart is in a column of X's, A is outperforming B; in a column of O's, B is
outperforming A. A security's SCORE is the percentage of the other securities it is outperforming; the highest score is rank 1.

  stocks      every NSE stock in the stock list (the file the other scans read)
  india_etf   every Indian ETF in index.html (TREE)
  global_etf  every ETF in index.html (GLOBAL_ETFS, many exchanges; local-currency prices)

Writes data/dw_stocks.json, data/dw_india_etf.json, data/dw_global_etf.json:
  {"updated", "asof", "universe", "n", "box_pct", "reversal", "rows": [[symbol, name, score %, market, category], ...]}   sorted from the highest score down.
  (market and category come from the ETF lists in index.html; they are blank for stocks, which the page groups by NSE index and sector.)

The same run also writes the DW QUANT rank (data/dwq_stocks.json, dwq_india_etf.json, dwq_global_etf.json), the method of the "DW RS" sheet:
  RS      = price / benchmark price              (benchmark: Nifty 500 for Indian stocks and ETFs, Nasdaq Composite for global ETFs)
  ROC n   = RS now / RS n months ago - 1            for n = 1, 3, 6, 12  (counted back from the latest day, so the dates move forward every day;
                                                    a weekend or holiday takes the NEXT trading day)
  SCORE % = 40% x 12M ROC + 30% x 6M ROC + 20% x 3M ROC + 10% x 1M ROC
  {"updated", "asof", "universe", "benchmark", "n", "weights", "dates": {"1M": date used, ...}, "rows": [[symbol, name, score %, 1M ROC %, 3M ROC %, 6M ROC %, 12M ROC %, market, category], ...]}
The same run writes the RRG (relative rotation graph) data (data/rrg_stocks.json, rrg_india_etf.json, rrg_global_etf.json), on WEEKLY closes:
  RS          = price / benchmark price
  RS-Ratio    = 100 + z-score of the 10-week average of RS, over the last 26 weeks          (above 100: the relative trend is strong)
  RS-Momentum = 100 + z-score of the 4-week change in RS-Ratio, over the last 26 weeks      (above 100: the relative trend is speeding up)
  Quadrants: Leading (both above 100), Weakening (ratio above, momentum below), Lagging (both below), Improving (ratio below, momentum above).
  {"updated", "asof", "universe", "benchmark", "weeks": [last 13 week-end dates], "rows": [[symbol, name, market, category, [13 RS-Ratios], [13 RS-Momentums]], ...],
   "skipped": [[symbol, name, why it is not in the RRG], ...]}
  (The JdK RS-Ratio of the original RRG is a proprietary formula; this is the usual open approximation of it.)
Usage:  python scan_dw.py            (all three)       python scan_dw.py stocks india_etf
"""
import json, os, re, sys, time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None
try:
    from curl_cffi import requests as cffi_requests
    SESSION = cffi_requests.Session(impersonate="chrome")
except ImportError:
    SESSION = None

BOX_PCT = float(os.environ.get("DW_BOX_PCT", 1.0))          # box size of the ratio chart, in percent
REVERSAL = int(os.environ.get("DW_REVERSAL", 3))             # boxes needed to reverse a column
PERIOD = os.environ.get("DW_PERIOD", "2y")                   # daily history to download
MIN_BARS = int(os.environ.get("DW_MIN_BARS", 250))           # a security needs this many daily prices to be ranked
STALE_DAYS = int(os.environ.get("DW_STALE_DAYS", 7))         # a security whose last price is older than this (before the newest date) is left out
BLOCK = int(os.environ.get("DW_BLOCK", 1_500_000))           # pairs processed at a time (memory)
CHUNK = int(os.environ.get("DW_CHUNK", 100))
OUT_DIR = os.environ.get("DW_OUT_DIR", "data")
INDEX_FILE = os.environ.get("INDEX_FILE", "index.html")
UNIVERSES = {"stocks": "Indian Stocks", "india_etf": "Indian ETFs", "global_etf": "Global ETFs"}
MARKETS = {"TO": "Canada", "KS": "Korea", "NS": "India", "DE": "Germany", "AX": "Australia", "T": "Japan", "L": "UK", "SA": "Brazil", "HK": "Hong Kong",
           "SW": "Switzerland", "PA": "France", "NZ": "New Zealand", "MX": "Mexico", "SI": "Singapore", "BK": "Thailand", "CO": "Denmark",
           "TW": "Taiwan", "MI": "Italy", "WA": "Poland", "MC": "Spain"}
BENCH = {"stocks": ("^CRSLDX", "Nifty 500"), "india_etf": ("^CRSLDX", "Nifty 500"), "global_etf": ("^IXIC", "Nasdaq Composite")}
PERIODS = [("1M", 1), ("3M", 3), ("6M", 6), ("12M", 12)]     # calendar months
WEIGHTS = [float(x) for x in os.environ.get("DWQ_WEIGHTS", "10,20,30,40").split(",")]      # for 1M, 3M, 6M, 12M (percent)
RRG_SMOOTH = int(os.environ.get("RRG_SMOOTH", 10))      # weeks averaged in the RS line before it is normalised
RRG_ZWIN = int(os.environ.get("RRG_ZWIN", 26))          # weeks of history used for the z-scores
RRG_LAG = int(os.environ.get("RRG_LAG", 4))             # weeks over which the momentum (change in RS-Ratio) is measured
RRG_GAP_WEEKS = int(os.environ.get("RRG_GAP_WEEKS", 3))  # a thinly traded security may miss up to this many weeks in a row; its last price is carried across them
RRG_TAIL = int(os.environ.get("RRG_TAIL", 12))          # weeks of tail kept (the file holds RRG_TAIL + 1 points per security)


# ============================================================ the Dorsey Wright calculation
PROBLEMS = []                                   # anything that went wrong; the run ends with an error code if this is not empty


def problem(msg):
    print("!! " + msg, flush=True)
    PROBLEMS.append(msg)


def _clean(o):
    """Make a structure safe for strict JSON: NaN / infinity become null, numpy numbers become plain numbers, odd objects become text."""
    if o is None or isinstance(o, (bool, str)):
        return o
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, int):
        return o
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return str(o)


def write_json(path, obj):
    """Writes strict JSON (a browser rejects NaN) and reads it back to prove the file is valid."""
    text = json.dumps(_clean(obj), separators=(",", ":"), allow_nan=False)
    json.loads(text)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)
    return os.path.getsize(path)


def pair_blocks(n, block):
    """index arrays (I, J) of every pair i < j, in blocks of at most `block` pairs"""
    i = 0
    while i < n - 1:
        cnt, i1 = 0, i
        while i1 < n - 1 and cnt + (n - 1 - i1) <= block:
            cnt += n - 1 - i1
            i1 += 1
        if i1 == i:
            i1 = i + 1
        rows = np.arange(i, i1)
        lens = n - 1 - rows
        total = int(lens.sum())
        I = np.repeat(rows, lens).astype(np.int32)
        starts = np.concatenate(([0], np.cumsum(lens)))[:-1]
        J = (np.arange(total) - np.repeat(starts, lens) + I + 1).astype(np.int32)
        yield I, J
        i = i1


def pf_state(L, I, J, box_pct, rev):
    """Final column of the P&F chart of ratio i/j for every pair: +1 = X (i outperforming), -1 = O, 0 = no column yet.
    L is (T, N) of log prices, NaN where a security has no price."""
    T = L.shape[0]
    inv = 1.0 / np.log1p(box_pct / 100.0)
    m = len(I)
    d = np.zeros(m, np.int8)
    ext = np.zeros(m, np.int64)             # top of an X column / bottom of an O column (in boxes)
    base = np.zeros(m, np.int64)            # the box where the chart started
    hasb = np.zeros(m, bool)
    for t in range(T):
        row = L[t]
        xi, xj = row[I], row[J]
        valid = np.isfinite(xi) & np.isfinite(xj)
        if not valid.any():
            continue
        fb = np.floor(np.where(valid, (xi - xj) * inv, 0.0)).astype(np.int64)
        init = valid & ~hasb
        base = np.where(init, fb, base)
        hasb |= valid
        und = valid & hasb & (d == 0) & ~init
        mx = valid & (d == 1)
        mo = valid & (d == -1)
        up = und & (fb >= base + 1)
        dn = und & (fb <= base - 1)
        x_ext = mx & (fb > ext)
        x_flip = mx & ~x_ext & (fb <= ext - rev)
        o_ext = mo & (fb < ext)
        o_flip = mo & ~o_ext & (fb >= ext + rev)
        ext = np.where(up | dn | x_ext | x_flip | o_ext | o_flip, fb, ext)
        d = np.where(up | o_flip, 1, np.where(dn | x_flip, -1, d)).astype(np.int8)
    return d


def dw_scores(L, box_pct=BOX_PCT, rev=REVERSAL, block=BLOCK):
    """Score % of every column of L: the share of the other securities it outperforms (a pair with no column yet counts half each)."""
    n = L.shape[1]
    wins = np.zeros(n)
    for I, J in pair_blocks(n, block):
        d = pf_state(L, I, J, box_pct, rev)
        r = np.where(d == 1, 1.0, np.where(d == -1, 0.0, 0.5))
        wins += np.bincount(I, weights=r, minlength=n) + np.bincount(J, weights=1.0 - r, minlength=n)
    return wins / (n - 1) * 100.0 if n > 1 else wins


# ============================================================ universes and data
def page_list(var_name):
    text = open(INDEX_FILE, encoding="utf-8").read()
    m = re.search(r"var\s+%s\s*=\s*(\[.*?\]);\s*\n" % var_name, text, re.S)
    if not m:
        raise RuntimeError("could not find %s inside index.html" % var_name)
    return json.loads(m.group(1))


def build_universe(uid):
    """([(yahoo ticker, display symbol, name)], {symbol: (market, category)}).  Stocks have no market / category here: the page groups them by NSE index and sector."""
    out, meta = [], {}
    if uid == "stocks":
        from scan_dow_trend import load_symbols
        out = [(sym + ".NS", sym, name) for sym, name in load_symbols()]
    elif uid == "india_etf":
        for a in page_list("TREE"):
            t = str(a.get("t", "")).strip().upper()
            if t:
                out.append((t + ".NS", t, a.get("sub") or t))
                meta[t] = ("India", a.get("cat") or "Other")
    elif uid == "global_etf":
        for a in page_list("GLOBAL_ETFS"):
            t = str(a.get("t", "")).strip()
            if t:
                out.append((t, t, a.get("n", t)))
                suf = t.rsplit(".", 1)[1] if "." in t else ""
                meta[t] = (MARKETS.get(suf, "Other") if suf else "US", a.get("cat") or "Other")
    seen, res = set(), []
    for u in out:
        if u[0] not in seen:
            seen.add(u[0])
            res.append(u)
    return res, meta


def close_of(data, ticker):
    cols = data.columns
    if isinstance(cols, pd.MultiIndex):
        if ticker in list(cols.get_level_values(0)):
            return data[ticker]["Close"]
        close = data["Close"]
        return close.iloc[:, 0] if hasattr(close, "columns") else close
    return data["Close"]


RATE_WAITS = (20, 60, 150)       # seconds to wait before attempts 2, 3, 4 - a Yahoo "Too Many Requests" cooldown lasts minutes, not seconds


def download(tickers, tries=4):
    kw = dict(period=PERIOD, interval="1d", group_by="ticker", auto_adjust=True, threads=(SESSION is None), progress=False)
    if SESSION is not None:
        kw["session"] = SESSION
    for attempt in range(tries):
        try:
            data = yf.download(tickers, **kw)
            if data is not None and len(data):
                return data
            print(f"  download attempt {attempt + 1} gave no data (Yahoo is probably limiting the requests)", flush=True)
        except Exception as e:
            print(f"  download attempt {attempt + 1} failed: {type(e).__name__}", flush=True)
        if attempt < tries - 1:
            wait = RATE_WAITS[min(attempt, len(RATE_WAITS) - 1)]
            print(f"  waiting {wait}s before trying again", flush=True)
            time.sleep(wait)
    return None


def lookback_row(index, end, months, max_gap_days=7):
    """Row of the first trading day on or AFTER (end - months): a weekend or a holiday takes the next trading day.
    None when the data does not reach back that far."""
    target = end - pd.DateOffset(months=months)
    i = int(index.searchsorted(target, side="left"))
    if i >= len(index) or (index[i] - target).days > max_gap_days:
        return None
    return i


def roc_rows(df, bser, rows):
    """ROC of the RS line (price / benchmark) from the given rows to the last row, in %, for every column of df (rows: one per period)."""
    rs_now = df.iloc[-1] / bser.iloc[-1]
    roc = pd.DataFrame(index=df.columns, columns=[p for p, _ in PERIODS], dtype=float)
    for (name, _), i in zip(PERIODS, rows):
        if i is None or not np.isfinite(bser.iloc[i]) or bser.iloc[i] <= 0:
            roc[name] = np.nan
            continue
        roc[name] = (rs_now / (df.iloc[i] / bser.iloc[i]) - 1.0) * 100.0
    return roc


def roc_table(df, bench):
    """ROC of the relative strength line over 1, 3, 6 and 12 calendar months back from the last date (it moves forward every day)."""
    end = df.index[-1]
    bser = bench.reindex(df.index).ffill()
    rows = [lookback_row(df.index, end, m) for _, m in PERIODS]
    return roc_rows(df, bser, rows), rows


def _z(x, w):
    return (x - x.rolling(w).mean()) / x.rolling(w).std()


def rrg_values(wk, bench_wk, smooth=RRG_SMOOTH, zwin=RRG_ZWIN, lag=RRG_LAG):
    """RS-Ratio and RS-Momentum on weekly closes. wk: weeks x securities; bench_wk: weeks. Returns two frames of the same shape."""
    rs = wk.div(bench_wk, axis=0) * 100.0
    ratio = 100.0 + _z(rs.rolling(smooth).mean(), zwin)
    mom = 100.0 + _z(ratio - ratio.shift(lag), zwin)
    return ratio, mom


def weekly(df, bser):
    """Weekly closes (the last close of each week) of df and the benchmark, and the date of the last trading day of each week."""
    wk = df.resample("W-FRI").last().ffill(limit=RRG_GAP_WEEKS)
    bw = bser.reindex(df.index).ffill().resample("W-FRI").last().ffill(limit=RRG_GAP_WEEKS)
    last_day = df.index.to_series().resample("W-FRI").last()
    keep = wk.index[wk.notna().any(axis=1)]
    return wk.loc[keep], bw.loc[keep], last_day.loc[keep]


def quant_scores(roc, weights=WEIGHTS):
    """Score % = the weighted sum of the four ROCs (weights for 1M, 3M, 6M, 12M); only securities with all four are scored."""
    ok = roc.dropna()
    w = np.array(weights[:ok.shape[1]], float) / 100.0
    return (ok * w).sum(axis=1)


def _bench_from(data, ticker):
    ser = close_of(data, ticker).dropna()
    ix = pd.DatetimeIndex(ser.index)
    ser = pd.Series(ser.to_numpy(float), index=(ix.tz_localize(None) if ix.tz is not None else ix).normalize())
    return ser[~ser.index.duplicated(keep="last")]


def bench_series(ticker, newest=None, min_rows=300):
    """The benchmark index, tried three ways (the plain call the COT scans use, the browser-like session, and Ticker.history).
    Raises with every reason if none works, or if the data is too short or older than the prices it is compared with."""
    reasons = []
    for how in ("plain", "session", "history"):
        if how == "session" and SESSION is None:
            continue
        for attempt in range(2):
            try:
                if how == "history":
                    h = yf.Ticker(ticker, session=SESSION).history(period=PERIOD, interval="1d", auto_adjust=True) if SESSION is not None else yf.Ticker(ticker).history(period=PERIOD, interval="1d", auto_adjust=True)
                    ser = _bench_from(h, ticker)
                else:
                    kw = dict(period=PERIOD, interval="1d", auto_adjust=True, progress=False)
                    if how == "session":
                        kw["session"] = SESSION
                    data = yf.download(ticker, **kw)
                    if data is None or not len(data):
                        raise RuntimeError("Yahoo returned no rows")
                    ser = _bench_from(data, ticker)
                if len(ser) < min_rows:
                    raise RuntimeError(f"only {len(ser)} daily rows")
                if newest is not None and (newest - ser.index.max()).days > STALE_DAYS:
                    raise RuntimeError(f"the data stops on {ser.index.max().date()}, but the prices go to {newest.date()}")
                print(f"  benchmark {ticker}: {len(ser)} days to {ser.index.max().date()} (method: {how})", flush=True)
                return ser
            except Exception as e:
                reasons.append(f"{how}: {type(e).__name__}: {e}")
                time.sleep(3 * (attempt + 1))
    raise RuntimeError("; ".join(reasons))


def _take(data, part, series, dropped):
    """Moves the prices of one downloaded batch into `series`; whatever is missing goes into `dropped` with its reason."""
    for ysym, sym, name in part:
        dropped.pop(sym, None)
        try:
            s = close_of(data, ysym).dropna()
        except Exception:
            dropped[sym] = f"Yahoo has no price data for {ysym}"
            continue
        if len(s) >= MIN_BARS:
            ix = pd.DatetimeIndex(s.index)
            s = pd.Series(s.to_numpy(float), index=(ix.tz_localize(None) if ix.tz is not None else ix).normalize())
            series[sym] = s[~s.index.duplicated(keep="last")]
        elif len(s) == 0:
            dropped[sym] = f"Yahoo has no price data for {ysym}"
        else:
            dropped[sym] = f"only {len(s)} daily prices on Yahoo (needs {MIN_BARS})"


def load_prices(uni):
    """({symbol: daily closes}, {symbol: reason it was left out}).
    A batch Yahoo refuses (rate limit) is retried after a cool-down, and every batch that still failed gets one more try at the end."""
    series, dropped, failed_parts = {}, {}, []
    t_start = time.time()
    consecutive = 0
    for i in range(0, len(uni), CHUNK):
        part = uni[i:i + CHUNK]
        print(f"  downloading {i + 1}-{i + len(part)} of {len(uni)}  ({(time.time() - t_start) / 60:.1f} min so far, {len(series)} usable so far)", flush=True)
        data = download([u[0] for u in part])
        if data is None:
            print("   chunk gave no data", flush=True)
            failed_parts.append(part)
            for ysym, sym, name in part:
                dropped[sym] = "the price download for its batch failed (Yahoo gave no data); it is tried again at the next run"
            consecutive += 1
            cool = min(300, 90 * consecutive)
            print(f"   cooling down {cool}s", flush=True)
            time.sleep(cool)
            continue
        consecutive = 0
        _take(data, part, series, dropped)
        time.sleep(2.0)
    if failed_parts:
        print(f"  second try for {len(failed_parts)} failed batch(es) after a 4 minute cool-down", flush=True)
        time.sleep(240)
        for part in failed_parts:
            data = download([u[0] for u in part], tries=3)
            if data is not None:
                _take(data, part, series, dropped)
            time.sleep(5.0)
    print(f"  download finished in {(time.time() - t_start) / 60:.1f} min: {len(series)} of {len(uni)} securities have enough history", flush=True)
    return series, dropped


def make_rrg(df, bser, names, mc, label, bname, stamp, newest, skipped):
    """The RRG file contents for one list of securities. df: daily closes (days x securities), bser: the benchmark's daily closes,
    names: {symbol: name}, mc: symbol -> [market, category], skipped: {symbol: reason} (securities already left out earlier; this adds the ones that
    still have no point). Shared by the stocks / ETFs run and by the Nifty indices run, so every list uses the same calculation."""
    wk, bw, last_day = weekly(df, bser)
    ratio, mom = rrg_values(wk, bw)
    n_pts = RRG_TAIL + 1
    r_t, m_t = ratio.iloc[-n_pts:], mom.iloc[-n_pts:]
    ok_cols = [c for c in wk.columns if np.isfinite(r_t[c].iloc[-1]) and np.isfinite(m_t[c].iloc[-1])]
    need = (RRG_SMOOTH - 1) + (RRG_ZWIN - 1) + RRG_LAG + (RRG_ZWIN - 1) + 1       # weeks of unbroken prices behind the latest point
    for c in wk.columns:
        if c in ok_cols:
            continue
        have = int(wk[c].notna().sum())
        if have < need:
            skipped[c] = f"only {have} weeks of price history (the RRG needs {need})"
        else:
            missing = int(wk[c].iloc[-need:].isna().sum())
            skipped[c] = f"its weekly prices have gaps ({missing} weeks without a price in the last {need}; short gaps of up to {RRG_GAP_WEEKS} weeks are bridged)"
    if len(ok_cols) < 5:
        raise RuntimeError(f"only {len(ok_cols)} securities have {need}+ weeks of unbroken history ({len(wk)} weeks of data)")
    fmt = lambda v: None if not np.isfinite(v) else round(float(v), 2)
    g_rows = sorted(([c, names.get(c, c)] + mc(c) + [[fmt(v) for v in r_t[c]], [fmt(v) for v in m_t[c]]] for c in ok_cols), key=lambda r: r[0])
    weeks = [str(d.date()) for d in last_day.iloc[-n_pts:]]
    done = {r[0] for r in g_rows}
    return {"updated": stamp, "asof": str(newest.date()), "universe": label, "benchmark": bname, "n": len(g_rows),
            "params": {"smooth": RRG_SMOOTH, "zwin": RRG_ZWIN, "lag": RRG_LAG, "need_weeks": need}, "weeks": weeks, "rows": g_rows,
            "skipped": sorted(([c, names.get(c, c), why] for c, why in skipped.items() if c not in done), key=lambda r: r[0])}


def make_dwq(df, bser, names, mc, label, bname, stamp, newest):
    """The DW quant file contents (the "DW RS" sheet): score = weighted ROC of price / benchmark over 1, 3, 6 and 12 months."""
    roc, rows = roc_table(df, bser)
    sc = quant_scores(roc)
    used = {p: (str(df.index[i].date()) if i is not None else None) for (p, _), i in zip(PERIODS, rows)}
    q_rows = sorted(([c, names.get(c, c), round(float(sc[c]), 2)] + [round(float(roc.loc[c, p]), 2) for p, _ in PERIODS] + mc(c) for c in sc.index), key=lambda r: (-r[2], r[0]))
    if len(q_rows) < 5:
        raise RuntimeError(f"only {len(q_rows)} securities could be scored")
    return {"updated": stamp, "asof": str(newest.date()), "universe": label, "benchmark": bname, "n": len(q_rows),
            "periods": [p for p, _ in PERIODS], "weights": WEIGHTS, "dates": used, "rows": q_rows}


def make_dw(df, names, mc, label, stamp, newest):
    """The Point & Figure file contents: every security against every other, score = share of the others it beats."""
    t0 = time.time()
    score = dw_scores(np.log(df.to_numpy(float)))
    print(f"  Point & Figure scored in {time.time() - t0:.0f}s", flush=True)
    rows = sorted(([c, names.get(c, c), round(float(sc_), 2)] + mc(c) for c, sc_ in zip(df.columns, score)), key=lambda r: (-r[2], r[0]))
    return {"updated": stamp, "asof": str(newest.date()), "universe": label, "n": len(rows), "box_pct": BOX_PCT, "reversal": REVERSAL, "rows": rows}


def build_one(uid):
    label = UNIVERSES[uid]
    print(f"\n===== {label} =====", flush=True)
    uni, meta = build_universe(uid)
    names = {u[1]: str(u[2]) if u[2] is not None and u[2] == u[2] else u[1] for u in uni}
    print("Universe:", len(uni))
    series, skipped = load_prices(uni)
    if len(series) < 30:
        raise RuntimeError(f"too little price data came back ({len(series)} securities)")
    df = pd.DataFrame(series).sort_index()
    newest = df.index.max()
    last_valid = df.apply(lambda c: c.last_valid_index())
    keep = [c for c in df.columns if (newest - last_valid[c]).days <= STALE_DAYS and df[c].notna().sum() >= MIN_BARS]
    for c in df.columns:
        if c not in keep:
            skipped[c] = f"its last price is {(newest - last_valid[c]).days} days old (it last traded on {last_valid[c].date()})"
    df = df[keep].ffill(limit=5)
    print("Ranked securities:", len(keep), "| days:", len(df), "|", df.index[0].date(), "to", df.index[-1].date(), flush=True)
    mc = lambda c: list(meta.get(c, ("", "")))                      # [market, category] (blank for stocks)
    ist = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    stamp = ist.strftime("%d %b %Y, %H:%M IST")
    bt, bname = BENCH[uid]
    bser = None
    try:
        bser = bench_series(bt, newest)
    except Exception as e:
        problem(f"{label}: the benchmark {bname} ({bt}) could not be used, so the DW quant rank and the RRG were NOT made. {e}")
    if bser is not None:
        # ---- the DW quant rank (the "DW RS" sheet) ----
        try:
            payload = make_dwq(df, bser, names, mc, label, bname, stamp, newest)
            size = write_json(os.path.join(OUT_DIR, f"dwq_{uid}.json"), payload)
            print(f"Done DW quant {label}: {payload['n']} ranked vs {bname} | top: {', '.join(r[0] + ' ' + str(r[2]) for r in payload['rows'][:3])} | {size // 1024} KB", flush=True)
        except Exception as e:
            problem(f"{label}: DW quant failed: {type(e).__name__}: {e}")
        # ---- the RRG (relative rotation graph) ----
        try:
            payload = make_rrg(df, bser, names, mc, label, bname, stamp, newest, skipped)
            size = write_json(os.path.join(OUT_DIR, f"rrg_{uid}.json"), payload)
            print(f"Done RRG {label}: {payload['n']} securities, {len(payload['weeks'])} weeks ({payload['weeks'][0]} to {payload['weeks'][-1]}) vs {bname} | {size // 1024} KB", flush=True)
        except Exception as e:
            problem(f"{label}: RRG failed: {type(e).__name__}: {e}")
    # ---- the Point & Figure matrix: the slowest part, so it comes last ----
    try:
        payload = make_dw(df, names, mc, label, stamp, newest)
        size = write_json(os.path.join(OUT_DIR, f"dw_{uid}.json"), payload)
        print(f"Done Point & Figure {label}: {payload['n']} ranked | top: {', '.join(r[0] + ' ' + str(r[2]) for r in payload['rows'][:3])} | {size // 1024} KB", flush=True)
    except Exception as e:
        problem(f"{label}: Point & Figure failed: {type(e).__name__}: {e}")


def main(argv=None):
    if yf is None:
        raise SystemExit("yfinance is not installed")
    ids = [a for a in (argv if argv is not None else sys.argv[1:]) if a in UNIVERSES] or list(UNIVERSES)
    del PROBLEMS[:]
    for uid in ids:
        try:
            build_one(uid)
        except Exception as e:
            problem(f"{UNIVERSES[uid]} failed completely: {type(e).__name__}: {e}")
    print("\n===== Summary =====")
    for uid in ids:
        files = [f for f in (f"dw_{uid}.json", f"dwq_{uid}.json", f"rrg_{uid}.json") if os.path.exists(os.path.join(OUT_DIR, f))]
        print(f"  {UNIVERSES[uid]:14s} files written now: {', '.join(files) or 'none'}")
    if PROBLEMS:
        print(f"\n{len(PROBLEMS)} problem(s):")
        for m in PROBLEMS:
            print("  -", m)
        sys.exit(1)                                  # the job turns red, so a missing file is never hidden behind a green tick


if __name__ == "__main__":
    main()
