#!/usr/bin/env python3
"""
Breakout scanners for the SCANNER tab (Indian stocks, Indian ETFs, Global ETFs). One download, five scans:
  hi    fresh breakout above the previous 52-week high   daily Close > the highest Close of the previous 252 bars (and, like the Chartink screen, of the previous 365 bars)
  ath   fresh all-time-high breakout                       daily Close > the highest Close of ALL earlier bars (history from 2000 or the listing date)
  bb    Bollinger band breakout                            daily Close > Upper Bollinger band (20, 2)
  vol   volume breakout                                    daily Volume > the highest Volume of the previous 60 bars
  candle candlestick patterns                              single / double / triple candle patterns, bullish and bearish
  x     EMA crossover: fast EMA (5,10,20,50,100) crossing slow EMA (10,20,50,100,200), golden (up) or death (down)
  mr    mean reversion: % distance of the close from its 20/50/100/200 SMA or EMA (stretched up = overbought, down = oversold)
  st    Supertrend (10, 3): bullish / bearish, bars since the last flip, band level
  rb    range breakout: Close > highest close of the previous 20/50/60/100/200/252 bars (Chartink: Close > 1 day ago Max(60, Close))
"Fresh" = the FIRST bar of a breakout (the previous bar did not already satisfy the condition). Every signal of the last 10 bars is kept, with how many bars ago it happened.
Writes data/breakouts_<universe>.json.   Usage: python scan_breakouts.py stocks india_etf     or     python scan_breakouts.py global_etf
"""
import json, os, sys
from datetime import datetime, timezone

os.environ.setdefault("GMP_DOWNLOAD_FROM", "2000-01-01")          # the all-time-high scan needs the full history; set before the engine is imported

import numpy as np
import pandas as pd

import scan_global_mp as G
import scan_buy_watchlist as B

OUT_DIR = os.environ.get("BRK_OUT_DIR", "data")
LOOKBACK_DAYS = 10            # signals of the last N bars are kept
CANDLE_DAYS = 5
RB_PERIODS = (20, 50, 60, 100, 200, 252)
EMA_PERIODS = (5, 10, 20, 50, 100, 200)
EMA_PAIRS = [(f, sl) for f in (5, 10, 20, 50, 100) for sl in (10, 20, 50, 100, 200) if f < sl]
MR_PERIODS = (20, 50, 100, 200)
STALE_DAYS = 7
UNIVERSES = B.UNIVERSES


# ---------------------------------------------------------------- helpers
def _f(v, d=2):
    return None if v is None or not np.isfinite(v) else round(float(v), d)


def fresh_bars(cond):
    """boolean array: bars where `cond` is true and was false on the bar before"""
    prev = np.concatenate([[False], cond[:-1]])
    return cond & ~prev


def latest_fresh(cond, n, days=LOOKBACK_DAYS):
    """index of the most recent fresh bar within the last `days` bars, or -1"""
    fb = fresh_bars(cond)
    lo = max(0, n - days)
    idx = np.nonzero(fb[lo:])[0]
    return int(lo + idx[-1]) if len(idx) else -1


# ---------------------------------------------------------------- candlestick patterns
def candle_patterns(O, H, L, C):
    """-> {pattern id: boolean array (True on the bar where the pattern COMPLETES)}"""
    n = len(C)
    body = np.abs(C - O)
    rng = np.maximum(H - L, 1e-12)
    top, bot = np.maximum(O, C), np.minimum(O, C)
    up_w, lo_w = H - top, bot - L
    bull, bear = C > O, C < O
    avgb = pd.Series(body).shift(1).rolling(10, min_periods=5).mean().to_numpy()
    longb = body >= np.nan_to_num(avgb, nan=np.inf)

    def sh(a, k):                                         # value k bars earlier
        out = np.full(n, np.nan)
        if k < n:
            out[k:] = a[:n - k]
        return out

    def down(k):                                          # prior 5-bar decline measured before the pattern's first candle (k bars back)
        return sh(C, k) < sh(C, k + 5)

    def upt(k):
        return sh(C, k) > sh(C, k + 5)

    tol = 0.1 * np.nan_to_num(pd.Series(rng).shift(1).rolling(10, min_periods=5).mean().to_numpy(), nan=0)
    R = {}
    small = body <= 0.35 * rng
    # ---- single candles
    R["hammer"] = small & (lo_w >= 2 * body) & (up_w <= 0.15 * rng) & down(1) & (body > 0)
    R["inv_hammer"] = small & (up_w >= 2 * body) & (lo_w <= 0.15 * rng) & down(1) & (body > 0)
    R["bull_marubozu"] = bull & (body >= 0.9 * rng) & longb
    R["dragonfly"] = (body <= 0.1 * rng) & (lo_w >= 0.6 * rng) & (up_w <= 0.1 * rng) & down(1)
    R["shooting_star"] = small & (up_w >= 2 * body) & (lo_w <= 0.15 * rng) & upt(1) & (body > 0)
    R["hanging_man"] = small & (lo_w >= 2 * body) & (up_w <= 0.15 * rng) & upt(1) & (body > 0)
    R["bear_marubozu"] = bear & (body >= 0.9 * rng) & longb
    R["gravestone"] = (body <= 0.1 * rng) & (up_w >= 0.6 * rng) & (lo_w <= 0.1 * rng) & upt(1)
    # ---- two candles (previous = p)
    pO, pC, pH, pL, pb = sh(O, 1), sh(C, 1), sh(H, 1), sh(L, 1), sh(body, 1)
    pbull, pbear, plong = pC > pO, pC < pO, sh(longb.astype(float), 1) > 0
    R["bull_engulfing"] = pbear & bull & (O <= pC) & (C >= pO) & (body > pb) & down(2)
    R["bear_engulfing"] = pbull & bear & (O >= pC) & (C <= pO) & (body > pb) & upt(2)
    R["piercing"] = pbear & plong & bull & (O < pC) & (C > (pO + pC) / 2) & (C < pO) & down(2)
    R["dark_cloud"] = pbull & plong & bear & (O > pC) & (C < (pO + pC) / 2) & (C > pO) & upt(2)
    R["bull_harami"] = pbear & plong & bull & (O >= pC) & (C <= pO) & (body < pb) & down(2)
    R["bear_harami"] = pbull & plong & bear & (O <= pC) & (C >= pO) & (body < pb) & upt(2)
    R["tweezer_bottom"] = pbear & bull & (np.abs(L - pL) <= tol) & down(2)
    R["tweezer_top"] = pbull & bear & (np.abs(H - pH) <= tol) & upt(2)
    # ---- three candles (c1 = two bars back, c2 = one bar back)
    O1, C1, H1, L1, b1 = sh(O, 2), sh(C, 2), sh(H, 2), sh(L, 2), sh(body, 2)
    O2, C2, b2, bu2, be2 = sh(O, 1), sh(C, 1), sh(body, 1), sh(bull.astype(float), 1) > 0, sh(bear.astype(float), 1) > 0
    l1 = sh(longb.astype(float), 2) > 0
    R["morning_star"] = (C1 < O1) & l1 & (np.maximum(O2, C2) < C1) & (b2 <= 0.4 * b1) & bull & (C > (O1 + C1) / 2) & down(3)
    R["evening_star"] = (C1 > O1) & l1 & (np.minimum(O2, C2) > C1) & (b2 <= 0.4 * b1) & bear & (C < (O1 + C1) / 2) & upt(3)
    R["three_white"] = (C1 > O1) & bu2 & bull & (C2 > C1) & (C > C2) & (O2 > O1) & (O2 < C1) & (O > O2) & (O < C2) & l1 & (sh(up_w, 2) <= 0.3 * b1) & (sh(up_w, 1) <= 0.3 * b2) & (up_w <= 0.3 * body)
    R["three_black"] = (C1 < O1) & be2 & bear & (C2 < C1) & (C < C2) & (O2 < O1) & (O2 > C1) & (O < O2) & (O > C2) & l1 & (sh(lo_w, 2) <= 0.3 * b1) & (sh(lo_w, 1) <= 0.3 * b2) & (lo_w <= 0.3 * body)
    R["three_inside_up"] = (C1 < O1) & l1 & bu2 & (O2 >= C1) & (C2 <= O1) & (b2 < b1) & bull & (C > O1) & down(3)
    R["three_inside_down"] = (C1 > O1) & l1 & be2 & (O2 <= C1) & (C2 >= O1) & (b2 < b1) & bear & (C < O1) & upt(3)
    return {k: np.nan_to_num(v, nan=0).astype(bool) for k, v in R.items()}


# bias, candles, label  (add new patterns here and in candle_patterns; the page lists whatever is in this table)
PATTERNS = [
    ("hammer", "bullish", 1, "Hammer"), ("inv_hammer", "bullish", 1, "Inverted Hammer"), ("bull_marubozu", "bullish", 1, "Bullish Marubozu"), ("dragonfly", "bullish", 1, "Dragonfly Doji"),
    ("bull_engulfing", "bullish", 2, "Bullish Engulfing"), ("piercing", "bullish", 2, "Piercing Line"), ("bull_harami", "bullish", 2, "Bullish Harami"), ("tweezer_bottom", "bullish", 2, "Tweezer Bottom"),
    ("morning_star", "bullish", 3, "Morning Star"), ("three_white", "bullish", 3, "Three White Soldiers"), ("three_inside_up", "bullish", 3, "Three Inside Up"),
    ("shooting_star", "bearish", 1, "Shooting Star"), ("hanging_man", "bearish", 1, "Hanging Man"), ("bear_marubozu", "bearish", 1, "Bearish Marubozu"), ("gravestone", "bearish", 1, "Gravestone Doji"),
    ("bear_engulfing", "bearish", 2, "Bearish Engulfing"), ("dark_cloud", "bearish", 2, "Dark Cloud Cover"), ("bear_harami", "bearish", 2, "Bearish Harami"), ("tweezer_top", "bearish", 2, "Tweezer Top"),
    ("evening_star", "bearish", 3, "Evening Star"), ("three_black", "bearish", 3, "Three Black Crows"), ("three_inside_down", "bearish", 3, "Three Inside Down"),
]
PID = {p[0]: i for i, p in enumerate(PATTERNS)}


# ---------------------------------------------------------------- one security
def scan_one(df):
    n = len(df)
    C = df["Close"].to_numpy(float)
    V = df["Volume"].to_numpy(float) if "Volume" in df.columns else np.zeros(n)
    O = df["Open"].to_numpy(float) if "Open" in df.columns else C
    H, L = df["High"].to_numpy(float), df["Low"].to_numpy(float)
    t = n - 1
    s = pd.Series(C)
    vs = pd.Series(V)
    av20 = vs.shift(1).rolling(20, min_periods=10).mean().to_numpy()
    vr = np.where(av20 > 0, V / np.where(av20 > 0, av20, 1), np.nan)
    chg = np.concatenate([[np.nan], (C[1:] / C[:-1] - 1) * 100])
    res = dict(c=_f(C[t], 4), ch=_f(chg[t]), av=int(np.nan_to_num(np.nanmean(V[-20:]), nan=0)))

    def rec(f, lv):                                       # the numbers every breakout row carries: bars ago, level, % above level then, % above level now, volume x, day change
        return [t - f, _f(lv[f], 4), _f((C[f] / lv[f] - 1) * 100), _f((C[t] / lv[f] - 1) * 100), _f(vr[f]), _f(chg[f])]

    out = {}
    # 52-week high (252 bars) and the 365-bar version of the Chartink screen
    hi = {}
    for key, win, minp in (("a", 252, 200), ("b", 365, 300)):
        lv = s.shift(1).rolling(win, min_periods=minp).max().to_numpy()
        cond = np.nan_to_num(C > lv, nan=0).astype(bool)
        f = latest_fresh(cond, n)
        if f >= 0:
            hi[key] = rec(f, lv)
    if hi:
        out["hi"] = hi
    # all-time high
    lv = s.shift(1).expanding(min_periods=252).max().to_numpy()
    cond = np.nan_to_num(C > lv, nan=0).astype(bool)
    f = latest_fresh(cond, n)
    if f >= 0:
        r = rec(f, lv)
        prev_i = int(np.argmax(C[:f])) if f > 0 else 0
        r.append(str(df.index[prev_i].date()))
        r.append(round((f - prev_i) / 252.0, 1))
        out["ath"] = r
    # Bollinger band breakout (20, 2)
    ma = s.rolling(20).mean().to_numpy()
    sd = s.rolling(20).std(ddof=0).to_numpy()
    upper, lower = ma + 2 * sd, ma - 2 * sd
    cond = np.nan_to_num(C > upper, nan=0).astype(bool)
    f = latest_fresh(cond, n)
    if f >= 0:
        bw = (upper - lower) / np.where(ma != 0, ma, np.nan) * 100
        base = pd.Series(bw).shift(1)
        rk = (base.rolling(120, min_periods=60).apply(lambda a: (a[:-1] < a[-1]).mean() if len(a) > 1 else np.nan, raw=True)).to_numpy()
        pb = (C[f] - lower[f]) / (upper[f] - lower[f]) if upper[f] != lower[f] else np.nan
        sq = bool(np.isfinite(rk[f]) and rk[f] <= 0.25)       # the bands were in the tightest quarter of the last 120 bars just before the breakout
        out["bb"] = [t - f, _f(upper[f], 4), _f((C[f] / upper[f] - 1) * 100), _f((C[t] / upper[t] - 1) * 100) if np.isfinite(upper[t]) else None, _f(vr[f]), _f(chg[f]), _f(pb), _f(bw[f - 1] if f > 0 else np.nan), int(sq)]
    # volume breakout: volume above the highest volume of the previous 60 bars
    if np.nansum(V[-60:]) > 0:
        pm = vs.shift(1).rolling(60, min_periods=40).max().to_numpy()
        cond = np.nan_to_num((V > pm) & (V > 0), nan=0).astype(bool)
        f = latest_fresh(cond, n)
        if f >= 0:
            out["vol"] = [t - f, int(V[f]), _f(vr[f]), _f(V[f] / pm[f]), _f(chg[f]), int(C[f] > C[f - 1]) if f > 0 else 0, _f((C[t] / C[f] - 1) * 100)]
    # range breakout (Chartink method): Close > the highest close of the previous N bars
    rb = {}
    for N in RB_PERIODS:
        lv = s.shift(1).rolling(N, min_periods=int(N * 0.8)).max().to_numpy()
        cond = np.nan_to_num(C > lv, nan=0).astype(bool)
        f = latest_fresh(cond, n)
        if f >= 0:
            rb[str(N)] = rec(f, lv)
    if rb:
        out["rb"] = rb
    # EMA crossover (golden = fast crosses above slow, death = fast crosses below slow) in the last LOOKBACK_DAYS bars
    ema = {p: s.ewm(span=p, adjust=False).mean().to_numpy().copy() for p in EMA_PERIODS}
    for p in ema:
        ema[p][:p] = np.nan                                # the first bars of an EMA are not reliable
    xs = {}
    for fa, sl in EMA_PAIRS:
        if n < sl + 15:
            continue
        d = ema[fa] - ema[sl]
        sg = np.sign(np.nan_to_num(d, nan=0))
        for b in range(t, max(t - LOOKBACK_DAYS, 1), -1):
            if sg[b] != 0 and sg[b - 1] != 0 and sg[b] != sg[b - 1]:
                xs["%d_%d" % (fa, sl)] = [int(sg[b]), t - b, _f(d[t] / ema[sl][t] * 100)]
                break
    if xs:
        out["x"] = xs
    # mean reversion: % distance of the close from SMA / EMA of 20, 50, 100, 200 days (only kept when stretched at least 5% either way)
    if n >= 120:
        dv = []
        for kind in ("sma", "ema"):
            for p in MR_PERIODS:
                m = s.rolling(p).mean().to_numpy()[t] if kind == "sma" else (ema.get(p, s.ewm(span=p, adjust=False).mean().to_numpy())[t])
                dv.append(_f((C[t] / m - 1) * 100) if np.isfinite(m) and m else None)
        if any(v is not None and abs(v) >= 5 for v in dv):
            out["mr"] = dv
    # Supertrend (10, 3) on the last 500 bars
    if n >= 40:
        m0 = max(0, n - 500)
        h_, l_, c_ = H[m0:], L[m0:], C[m0:]
        pc = np.concatenate([[c_[0]], c_[:-1]])
        tr = np.maximum(h_ - l_, np.maximum(np.abs(h_ - pc), np.abs(l_ - pc)))
        atr = pd.Series(tr).ewm(alpha=1.0 / 10, adjust=False).mean().to_numpy()
        hl2 = (h_ + l_) / 2
        ub, lb = hl2 + 3 * atr, hl2 - 3 * atr
        m = len(c_)
        fu, fl, dr, stl = ub.copy(), lb.copy(), np.ones(m), np.zeros(m)
        for i in range(1, m):
            fu[i] = ub[i] if (ub[i] < fu[i - 1] or c_[i - 1] > fu[i - 1]) else fu[i - 1]
            fl[i] = lb[i] if (lb[i] > fl[i - 1] or c_[i - 1] < fl[i - 1]) else fl[i - 1]
            if dr[i - 1] == 1:
                dr[i] = -1 if c_[i] < fl[i] else 1
            else:
                dr[i] = 1 if c_[i] > fu[i] else -1
        stl = np.where(dr == 1, fl, fu)
        flips = np.nonzero(dr[1:] != dr[:-1])[0]
        since = int(m - 1 - (flips[-1] + 1)) if len(flips) else m - 1
        out["st"] = [int(dr[-1]), since, _f(stl[-1], 4), _f((c_[-1] / stl[-1] - 1) * 100)]
    # candlestick patterns of the last CANDLE_DAYS bars
    if n >= 30 and np.all(np.isfinite([O[-1], H[-1], L[-1]])):
        pats = candle_patterns(O, H, L, C)
        found = []
        for name, arr in pats.items():
            for d in range(CANDLE_DAYS):
                if t - d >= 0 and arr[t - d]:
                    found.append([PID[name], d])
        if found:
            out["candle"] = sorted(found, key=lambda x: x[1])
    return res, out


def scan_universe(uid):
    meta = UNIVERSES[uid]
    uni = B.build_universe(uid)
    info = {u[0]: u for u in uni}
    print(f"\n===== Breakouts: {meta['label']} ({len(uni)} securities) =====", flush=True)
    frames, failed = G.download([u[0] for u in uni])
    freshest = max(df.index[-1] for df in frames.values())
    fresh = {s: df for s, df in frames.items() if (freshest - df.index[-1]).days <= STALE_DAYS}
    if len(fresh) < max(20, 0.3 * len(uni)):
        raise SystemExit("only %d of %d securities downloaded for %s - stopping so the old file is kept" % (len(fresh), len(uni), uid))
    rows = {"hi": [], "ath": [], "bb": [], "vol": [], "candle": [], "x": [], "mr": [], "st": [], "rb": []}
    for sym, df in fresh.items():
        try:
            base, sig = scan_one(df)
        except Exception as e:
            print("  skipped", sym, type(e).__name__, flush=True)
            continue
        _, disp, name, grp = info[sym]
        head = dict(s=disp, n=name, g=grp, **base)
        for k, v in sig.items():
            row = dict(head)
            if k == "hi":
                row.update(a=v.get("a"), b=v.get("b"))
            elif k == "candle":
                row["p"] = v
            else:
                row["a"] = v
            rows[k].append(row)
    out = dict(updated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), asof=str(freshest.date()), id=uid, label=meta["label"], universe=len(uni), scanned=len(fresh),
               failed=failed, lookback=LOOKBACK_DAYS, patterns=[dict(id=i, key=p[0], bias=p[1], n=p[2], name=p[3]) for i, p in enumerate(PATTERNS)], **rows)
    size = G.write_json(os.path.join(OUT_DIR, "breakouts_%s.json" % uid), out)
    print("Done %s: scanned %d | 52w %d | ATH %d | BB %d | volume %d | candles %d | EMA x %d | stretched %d | supertrend %d | range %d | %d KB" % (meta["label"], len(fresh), len(rows["hi"]), len(rows["ath"]), len(rows["bb"]), len(rows["vol"]), len(rows["candle"]), len(rows["x"]), len(rows["mr"]), len(rows["st"]), len(rows["rb"]), size // 1024), flush=True)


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
