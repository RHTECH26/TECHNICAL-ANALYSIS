#!/usr/bin/env python3
"""
GLOBAL model portfolio - a quant model portfolio of global ETFs, with a backtest from 1 Jan 2020.

THREE conditions must ALL be good for an ETF to be eligible (checked on every daily close):
  1. Relative strength: the ETF has gained MORE than the benchmark (Nasdaq Composite, same as the COTRS / RRG tabs for global ETFs)
     since the benchmark's latest confirmed swing HIGH *and* since its latest confirmed swing LOW  ("outperforming on both sides").
  2. RRG: RS-Ratio > 100 AND RS-Momentum > 100  (the Leading quadrant only - Improving is NOT enough). Weekly, same formula as the RRG tab.
  3. Daily COT is bullish: the Dow-theory trend of the daily chart is UP (the last COT event was a bullish one, swing 5).

RULES (these are NOT the rules of the older stock model portfolios - no fixed 5% buys, no 25% stop):
  * Buy : when all 3 are good. Ranked by relative score (average of the two "excess return vs benchmark" numbers).
  * Sell: the day ANY of the 3 conditions fails.
  * Underperformer: if the portfolio is full and a watchlist ETF (all 3 good) has a score higher than the weakest holding by at least
    SWAP_MARGIN points, the weakest holding is sold and the watchlist ETF is bought.
  * A sell frees a slot, which is filled from the buy watchlist (best score first).
  * 15 slots, equal weight: each new position gets (portfolio value / 15) = 6.67%. The portfolio is full at 15 holdings; if fewer than 15 ETFs
    pass all three conditions, the empty slots wait in cash (an ETF that fails a condition is never bought just to make up the number).
    Cash earns nothing. Trades are done at the NEXT day's open.
Performance is compared with ACWI (iShares MSCI ACWI).  Writes data/global_model_portfolio.json (read by the Model Portfolio tab).
Usage:  python scan_global_mp.py
"""
import json, math, os, re, sys, time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

try:
    import yfinance as yf
except ImportError:
    yf = None

START_BT   = os.environ.get("GMP_START", "2020-01-01")        # backtest start
START_DL   = os.environ.get("GMP_DOWNLOAD_FROM", "2018-06-01")  # download start (warm-up for the RRG needs ~64 weeks)
TOP_N      = int(os.environ.get("GMP_TOP", 0))               # 0 = every US-listed ETF; a number keeps only that many of the most traded (for a quicker test run)
MAX_POS    = int(os.environ.get("GMP_MAX_POS", 15))          # 15 equal-weight slots (each new holding = 1/15 of the portfolio value)
SWAP_MARGIN = float(os.environ.get("GMP_SWAP_MARGIN", 5))    # a watchlist ETF must beat the weakest holding by this many score points
COST_PCT   = float(os.environ.get("GMP_COST_PCT", 0.10))     # cost per side, %
COT_SWING  = int(os.environ.get("GMP_COT_SWING", 5))
RS_L = RS_R = int(os.environ.get("GMP_RS_SWING", 10))
RRG_SMOOTH, RRG_ZWIN, RRG_LAG, RRG_GAP = 10, 26, 4, 3
SIG_BENCH, SIG_NAME = "^IXIC", "Nasdaq Composite"
PERF_BENCH, PERF_NAME = "ACWI", "ACWI"
MIN_BARS = 250
CHUNK = 100
OUT = os.environ.get("GMP_OUT", "data/global_model_portfolio.json")
EXCLUDE = re.compile(r"\b(2X|3X|-1X|-2X|-3X|ULTRA|ULTRAPRO|ULTRASHORT|INVERSE|BEAR|SHORT|LEVERAGED|DAILY)\b", re.I)


# ============================================================ engine (same rules as the Pine indicator / COTRS scanner)
def pivot_values(high, low, L, R):
    n = len(high)
    ph, pl = np.full(n, np.nan), np.full(n, np.nan)
    win = L + R + 1
    if n < win:
        return ph, pl
    hv, lv = sliding_window_view(high, win), sliding_window_view(low, win)
    ch, cl = high[L:n - R], low[L:n - R]
    is_h = (ch == hv.max(axis=1)) & ((hv == ch[:, None]).sum(axis=1) == 1)
    is_l = (cl == lv.min(axis=1)) & ((lv == cl[:, None]).sum(axis=1) == 1)
    ph[np.nonzero(is_h)[0] + L + R] = ch[is_h]
    pl[np.nonzero(is_l)[0] + L + R] = cl[is_l]
    return ph, pl


def dow_trend(high, low, close, L):
    """+1 while the daily Dow trend is up (last COT event bullish), -1 down, 0 unknown. Uses only data up to each bar."""
    n = len(close)
    out = np.zeros(n, np.int8)
    ph, pl = pivot_values(high, low, L, L)
    nan = float("nan")
    lastPH = prevPH = lastPL = prevPL = nan
    trend = 0
    for t in range(n):
        v = ph[t]
        if v == v:
            prevPH, lastPH = lastPH, v
        v = pl[t]
        if v == v:
            prevPL, lastPL = lastPL, v
        if trend == 0 and prevPH == prevPH and prevPL == prevPL:
            if lastPH > prevPH and lastPL > prevPL:
                trend = 1
            elif lastPH < prevPH and lastPL < prevPL:
                trend = -1
        if trend == 1 and lastPL == lastPL and close[t] < lastPL:
            trend = -1
        elif trend == -1 and lastPH == lastPH and close[t] > lastPH:
            trend = 1
        out[t] = trend
    return out


def bench_anchors(bclose, L, R):
    """For every day: bar index of the latest CONFIRMED swing high / low of the benchmark (-1 if none yet)."""
    ph, pl = pivot_values(bclose, bclose, L, R)
    n = len(bclose)
    res = []
    for arr in (ph, pl):
        conf = np.nonzero(~np.isnan(arr))[0]
        anchor = np.full(n, -1)
        anchor[conf] = conf - R
        idx = np.maximum.accumulate(np.where(anchor >= 0, np.arange(n), 0))
        r = anchor[idx]
        r[: conf[0] if len(conf) else n] = -1
        res.append(r)
    return res[0], res[1]


def rrg_weekly(wk, bwk):
    rs = wk.div(bwk, axis=0) * 100.0
    z = lambda x: (x - x.rolling(RRG_ZWIN).mean()) / x.rolling(RRG_ZWIN).std()
    ratio = 100.0 + z(rs.rolling(RRG_SMOOTH).mean())
    mom = 100.0 + z(ratio - ratio.shift(RRG_LAG))
    return ratio, mom


# ============================================================ the backtest
def prepare(frames, sig_bench, cal):
    """frames: {sym: DataFrame(Open,High,Low,Close)}; sig_bench: Series on cal. Returns matrices on the calendar `cal`."""
    syms = list(frames)
    T, N = len(cal), len(syms)
    C = np.full((T, N), np.nan)
    O = np.full((T, N), np.nan)
    cot = np.zeros((T, N), bool)
    for k, s in enumerate(syms):
        df = frames[s]
        tr = pd.Series(dow_trend(df["High"].to_numpy(float), df["Low"].to_numpy(float), df["Close"].to_numpy(float), COT_SWING).astype(float), index=df.index)
        cot[:, k] = tr.reindex(cal, method="ffill").fillna(0).to_numpy() == 1
        first = df.index[0]
        c = df["Close"].reindex(cal).ffill()
        c[cal < first] = np.nan
        C[:, k] = c.to_numpy()
        o = df["Open"].reindex(cal)
        o = o.where(o.notna(), c)
        O[:, k] = o.to_numpy()
    B = sig_bench.reindex(cal).ffill().to_numpy(float)
    # relative strength on both sides (benchmark swings known on that day only)
    pha, pla = bench_anchors(B, RS_L, RS_R)
    ar = np.arange(T)

    def excess(anchor):
        a = np.where(anchor >= 0, anchor, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ex = ((C / C[a]) - 1.0 - ((B / B[a]) - 1.0)[:, None]) * 100.0
        ex[anchor < 0] = np.nan
        return ex

    exH, exL = excess(pha), excess(pla)
    both = (exH > 0) & (exL > 0)
    score = (exH + exL) / 2.0
    # RRG on weekly closes; each day uses the last COMPLETED week (no look-ahead)
    cdf = pd.DataFrame(C, index=cal, columns=syms)
    wk = cdf.resample("W-FRI").last().ffill(limit=RRG_GAP)
    bw = pd.Series(B, index=cal).resample("W-FRI").last().ffill(limit=RRG_GAP)
    ratio, mom = rrg_weekly(wk, bw)
    R = ratio.reindex(cal, method="ffill").to_numpy()
    M = mom.reindex(cal, method="ffill").to_numpy()
    rrg = (R > 100) & (M > 100)
    elig = cot & both & rrg & ~np.isnan(score)
    return dict(syms=syms, C=C, O=O, cot=cot, both=both, rrg=rrg, elig=elig, score=score, R=R, M=M, exH=exH, exL=exL)


def simulate(P, cal, names, acwi, start, max_pos=MAX_POS, margin=SWAP_MARGIN, cost=COST_PCT / 100.0, capital=100000.0):
    C, O, elig, score, cot, both, rrg = P["C"], P["O"], P["elig"], P["score"], P["cot"], P["both"], P["rrg"]
    syms = P["syms"]
    T = len(cal)
    t0 = int(np.searchsorted(cal.values, np.datetime64(pd.Timestamp(start))))
    cash = capital
    pos = {}                       # k -> dict(sh, ed, ep, cost)
    trades, eq = [], np.full(T, np.nan)
    npos = np.zeros(T)
    pending = {"exits": [], "buys": [], "swaps": []}

    def why(k, t):
        r = []
        if not cot[t, k]:
            r.append("Daily COT bearish")
        if not both[t, k]:
            r.append("Lost to benchmark on a side")
        if not rrg[t, k]:
            r.append("RRG not Leading")
        return r

    def decide(t):
        """decisions made on the close of bar t -> (sell list [(k, reason)], buy list [k])"""
        sells = [(k, " + ".join(why(k, t))) for k in list(pos) if not elig[t, k]]
        keep = [k for k in pos if elig[t, k]]
        cands = [k for k in np.nonzero(elig[t])[0] if k not in pos]
        cands.sort(key=lambda k: -score[t, k])
        buys = []
        free = max_pos - len(keep)
        while free > 0 and cands:
            buys.append(cands.pop(0)); free -= 1
        # portfolio full: replace the weakest holding by a clearly stronger watchlist ETF
        if free == 0 and cands and keep:
            weakest = min(keep, key=lambda k: score[t, k])
            if score[t, cands[0]] - score[t, weakest] >= margin:
                sells.append((weakest, "Underperformer - replaced by %s" % syms[cands[0]]))
                buys.append(cands[0])
        return sells, buys

    for t in range(t0, T):
        # 1) execute the decisions of the previous close at today's open
        if t > t0:
            sells, buys = decide_prev
            for k, reason in sells:
                if k not in pos:
                    continue
                p = pos.pop(k)
                px = O[t, k] * (1 - cost)
                cash += p["sh"] * px
                ret = (px / p["ep"] - 1) * 100
                trades.append(dict(sym=syms[k], name=names.get(syms[k], syms[k]), entry=str(cal[p["ei"]].date()), entry_px=round(p["ep0"], 4),
                                   exit=str(cal[t].date()), exit_px=round(float(O[t, k]), 4), days=int((cal[t] - cal[p["ei"]]).days),
                                   ret=round(ret, 2), pnl=round(p["sh"] * (px - p["ep"]), 2), reason=reason, status="Closed"))
            for k in buys:
                if k in pos or len(pos) >= max_pos or not (O[t, k] > 0):
                    continue
                val = sum(p["sh"] * C[t - 1, kk] for kk, p in pos.items()) + cash
                size = min(val / max_pos, cash)
                if size <= 0:
                    continue
                ep = O[t, k] * (1 + cost)
                pos[k] = dict(sh=size / ep, ep=ep, ep0=float(O[t, k]), ei=t)
                cash -= size
        # 2) mark to market at the close
        eq[t] = cash + sum(p["sh"] * C[t, k] for k, p in pos.items())
        npos[t] = len(pos)
        # 3) decisions on this close (done next open)
        decide_prev = decide(t)
    # pending actions for the next open (decisions of the last close)
    sells, buys = decide_prev
    tl = T - 1
    swap_out = {k for k, r in sells if r.startswith("Underperformer")}
    pending["exits"] = [dict(sym=syms[k], name=names.get(syms[k], syms[k]), reason=r) for k, r in sells if k not in swap_out]
    pending["swaps"] = [dict(sym=syms[k], name=names.get(syms[k], syms[k]), reason=r) for k, r in sells if k in swap_out]
    pending["buys"] = [dict(sym=syms[k], name=names.get(syms[k], syms[k]), score=round(float(score[tl, k]), 2), price=round(float(C[tl, k]), 4)) for k in buys]
    # open positions
    openp = []
    for k, p in pos.items():
        cur = float(C[tl, k])
        openp.append(dict(sym=syms[k], name=names.get(syms[k], syms[k]), entry=str(cal[p["ei"]].date()), entry_px=round(p["ep0"], 4), cmp=round(cur, 4),
                          days=int((cal[tl] - cal[p["ei"]]).days), ret=round((cur / p["ep"] - 1) * 100, 2), weight=round(p["sh"] * cur / eq[tl] * 100, 2),
                          score=round(float(score[tl, k]), 2), cot=bool(cot[tl, k]), rs=bool(both[tl, k]), rrg=bool(rrg[tl, k]),
                          R=round(float(P["R"][tl, k]), 1), M=round(float(P["M"][tl, k]), 1), status="Open"))
    openp.sort(key=lambda r: -r["score"])
    for r in openp:
        trades.append(dict(sym=r["sym"], name=r["name"], entry=r["entry"], entry_px=r["entry_px"], exit=None, exit_px=r["cmp"], days=r["days"], ret=r["ret"],
                           pnl=None, reason="Still held", status="Open"))
    held = set(pos)
    watch = [k for k in np.nonzero(elig[tl])[0] if k not in held]
    watch.sort(key=lambda k: -score[tl, k])
    row = lambda k: dict(sym=syms[k], name=names.get(syms[k], syms[k]), cmp=round(float(C[tl, k]), 4), score=round(float(score[tl, k]), 2),
                         R=round(float(P["R"][tl, k]), 1), M=round(float(P["M"][tl, k]), 1), exH=round(float(P["exH"][tl, k]), 1), exL=round(float(P["exL"][tl, k]), 1))
    watchlist = [row(k) for k in watch[:40]]
    cnt = cot[tl].astype(int) + both[tl].astype(int) + rrg[tl].astype(int)
    alm = [k for k in np.nonzero(cnt == 2)[0] if k not in held and not np.isnan(score[tl, k])]
    alm.sort(key=lambda k: -score[tl, k])
    almost = []
    for k in alm[:30]:
        d = row(k)
        d["missing"] = why(k, tl)[0]
        almost.append(d)
    return dict(eq=eq, npos=npos, t0=t0, trades=trades, open=openp, watchlist=watchlist, almost=almost, pending=pending, n_watch=len(watch))


# ============================================================ statistics
def max_dd(s):
    peak = s.cummax()
    dd = s / peak - 1
    tr = dd.idxmin()
    pk = s.loc[:tr].idxmax()
    rec = s.loc[tr:][s.loc[tr:] >= s.loc[pk]]
    return float(dd.min() * 100), str(pk.date()), str(tr.date()), (str(rec.index[0].date()) if len(rec) else None), dd


def perf(s):
    r = s.pct_change().dropna()
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    tot = s.iloc[-1] / s.iloc[0] - 1
    cagr = (1 + tot) ** (1 / yrs) - 1 if yrs > 0 else float("nan")
    vol = r.std() * math.sqrt(252)
    dn = r[r < 0].std() * math.sqrt(252)
    mdd, pk, tr, rec, dd = max_dd(s)
    m = s.resample("ME").last().pct_change().dropna()
    return dict(total=round(tot * 100, 2), cagr=round(cagr * 100, 2), vol=round(vol * 100, 2), sharpe=round(cagr / vol, 2) if vol else None,
                sortino=round(cagr / dn, 2) if dn else None, max_dd=round(mdd, 2), dd_peak=pk, dd_trough=tr, dd_recovered=rec,
                calmar=round(cagr * 100 / abs(mdd), 2) if mdd else None, best_month=round(m.max() * 100, 2), worst_month=round(m.min() * 100, 2),
                pos_months=round((m > 0).mean() * 100, 1), years=round(yrs, 2)), dd


def trade_stats(trades):
    cl = [t for t in trades if t["status"] == "Closed"]
    if not cl:
        return {}
    ret = np.array([t["ret"] for t in cl])
    pnl = np.array([t["pnl"] for t in cl])
    w, l = ret > 0, ret <= 0
    streak = best = 0
    for x in ret <= 0:
        streak = streak + 1 if x else 0
        best = max(best, streak)
    gw, gl = pnl[pnl > 0].sum(), -pnl[pnl <= 0].sum()
    days = np.array([t["days"] for t in cl])
    reasons = {}
    for t in cl:
        key = "Underperformer replaced" if t["reason"].startswith("Underperformer") else t["reason"]
        reasons[key] = reasons.get(key, 0) + 1
    return dict(closed=len(cl), open=len(trades) - len(cl), win_rate=round(w.mean() * 100, 1), avg_win=round(ret[w].mean(), 2) if w.any() else 0,
                avg_loss=round(ret[l].mean(), 2) if l.any() else 0,
                payoff=round(ret[w].mean() / abs(ret[l].mean()), 2) if w.any() and l.any() and ret[l].mean() != 0 else None,
                profit_factor=round(gw / gl, 2) if gl > 0 else None, expectancy=round(ret.mean(), 2), median=round(float(np.median(ret)), 2),
                best=round(ret.max(), 2), worst=round(ret.min(), 2), avg_days=round(days.mean(), 1), avg_days_win=round(days[w].mean(), 1) if w.any() else 0,
                avg_days_loss=round(days[l].mean(), 1) if l.any() else 0, max_consec_losses=int(best), reasons=reasons)


def build_output(P, S, cal, acwi, nasdaq, names, universe_info):
    t0 = S["t0"]
    idx = cal[t0:]
    eq = pd.Series(S["eq"][t0:], index=idx)
    bm = acwi.reindex(cal).ffill()[t0:]
    nq = nasdaq.reindex(cal).ffill()[t0:]
    if bm.isna().any():
        bm = bm.bfill()
    pstat, pdd = perf(eq)
    astat, add_ = perf(bm)
    nstat, _ = perf(nq)
    rp, ra = eq.pct_change().dropna(), bm.pct_change().dropna()
    j = pd.concat([rp, ra], axis=1, join="inner").dropna()
    j.columns = ["p", "a"]
    var = j["a"].var()
    beta = j["p"].cov(j["a"]) / var if var else float("nan")
    alpha = (j["p"].mean() - beta * j["a"].mean()) * 252 * 100
    mp, ma = eq.resample("ME").last().pct_change().dropna(), bm.resample("ME").last().pct_change().dropna()
    mm = pd.concat([mp, ma], axis=1, join="inner").dropna()
    mm.columns = ["p", "a"]
    up, dn = mm[mm["a"] > 0], mm[mm["a"] < 0]
    rel = dict(beta=round(float(beta), 2), alpha=round(float(alpha), 2), corr=round(float(j["p"].corr(j["a"])), 2),
               up_capture=round(float(up["p"].mean() / up["a"].mean() * 100), 1) if len(up) else None,
               down_capture=round(float(dn["p"].mean() / dn["a"].mean() * 100), 1) if len(dn) else None,
               excess_cagr=round(pstat["cagr"] - astat["cagr"], 2), months_beating=round(float((mm["p"] > mm["a"]).mean() * 100), 1),
               tracking_error=round(float((j["p"] - j["a"]).std() * math.sqrt(252) * 100), 2))
    ye_p, ye_a = eq.resample("YE").last(), bm.resample("YE").last()
    yearly = []
    prev_p, prev_a = eq.iloc[0], bm.iloc[0]
    for d in ye_p.index:
        yearly.append(dict(year=int(d.year), port=round((ye_p[d] / prev_p - 1) * 100, 2), acwi=round((ye_a[d] / prev_a - 1) * 100, 2)))
        prev_p, prev_a = ye_p[d], ye_a[d]
    monthly = {}
    for d, v in mp.items():
        monthly.setdefault(str(d.year), {})[int(d.month)] = round(float(v) * 100, 2)
    wk = eq.groupby(eq.index.to_period("W-FRI")).tail(1).index
    curve = dict(d=[str(x.date()) for x in wk], p=[round(float(eq[x] / eq.iloc[0] * 100), 2) for x in wk], a=[round(float(bm[x] / bm.iloc[0] * 100), 2) for x in wk],
                 q=[round(float(nq[x] / nq.iloc[0] * 100), 2) for x in wk], dd=[round(float(pdd[x] * 100), 2) for x in wk], dda=[round(float(add_[x] * 100), 2) for x in wk],
                 n=[int(S["npos"][t0:][idx.get_loc(x)]) for x in wk])
    tr = S["trades"]
    tstats = trade_stats(tr)
    exposure = float((S["npos"][t0:] / MAX_POS).mean() * 100)
    closed = [t for t in tr if t["status"] == "Closed"]
    return dict(
        updated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), asof=str(idx[-1].date()), start=str(idx[0].date()),
        params=dict(max_positions=MAX_POS, swap_margin=SWAP_MARGIN, cost_pct=COST_PCT, cot_swing=COT_SWING, rs_swing=RS_L, signal_benchmark=SIG_NAME,
                    performance_benchmark=PERF_NAME, universe="US-listed ETFs", execution="next day open"),
        universe=universe_info, stats=dict(portfolio=pstat, acwi=astat, nasdaq=nstat), relative=rel, trade_stats=tstats, yearly=yearly, monthly=monthly,
        exposure=round(exposure, 1), avg_positions=round(float(S["npos"][t0:].mean()), 1), turnover_trades=len(closed), curve=curve, trades=tr,
        holdings=S["open"], watchlist=S["watchlist"], almost=S["almost"], pending=S["pending"], n_watch=S["n_watch"],
        capital=100000, final_value=round(float(eq.iloc[-1]), 2))


# ============================================================ data
def clean_index(df):
    ix = pd.DatetimeIndex(df.index)
    df.index = (ix.tz_localize(None) if ix.tz is not None else ix).normalize()
    return df[~df.index.duplicated(keep="last")]


def page_universe():
    text = open("index.html", encoding="utf-8").read()
    m = re.search(r"var\s+GLOBAL_ETFS\s*=\s*(\[.*?\]);\s*\n", text, re.S)
    if not m:
        raise RuntimeError("could not find GLOBAL_ETFS in index.html")
    rows = [a for a in json.loads(m.group(1)) if a.get("t") and "." not in a["t"] and "^" not in a["t"] and not EXCLUDE.search(str(a.get("n", "")))]   # US-listed only (no exchange suffix)
    rows.sort(key=lambda a: -(a.get("vol") or 0))
    seen, out = set(), []
    for a in rows:
        if a["t"] not in seen:
            seen.add(a["t"]); out.append(a)
    return out[:TOP_N] if TOP_N > 0 else out


def download(tickers):
    frames, failed = {}, 0
    for i in range(0, len(tickers), CHUNK):
        part = tickers[i:i + CHUNK]
        print(f"  downloading {i + 1}-{i + len(part)} of {len(tickers)}", flush=True)
        data = None
        for attempt in range(3):
            try:
                data = yf.download(part, start=START_DL, interval="1d", group_by="ticker", auto_adjust=True, threads=True, progress=False)
                if data is not None and len(data):
                    break
            except Exception as e:
                print("   chunk failed:", type(e).__name__)
            time.sleep(4 * (attempt + 1))
        if data is None or not len(data):
            failed += len(part)
            continue
        multi = isinstance(data.columns, pd.MultiIndex)
        for t in part:
            try:
                df = (data[t] if multi else data)[["Open", "High", "Low", "Close"]].dropna(subset=["High", "Low", "Close"])
                df = clean_index(df)
                if len(df) >= MIN_BARS:
                    frames[t] = df
                else:
                    failed += 1
            except Exception:
                failed += 1
        time.sleep(1)
    return frames, failed


def bench(ticker):
    d = yf.download(ticker, start=START_DL, interval="1d", auto_adjust=True, progress=False)
    if d is None or len(d) < 500:
        raise RuntimeError("could not download %s" % ticker)
    c = d["Close"].iloc[:, 0] if hasattr(d["Close"], "columns") else d["Close"]
    s = pd.Series(c.to_numpy(float), index=pd.DatetimeIndex(c.index))
    return clean_index(pd.DataFrame({"Close": s}))["Close"].dropna()


def clean_json(o):
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_json(path, obj):
    text = json.dumps(clean_json(obj), separators=(",", ":"), allow_nan=False)
    json.loads(text)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)
    return len(text)


def main():
    if yf is None:
        raise SystemExit("yfinance is not installed")
    uni = page_universe()
    names = {a["t"]: a.get("n", a["t"]) for a in uni}
    print(f"Universe: {len(uni)} US-listed ETFs (leveraged/inverse removed)")
    sigb, acwi = bench(SIG_BENCH), bench(PERF_BENCH)
    nasdaq = sigb
    frames, failed = download([a["t"] for a in uni])
    if len(frames) < 50:
        raise SystemExit("only %d ETFs downloaded - stopping so the old file is kept" % len(frames))
    cal = sigb.index
    P = prepare(frames, sigb, cal)
    S = simulate(P, cal, names, acwi, START_BT)
    out = build_output(P, S, cal, acwi, nasdaq, names, dict(requested=len(uni), loaded=len(frames), failed=failed))
    size = write_json(OUT, out)
    s = out["stats"]["portfolio"]
    print(f"Done. {out['trade_stats'].get('closed', 0)} closed trades, CAGR {s['cagr']}% vs ACWI {out['stats']['acwi']['cagr']}%, max DD {s['max_dd']}% | {size // 1024} KB")


if __name__ == "__main__":
    main()
