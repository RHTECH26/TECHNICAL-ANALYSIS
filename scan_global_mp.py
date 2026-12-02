#!/usr/bin/env python3
"""
GLOBAL model portfolio - a quant model portfolio of US-listed ETFs, with a backtest from 1 Jan 2020 and TEN strategy versions tested side by side.

The signals (all checked on the daily close):
  RS   relative strength: the ETF beats the benchmark (see each version)
  RRG  RS-Ratio > 100 AND RS-Momentum > 100 (the Leading quadrant only; weekly, same formula as the RRG tab, against Nasdaq Composite)
  COT  the daily Dow trend is up (last change of trend bullish, swing 5)

The versions - TEN of them, and each one makes exactly ONE change to the version before it, so the effect of every change can be read on its own:
  V0  Original            entry: RS beats Nasdaq on both sides + RRG Leading + COT bullish. Exit: ANY of the three fails. Swap on a 5-point score lead.
  V1  RS only at entry    the relative-strength test is no longer an exit reason.
  V2  RRG 2 weeks         RRG must be not-Leading for 2 weeks in a row before it sells (V1 sold after one week).
  V3  Minimum hold 20d    nothing is sold in its first 20 trading days except by a bearish COT.
  V4  Swap needs 15 pts   a watchlist ETF must score 15+ points higher (not 5) to replace the weakest holding.
  V5  RS vs ACWI          the entry test becomes: beating ACWI over 3 AND 6 months (instead of beating Nasdaq on both sides).
  V6  Rank by DW Quant    ranking uses 1/3/6/12 month return relative to ACWI (weights 10/20/30/40) instead of the swing score.
  V7  Market filter       no new buys while ACWI is below its 200-day average; idle slots earn the T-bill ETF (BIL) return.
  V8  One per group       at most ONE ETF per exposure group (S&P 500, Nasdaq-100, India, gold, semiconductors, ...).
  V9  Liquidity           a fund needs at least US$1 million average traded value a day.

Common rules: 15 equal-weight slots (each new holding = portfolio value / 15), empty slots wait in cash, trades at the NEXT day's open, 0.1% cost per side.
Every version gets its own file (data/global_model_portfolio_V0.json ... V9) so the page can show the full detail of any version; GMP_ACTIVE (default V9)
is the one saved as data/global_model_portfolio.json.
Writes data/global_model_portfolio.json.   Usage:  python scan_global_mp.py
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

START_BT   = os.environ.get("GMP_START", "2020-01-01")
START_DL   = os.environ.get("GMP_DOWNLOAD_FROM", "2018-06-01")   # warm-up for the RRG (~64 weeks) and the 12 month return
TOP_N      = int(os.environ.get("GMP_TOP", 0))                    # 0 = every US-listed ETF; a number keeps only that many of the most traded (quick test)
MAX_POS    = int(os.environ.get("GMP_MAX_POS", 15))
COST_PCT   = float(os.environ.get("GMP_COST_PCT", 0.10))
MIN_ADV    = float(os.environ.get("GMP_MIN_ADV", 1_000_000))     # V5: minimum 60-day average traded value, US$ per day
ACTIVE     = os.environ.get("GMP_ACTIVE", "V9").upper()
COT_SWING  = 5
RS_L = RS_R = 10
RRG_SMOOTH, RRG_ZWIN, RRG_LAG, RRG_GAP = 10, 26, 4, 3
SIG_BENCH, SIG_NAME = "^IXIC", "Nasdaq Composite"
PERF_BENCH, PERF_NAME = "ACWI", "ACWI"
CASH_ETF = "BIL"
MIN_BARS = 250
CHUNK = 100
OUT = os.environ.get("GMP_OUT", "data/global_model_portfolio.json")
EXCLUDE = re.compile(r"\b(2X|3X|-1X|-2X|-3X|ULTRA|ULTRAPRO|ULTRASHORT|INVERSE|BEAR|SHORT|LEVERAGED|DAILY)\b", re.I)

def _v(i, name, desc, **ch):
    base = dict(entry_rs="swing", exit_rs=True, rrg_weeks=1, min_hold=0, margin=5, rank="swing", regime=False, groups=False, adv=0)
    return base, dict(id=i, name=name, desc=desc)


_STEPS = [
    ("V0", "Original", "Entry: beats Nasdaq on both sides + RRG Leading + COT bullish. Exit: any of the three fails. Swap on a 5-point lead.", {}),
    ("V1", "RS only at entry", "Change: relative strength is no longer an exit reason (exit on COT bearish or RRG not Leading).", dict(exit_rs=False)),
    ("V2", "RRG exit needs 2 weeks", "Change: RRG must be not-Leading for 2 weeks in a row before it sells.", dict(rrg_weeks=2)),
    ("V3", "Minimum hold 20 days", "Change: nothing is sold in its first 20 trading days except by a bearish COT.", dict(min_hold=20)),
    ("V4", "Swap needs 15 points", "Change: a watchlist ETF must score 15+ points higher to replace the weakest holding.", dict(margin=15)),
    ("V5", "Entry RS vs ACWI", "Change: entry needs a positive 3 AND 6 month relative return against ACWI (instead of beating Nasdaq on both sides).", dict(entry_rs="acwi")),
    ("V6", "Rank by DW Quant", "Change: ranking uses the 1/3/6/12 month return relative to ACWI (weights 10/20/30/40).", dict(rank="dwq")),
    ("V7", "Market filter", "Change: no new buys while ACWI is below its 200-day average; idle slots earn T-bill (BIL) returns.", dict(regime=True)),
    ("V8", "One ETF per group", "Change: at most one ETF per exposure group (S&P 500, India, gold, semiconductors, ...).", dict(groups=True)),
    ("V9", "Liquidity filter", "Change: a fund needs at least US$1 million average traded value a day.", dict(adv=MIN_ADV)),
]
VERSIONS = []
_cur = dict(entry_rs="swing", exit_rs=True, rrg_weeks=1, min_hold=0, margin=5, rank="swing", regime=False, groups=False, adv=0)
for _i, _n, _d, _ch in _STEPS:
    _cur = dict(_cur, **_ch)
    VERSIONS.append(dict(_cur, id=_i, name=_n, desc=_d))


# ============================================================ exposure groups (one ETF per group in V5)
GROUP_RULES = [
    ("Bitcoin / crypto", r"BITCOIN|CRYPTO|ETHER|BLOCKCHAIN|DIGITAL ASSET"), ("Gold", r"\bGOLD\b(?! MINER)|GOLD TRUST|PHYSICAL GOLD"), ("Gold miners", r"GOLD MINER|GOLD MINING|JUNIOR GOLD"),
    ("Silver", r"\bSILVER\b"), ("Platinum / palladium", r"PLATINUM|PALLADIUM"), ("Copper / base metals", r"COPPER|BASE METAL|INDUSTRIAL METAL"), ("Uranium / nuclear", r"URANIUM|NUCLEAR"),
    ("Lithium / battery", r"LITHIUM|BATTERY"), ("Clean energy", r"CLEAN|SOLAR|WIND|RENEWABLE|HYDROGEN|FUEL CELL|ALTERNATIVE ENERGY"), ("Oil & gas", r"\bOIL\b|CRUDE|NATURAL GAS|PETROLEUM|E&P|EXPLORATION|OIL SERVICES|MLP|PIPELINE|MIDSTREAM"),
    ("Energy", r"\bENERGY\b"), ("Agriculture / food", r"AGRICULT|FARMLAND|\bFOOD\b|BEVERAGE|COMMODITY PRODUCERS"), ("Commodities (broad)", r"COMMODIT"), ("Water", r"\bWATER\b"),
    ("Semiconductors", r"SEMICONDUCTOR|CHIP"), ("Software / cloud / cyber", r"SOFTWARE|CLOUD|CYBER|SAAS|DATA CENTER"), ("AI / robotics", r"ARTIFICIAL|\bAI\b|ROBOT|AUTOMATION|MACHINE LEARNING|QUANTUM"),
    ("Internet / media", r"INTERNET|E-COMMERCE|ONLINE|SOCIAL|MEDIA|STREAMING|COMMUNICATION|TELECOM|VIDEO GAME|ESPORT|GAMING"), ("Biotech / genomics", r"BIOTECH|GENOM|GENE|ONCOLOGY"),
    ("Healthcare", r"HEALTH|PHARMA|MEDICAL|DRUG|HOSPITAL|DEVICE"), ("Banks", r"\bBANK|REGIONAL BANK"), ("Insurance", r"INSURANCE"), ("Financials", r"FINANCIAL|FINTECH|PAYMENT|BROKER|CAPITAL MARKETS"),
    ("Real estate", r"REAL ESTATE|REIT|MORTGAGE|PROPERTY|HOMEBUILD|HOME CONSTRUCTION"), ("Utilities", r"UTILIT"), ("Aerospace / defense", r"AEROSPACE|DEFENSE|SPACE\b|DRONE"),
    ("Transport", r"TRANSPORT|AIRLINE|SHIPPING|LOGISTIC|TRUCK|RAIL"), ("Infrastructure / industrials", r"INFRASTRUCTURE|INDUSTRIAL|CONSTRUCTION|ENGINEERING|MACHINERY|MANUFACTUR"),
    ("Materials / mining", r"MATERIAL|MINING|MINERS|STEEL|METALS|CHEMICAL|REE|RARE EARTH"), ("Consumer staples", r"STAPLES|CONSUMER DEFENSIVE"), ("Consumer discretionary / retail", r"DISCRETIONARY|RETAIL|CONSUMER|LEISURE|TRAVEL|RESTAURANT|APPAREL|LUXURY"),
    ("Cannabis", r"CANNABIS|MARIJUANA"), ("Technology", r"TECHNOLOGY|\bTECH\b|INNOVATION|DISRUPT|INFORMATION TECH"), ("Volatility", r"VIX|VOLATILITY"),
    ("Treasuries", r"TREASURY|T-BILL|GOVERNMENT BOND|\bTIPS\b|INFLATION-PROTECTED|INFLATION PROTECTED"), ("Corporate / high-yield bonds", r"CORPORATE|HIGH YIELD|JUNK|INVESTMENT GRADE|CREDIT|LOAN|CONVERTIBLE|PREFERRED"),
    ("Municipal bonds", r"MUNICIPAL|\bMUNI\b"), ("Bonds (other)", r"\bBOND\b|AGGREGATE|FIXED INCOME|INCOME FUND|DURATION|SHORT-TERM|ULTRA-SHORT"), ("Currency", r"DOLLAR|EURO\b|YEN\b|CURRENCY|FX\b"),
    ("China", r"CHINA|CHINESE|CSI 300|KWEB"), ("Hong Kong", r"HONG KONG"), ("Japan", r"JAPAN|NIKKEI|TOPIX"), ("India", r"\bINDIA|NIFTY|INDIAN"), ("South Korea", r"KOREA"), ("Taiwan", r"TAIWAN"),
    ("Vietnam / ASEAN", r"VIETNAM|ASEAN|INDONESIA|THAILAND|MALAYSIA|PHILIPPINE|SINGAPORE"), ("Brazil", r"BRAZIL"), ("Mexico", r"MEXICO"), ("Latin America", r"LATIN AMERICA|CHILE|COLOMBIA|PERU|ARGENTINA"),
    ("Canada", r"CANADA"), ("United Kingdom", r"UNITED KINGDOM|\bUK\b|BRITAIN|FTSE 100"), ("Germany", r"GERMANY|DAX"), ("France", r"FRANCE"), ("Italy / Spain", r"ITALY|SPAIN"),
    ("Switzerland / Nordics", r"SWITZERLAND|SWEDEN|DENMARK|NORWAY|FINLAND"), ("Australia / NZ", r"AUSTRALIA|NEW ZEALAND"), ("Israel", r"ISRAEL"), ("Turkey / Middle East", r"TURKEY|SAUDI|QATAR|UAE|GULF|MIDDLE EAST"),
    ("South Africa / Africa", r"SOUTH AFRICA|AFRICA|NIGERIA|EGYPT"), ("Poland / Eastern Europe", r"POLAND|GREECE|EASTERN EUROPE|RUSSIA"), ("Europe", r"EUROPE|EUROZONE|EURO STOXX|EMU"), ("Frontier markets", r"FRONTIER"),
    ("Emerging markets", r"EMERGING"), ("Asia-Pacific", r"ASIA|PACIFIC"), ("International developed", r"EAFE|DEVELOPED|INTERNATIONAL|WORLD|\bGLOBAL\b|ACWI|EX-US|EX US|FOREIGN|ALL COUNTRY"),
    ("Nasdaq-100", r"NASDAQ[ -]?100|QQQ"), ("S&P 500", r"S&P 500(?! (GROWTH|VALUE|EQUAL|HIGH|DIVID|MOMENTUM|QUALITY|LOW))|S&P500|\bS&P 500 INDEX"), ("US dividend / income", r"DIVIDEND|HIGH YIELD EQUITY|INCOME EQUITY|BUYBACK|COVERED CALL|PREMIUM INCOME|OPTION INCOME"),
    ("US low volatility / quality", r"LOW VOL|MIN VOL|MINIMUM VOL|QUALITY|DEFENSIVE|MOAT"), ("US momentum / multifactor", r"MOMENTUM|MULTIFACTOR|MULTI-FACTOR|FACTOR"), ("US small cap", r"SMALL[- ]?CAP|SMALL CAP|MICRO[- ]?CAP|RUSSELL 2000|S&P 600|SMALLCAP"),
    ("US mid cap", r"MID[- ]?CAP|MIDCAP|S&P 400"), ("US large growth", r"GROWTH"), ("US large value", r"VALUE"), ("US equal weight", r"EQUAL WEIGHT|EQUAL-WEIGHT"),
    ("US total / broad market", r"TOTAL (STOCK )?MARKET|BROAD MARKET|RUSSELL 3000|RUSSELL 1000|LARGE[- ]?CAP|DOW JONES|S&P 1500|U\.?S\.? EQUITY|UNITED STATES|\bUS\b"),
]
_GROUP_RX = [(g, re.compile(rx, re.I)) for g, rx in GROUP_RULES]


def classify_group(name, bench, ticker):
    text = "%s %s" % (name or "", bench or "")
    for g, rx in _GROUP_RX:
        if rx.search(text):
            return g
    return "Unclassified: " + ticker          # an unclassified fund forms its own group (never blocked by another)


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


# ============================================================ signals on the common calendar
def prepare(frames, sig_bench, cal, perf_bench=None, cash_px=None, meta=None):
    """frames: {sym: DataFrame(Open,High,Low,Close[,Volume])}; sig_bench: Series. Returns matrices on the calendar `cal` (rows = days, columns = ETFs)."""
    syms = list(frames)
    T, N = len(cal), len(syms)
    C = np.full((T, N), np.nan)
    O = np.full((T, N), np.nan)
    ADV = np.full((T, N), np.nan)
    cot = np.zeros((T, N), bool)
    for k, s in enumerate(syms):
        df = frames[s]
        tr = pd.Series(dow_trend(df["High"].to_numpy(float), df["Low"].to_numpy(float), df["Close"].to_numpy(float), COT_SWING).astype(float), index=df.index)
        cot[:, k] = tr.reindex(cal, method="ffill").fillna(0).to_numpy() == 1
        c = df["Close"].reindex(cal).ffill()
        c[cal < df.index[0]] = np.nan
        C[:, k] = c.to_numpy()
        o = df["Open"].reindex(cal)
        O[:, k] = o.where(o.notna(), c).to_numpy()
        if "Volume" in df.columns:
            adv = (df["Close"] * df["Volume"]).rolling(60, min_periods=30).mean()
            ADV[:, k] = adv.reindex(cal, method="ffill").to_numpy()
    B = sig_bench.reindex(cal).ffill().to_numpy(float)
    pha, pla = bench_anchors(B, RS_L, RS_R)

    def excess(anchor):
        a = np.where(anchor >= 0, anchor, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ex = ((C / C[a]) - 1.0 - ((B / B[a]) - 1.0)[:, None]) * 100.0
        ex[anchor < 0] = np.nan
        return ex

    exH, exL = excess(pha), excess(pla)
    both = (exH > 0) & (exL > 0)
    score_swing = (exH + exL) / 2.0
    # RRG on weekly closes; every day uses the last COMPLETED week (no look-ahead)
    cdf = pd.DataFrame(C, index=cal, columns=syms)
    wk = cdf.resample("W-FRI").last().ffill(limit=RRG_GAP)
    bw = pd.Series(B, index=cal).resample("W-FRI").last().ffill(limit=RRG_GAP)
    ratio, mom = rrg_weekly(wk, bw)
    lead = ((ratio > 100) & (mom > 100))
    fail1 = ~lead
    fail2 = ~lead & ~lead.shift(1, fill_value=True)
    day = lambda df: df.reindex(cal, method="ffill")
    R, M = day(ratio).to_numpy(), day(mom).to_numpy()
    rrg = day(lead.astype(float)).fillna(0).to_numpy() == 1
    rrg_fail = {1: day(fail1.astype(float)).fillna(1).to_numpy() == 1, 2: day(fail2.astype(float)).fillna(1).to_numpy() == 1}
    # relative return vs ACWI (DW Quant: 1/3/6/12 months, weights 10/20/30/40) on trading days 21/63/126/252
    A = (perf_bench if perf_bench is not None else sig_bench).reindex(cal).ffill().to_numpy(float)
    rel = C / A[:, None]
    def roc(n):
        r = np.full_like(rel, np.nan)
        r[n:] = (rel[n:] / rel[:-n] - 1.0) * 100.0
        return r
    r1, r3, r6, r12 = roc(21), roc(63), roc(126), roc(252)
    dwq = 0.1 * r1 + 0.2 * r3 + 0.3 * r6 + 0.4 * r12
    # market regime: ACWI above its 200-day average (known at that day's close)
    a200 = pd.Series(A, index=cal).rolling(200, min_periods=150).mean().to_numpy()
    regime = np.where(np.isnan(a200), True, A > a200)
    bil = np.zeros(T)
    if cash_px is not None:
        bil = cash_px.reindex(cal).ffill().pct_change().fillna(0).to_numpy(float)
    groups = [classify_group(((meta or {}).get(s) or {}).get("n"), ((meta or {}).get(s) or {}).get("bench"), s) for s in syms]
    return dict(syms=syms, C=C, O=O, ADV=ADV, cot=cot, both=both, rrg=rrg, rrg_fail=rrg_fail, score_swing=score_swing, dwq=dwq, r3=r3, r6=r6,
                regime=regime, bil=bil, R=R, M=M, exH=exH, exL=exL, groups=groups)


# ============================================================ the simulation of one version
def simulate(P, cal, names, cfg, start, max_pos=MAX_POS, cost=COST_PCT / 100.0, capital=100000.0):
    C, O, cot, both, rrg = P["C"], P["O"], P["cot"], P["both"], P["rrg"]
    syms, groups, regime, bil = P["syms"], P["groups"], P["regime"], P["bil"]
    T = len(cal)
    score = P["dwq"] if cfg["rank"] == "dwq" else P["score_swing"]
    rs_ok = (P["r3"] > 0) & (P["r6"] > 0) if cfg["entry_rs"] == "acwi" else both
    valid = ~np.isnan(score) & ~np.isnan(C)
    entry = cot & rrg & rs_ok & valid
    if cfg["adv"] > 0:
        entry &= (P["ADV"] >= cfg["adv"])
    fail = P["rrg_fail"][cfg["rrg_weeks"]]
    hold_ok = cot & ~fail & (both if cfg["exit_rs"] else True) & ~np.isnan(C)
    sc = np.nan_to_num(score, nan=-1e9)
    t0 = int(np.searchsorted(cal.values, np.datetime64(pd.Timestamp(start))))
    cash = capital
    pos, trades = {}, []
    eq, npos = np.full(T, np.nan), np.zeros(T)
    mh = cfg["min_hold"]

    def why(k, t):
        r = []
        if not cot[t, k]:
            r.append("Daily COT bearish")
        if cfg["exit_rs"] and not both[t, k]:
            r.append("Lost to benchmark on a side")
        if fail[t, k]:
            r.append("RRG not Leading" + (" (2 weeks)" if cfg["rrg_weeks"] == 2 else ""))
        return r

    def decide(t):
        sells = []
        for k in list(pos):
            if hold_ok[t, k]:
                continue
            if t - pos[k]["ei"] < mh and cot[t, k]:      # minimum hold: only a bearish COT may sell early
                continue
            sells.append((k, " + ".join(why(k, t)) or "Signal lost"))
        sold = {k for k, _ in sells}
        keep = [k for k in pos if k not in sold]
        occupied = {groups[k] for k in keep} if cfg["groups"] else set()
        buys = []
        if not cfg["regime"] or regime[t]:
            idx = np.nonzero(entry[t])[0]
            cands = [k for k in idx[np.argsort(-sc[t, idx], kind="stable")] if k not in pos]
            free = max_pos - len(keep)
            rest = []
            for k in cands:
                if cfg["groups"] and groups[k] in occupied:
                    continue
                if free > 0:
                    buys.append(int(k)); free -= 1
                    if cfg["groups"]:
                        occupied.add(groups[k])
                else:
                    rest.append(int(k))
            if free == 0 and rest and keep:
                old = [k for k in keep if t - pos[k]["ei"] >= mh]
                if old:
                    weakest = min(old, key=lambda k: sc[t, k])
                    occ2 = ({groups[k] for k in keep if k != weakest} | {groups[b] for b in buys}) if cfg["groups"] else set()
                    for k in rest:
                        if cfg["groups"] and groups[k] in occ2:
                            continue
                        if sc[t, k] - sc[t, weakest] >= cfg["margin"]:
                            sells.append((weakest, "Underperformer - replaced by %s" % syms[k]))
                            buys.append(k)
                        break
        return sells, buys

    decide_prev = ([], [])
    for t in range(t0, T):
        if t > t0:
            if cfg["regime"] and not regime[t - 1]:
                cash *= 1.0 + bil[t]                       # idle money earns the T-bill ETF return while the market filter is off
            sells, buys = decide_prev
            for k, reason in sells:
                if k not in pos:
                    continue
                p = pos.pop(k)
                px = O[t, k] * (1 - cost)
                cash += p["sh"] * px
                trades.append(dict(sym=syms[k], name=names.get(syms[k], syms[k]), group=groups[k], entry=str(cal[p["ei"]].date()), entry_px=round(p["ep0"], 4),
                                   exit=str(cal[t].date()), exit_px=round(float(O[t, k]), 4), days=int((cal[t] - cal[p["ei"]]).days),
                                   ret=round((px / p["ep"] - 1) * 100, 2), pnl=round(p["sh"] * (px - p["ep"]), 2), reason=reason, status="Closed"))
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
        eq[t] = cash + sum(p["sh"] * C[t, k] for k, p in pos.items())
        npos[t] = len(pos)
        decide_prev = decide(t)
    # ---- the situation on the last close
    sells, buys = decide_prev
    tl = T - 1
    swap_out = {k for k, r in sells if r.startswith("Underperformer")}
    nm = lambda k: names.get(syms[k], syms[k])
    pending = dict(exits=[dict(sym=syms[k], name=nm(k), group=groups[k], reason=r) for k, r in sells if k not in swap_out],
                   swaps=[dict(sym=syms[k], name=nm(k), group=groups[k], reason=r) for k, r in sells if k in swap_out],
                   buys=[dict(sym=syms[k], name=nm(k), group=groups[k], score=round(float(score[tl, k]), 2), price=round(float(C[tl, k]), 4)) for k in buys])
    openp = []
    for k, p in pos.items():
        cur = float(C[tl, k])
        openp.append(dict(sym=syms[k], name=nm(k), group=groups[k], entry=str(cal[p["ei"]].date()), entry_px=round(p["ep0"], 4), cmp=round(cur, 4),
                          days=int((cal[tl] - cal[p["ei"]]).days), ret=round((cur / p["ep"] - 1) * 100, 2), weight=round(p["sh"] * cur / eq[tl] * 100, 2),
                          score=round(float(score[tl, k]), 2) if not math.isnan(float(score[tl, k])) else None, cot=bool(cot[tl, k]), rs=bool(rs_ok[tl, k]), rrg=bool(rrg[tl, k]),
                          R=round(float(P["R"][tl, k]), 1), M=round(float(P["M"][tl, k]), 1), status="Open"))
    openp.sort(key=lambda r: -(r["score"] if r["score"] is not None else -1e9))
    for r in openp:
        trades.append(dict(sym=r["sym"], name=r["name"], group=r["group"], entry=r["entry"], entry_px=r["entry_px"], exit=None, exit_px=r["cmp"], days=r["days"], ret=r["ret"],
                           pnl=None, reason="Still held", status="Open"))
    held = set(pos)
    occupied = {groups[k] for k in held} if cfg["groups"] else set()
    watch = [int(k) for k in np.nonzero(entry[tl])[0] if k not in held]
    watch.sort(key=lambda k: -sc[tl, k])
    row = lambda k: dict(sym=syms[k], name=nm(k), group=groups[k], cmp=round(float(C[tl, k]), 4), score=round(float(score[tl, k]), 2),
                         R=round(float(P["R"][tl, k]), 1), M=round(float(P["M"][tl, k]), 1), r6=None if np.isnan(P["r6"][tl, k]) else round(float(P["r6"][tl, k]), 1),
                         blocked=bool(cfg["groups"] and groups[k] in occupied))
    watchlist = [row(k) for k in watch[:40]]
    cnt = cot[tl].astype(int) + rs_ok[tl].astype(int) + rrg[tl].astype(int)
    alm = [int(k) for k in np.nonzero((cnt == 2) & valid[tl])[0] if k not in held and (not cfg["adv"] or P["ADV"][tl, k] >= cfg["adv"])]
    alm.sort(key=lambda k: -sc[tl, k])
    almost = []
    for k in alm[:30]:
        d = row(k)
        d["missing"] = "Daily COT bearish" if not cot[tl, k] else ("RRG not Leading" if not rrg[tl, k] else "Not beating the benchmark")
        almost.append(d)
    return dict(eq=eq, npos=npos, t0=t0, trades=trades, open=openp, watchlist=watchlist, almost=almost, pending=pending, n_watch=len(watch), regime_on=bool(regime[tl]))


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
                calmar=round(cagr * 100 / abs(mdd), 2) if mdd else None, best_month=round(m.max() * 100, 2) if len(m) else None,
                worst_month=round(m.min() * 100, 2) if len(m) else None, pos_months=round((m > 0).mean() * 100, 1) if len(m) else None, years=round(yrs, 2)), dd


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
    return dict(closed=len(cl), open=len(trades) - len(cl), win_rate=round(float(w.mean() * 100), 1), avg_win=round(float(ret[w].mean()), 2) if w.any() else 0,
                avg_loss=round(float(ret[l].mean()), 2) if l.any() else 0,
                payoff=round(float(ret[w].mean() / abs(ret[l].mean())), 2) if w.any() and l.any() and ret[l].mean() != 0 else None,
                profit_factor=round(float(gw / gl), 2) if gl > 0 else None, expectancy=round(float(ret.mean()), 2), median=round(float(np.median(ret)), 2),
                best=round(float(ret.max()), 2), worst=round(float(ret.min()), 2), avg_days=round(float(days.mean()), 1), avg_days_win=round(float(days[w].mean()), 1) if w.any() else 0,
                avg_days_loss=round(float(days[l].mean()), 1) if l.any() else 0, max_consec_losses=int(best), reasons=reasons)


def yearly_returns(eq, bm):
    ye_p, ye_a = eq.resample("YE").last(), bm.resample("YE").last()
    out, pp, pa = [], eq.iloc[0], bm.iloc[0]
    for d in ye_p.index:
        out.append(dict(year=int(d.year), port=round(float((ye_p[d] / pp - 1) * 100), 2), acwi=round(float((ye_a[d] / pa - 1) * 100), 2)))
        pp, pa = ye_p[d], ye_a[d]
    return out


def summarize(S, cal, acwi, cfg):
    """One line per version for the comparison table (and the weekly curve for the chart)."""
    t0 = S["t0"]
    idx = cal[t0:]
    eq = pd.Series(S["eq"][t0:], index=idx)
    bm = acwi.reindex(cal).ffill().bfill()[t0:]
    full, _ = perf(eq)
    bfull, _ = perf(bm)
    splits = {}
    for key, a, b in (("a", None, "2022-12-31"), ("b", "2023-01-01", None)):
        e, bb = eq.loc[a:b], bm.loc[a:b]
        if len(e) > 30:
            p, _ = perf(e); q, _ = perf(bb)
            splits[key] = dict(cagr=p["cagr"], bench=q["cagr"], max_dd=p["max_dd"], bench_dd=q["max_dd"], start=str(e.index[0].date()), end=str(e.index[-1].date()))
    yr = yearly_returns(eq, bm)
    ts = trade_stats(S["trades"])
    closed = ts.get("closed", 0)
    wk = eq.groupby(eq.index.to_period("W-FRI")).tail(1).index
    return dict(id=cfg["id"], name=cfg["name"], desc=cfg["desc"], cagr=full["cagr"], bench_cagr=bfull["cagr"], total=full["total"], bench_total=bfull["total"],
                max_dd=full["max_dd"], bench_dd=bfull["max_dd"], sharpe=full["sharpe"], vol=full["vol"], win_rate=ts.get("win_rate"), profit_factor=ts.get("profit_factor"),
                payoff=ts.get("payoff"), expectancy=ts.get("expectancy"), trades=closed, trades_per_year=round(closed / full["years"], 0) if full["years"] else None,
                avg_days=ts.get("avg_days"), invested=round(float((S["npos"][t0:] / MAX_POS).mean() * 100), 0), years_beating=sum(1 for y in yr if y["port"] > y["acwi"]),
                years=len(yr), yearly=yr, split=splits, curve=[round(float(eq[x] / eq.iloc[0] * 100), 2) for x in wk], final=round(float(eq.iloc[-1]), 2)), \
        [str(x.date()) for x in wk], [round(float(bm[x] / bm.iloc[0] * 100), 2) for x in wk]


def rules_for(cfg):
    """The strategy rules as shown on the page."""
    rs = ("Beating Nasdaq Composite on both sides: it has gained more than the index since the index's latest swing high AND since its latest swing low."
          if cfg["entry_rs"] == "swing" else
          "Beating ACWI over 3 months AND 6 months (relative return above zero).")
    ex = ["the daily COT turns bearish", "RRG is not Leading for %s" % ("2 weeks in a row" if cfg["rrg_weeks"] == 2 else "a week")]
    if cfg["exit_rs"]:
        ex.append("it stops beating the benchmark on either side")
    out = dict(
        entry=[("1 · Relative strength", rs), ("2 · RRG Leading", "RS-Ratio above 100 and RS-Momentum above 100 (Improving does not qualify)."),
               ("3 · Daily COT bullish", "The daily Dow trend is up: the last change of trend was a bullish one.")],
        exit="Sell when " + (" or ".join(ex) if not cfg["exit_rs"] else ", or ".join(ex)) + "." + (" Relative strength is an entry test only." if not cfg["exit_rs"] else ""),
        rank=("Watchlist ETFs are ranked by relative return against ACWI over 1/3/6/12 months (weights 10/20/30/40)." if cfg["rank"] == "dwq" else
              "Watchlist ETFs are ranked by the average of the two 'beating the index' numbers."),
        swap="If the portfolio is full and a watchlist ETF scores at least %g points higher than the weakest holding%s, the weakest is sold and the watchlist ETF bought." % (
            cfg["margin"], " held 20+ days" if cfg["min_hold"] else ""),
        extra=[])
    if cfg["min_hold"]:
        out["extra"].append("Minimum hold %d trading days; only a bearish COT can sell earlier." % cfg["min_hold"])
    if cfg["regime"]:
        out["extra"].append("Market filter: no new buys while ACWI is below its 200-day average; idle slots earn the T-bill ETF (BIL) return.")
    if cfg["groups"]:
        out["extra"].append("One ETF per exposure group (S&P 500, India, gold, semiconductors, ...); a fund needs at least US$%s a day of average traded value." % format(int(cfg["adv"]), ","))
    return out


def build_output(P, S, cal, acwi, nasdaq, names, universe_info, cfg, variants):
    t0 = S["t0"]
    idx = cal[t0:]
    eq = pd.Series(S["eq"][t0:], index=idx)
    bm = acwi.reindex(cal).ffill().bfill()[t0:]
    nq = nasdaq.reindex(cal).ffill()[t0:]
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
    yearly = yearly_returns(eq, bm)
    monthly = {}
    for d, v in mp.items():
        monthly.setdefault(str(d.year), {})[int(d.month)] = round(float(v) * 100, 2)
    wk = eq.groupby(eq.index.to_period("W-FRI")).tail(1).index
    curve = dict(d=[str(x.date()) for x in wk], p=[round(float(eq[x] / eq.iloc[0] * 100), 2) for x in wk], a=[round(float(bm[x] / bm.iloc[0] * 100), 2) for x in wk],
                 q=[round(float(nq[x] / nq.iloc[0] * 100), 2) for x in wk], dd=[round(float(pdd[x] * 100), 2) for x in wk], dda=[round(float(add_[x] * 100), 2) for x in wk],
                 n=[int(S["npos"][t0:][idx.get_loc(x)]) for x in wk])
    tr = S["trades"]
    tstats = trade_stats(tr)
    return dict(
        updated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), asof=str(idx[-1].date()), start=str(idx[0].date()),
        version=dict(id=cfg["id"], name=cfg["name"], desc=cfg["desc"]), rules=rules_for(cfg), regime_on=S["regime_on"],
        params=dict(max_positions=MAX_POS, swap_margin=cfg["margin"], cost_pct=COST_PCT, cot_swing=COT_SWING, rs_swing=RS_L, signal_benchmark=SIG_NAME,
                    performance_benchmark=PERF_NAME, universe="US-listed ETFs", execution="next day open", min_hold=cfg["min_hold"]),
        universe=universe_info, stats=dict(portfolio=pstat, acwi=astat, nasdaq=nstat), relative=rel, trade_stats=tstats, yearly=yearly, monthly=monthly,
        exposure=round(float((S["npos"][t0:] / MAX_POS).mean() * 100), 1), avg_positions=round(float(S["npos"][t0:].mean()), 1),
        curve=curve, trades=tr, holdings=S["open"], watchlist=S["watchlist"], almost=S["almost"], pending=S["pending"], n_watch=S["n_watch"],
        variants=variants, capital=100000, final_value=round(float(eq.iloc[-1]), 2))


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
    rows = [a for a in json.loads(m.group(1)) if a.get("t") and "." not in a["t"] and "^" not in a["t"] and not EXCLUDE.search(str(a.get("n", "")))]   # US-listed only
    rows.sort(key=lambda a: -(a.get("vol") or 0))
    seen, out = set(), []
    for a in rows:
        if a["t"] not in seen:
            seen.add(a["t"]); out.append(a)
    return out[:TOP_N] if TOP_N > 0 else out


def _fetch(part, tries=4):
    waits = (20, 60, 150)
    for attempt in range(tries):
        try:
            data = yf.download(part, start=START_DL, interval="1d", group_by="ticker", auto_adjust=True, threads=True, progress=False)
            if data is not None and len(data):
                return data
            print("   no data (Yahoo may be limiting the requests)", flush=True)
        except Exception as e:
            print("   chunk failed:", type(e).__name__, flush=True)
        if attempt < tries - 1:
            time.sleep(waits[min(attempt, len(waits) - 1)])
    return None


def _frames_from(data, part, frames):
    bad = 0
    multi = isinstance(data.columns, pd.MultiIndex)
    for t in part:
        try:
            d = (data[t] if multi else data)
            cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in d.columns]
            df = clean_index(d[cols].dropna(subset=["High", "Low", "Close"]))
            if len(df) >= MIN_BARS:
                frames[t] = df
            else:
                bad += 1
        except Exception:
            bad += 1
    return bad


def download(tickers):
    """Daily bars for every ticker. A batch Yahoo refuses is retried after a cool-down, and failed batches get one more try at the end."""
    frames, failed, retry, consecutive = {}, 0, [], 0
    for i in range(0, len(tickers), CHUNK):
        part = tickers[i:i + CHUNK]
        print(f"  downloading {i + 1}-{i + len(part)} of {len(tickers)}", flush=True)
        data = _fetch(part)
        if data is None:
            retry.append(part)
            consecutive += 1
            cool = min(300, 90 * consecutive)
            print(f"   cooling down {cool}s", flush=True)
            time.sleep(cool)
            continue
        consecutive = 0
        failed += _frames_from(data, part, frames)
        time.sleep(2)
    if retry:
        print(f"  second try for {len(retry)} failed batch(es) after a 4 minute cool-down", flush=True)
        time.sleep(240)
        for part in retry:
            data = _fetch(part, tries=3)
            if data is None:
                failed += len(part)
            else:
                failed += _frames_from(data, part, frames)
            time.sleep(5)
    return frames, failed


def bench(ticker, required=True):
    try:
        d = yf.download(ticker, start=START_DL, interval="1d", auto_adjust=True, progress=False)
        if d is None or len(d) < 500:
            raise RuntimeError("too few rows")
        c = d["Close"].iloc[:, 0] if hasattr(d["Close"], "columns") else d["Close"]
        s = pd.Series(c.to_numpy(float), index=pd.DatetimeIndex(c.index))
        return clean_index(pd.DataFrame({"Close": s}))["Close"].dropna()
    except Exception as e:
        if required:
            raise RuntimeError("could not download %s (%s)" % (ticker, e))
        print("WARNING: could not download %s - cash will earn 0%%" % ticker)
        return None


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


def run_all(P, cal, names, acwi, nasdaq, universe_info, active=ACTIVE, versions=VERSIONS, out_path=None):
    """Runs every version. Returns (main output for the active version, {version id: output}). The summaries of all versions are inside every output."""
    summaries, results, vcurve = [], {}, None
    for cfg in versions:
        S = simulate(P, cal, names, cfg, START_BT)
        results[cfg["id"]] = S
        sm, dates, bcurve = summarize(S, cal, acwi, cfg)
        summaries.append(sm)
        vcurve = (dates, bcurve)
        print(f"  {cfg['id']} {cfg['name']:<24} CAGR {sm['cagr']:>6}% (ACWI {sm['bench_cagr']}%)  maxDD {sm['max_dd']}%  trades {sm['trades']}  PF {sm['profit_factor']}", flush=True)
    variants = dict(list=summaries, dates=vcurve[0], acwi=vcurve[1], active=active,
                    split_note="Part A = 2020-2022, part B = 2023 onward; a change is only worth keeping if it helps in both parts.")
    outs = {cfg["id"]: build_output(P, results[cfg["id"]], cal, acwi, nasdaq, names, universe_info, cfg, variants) for cfg in versions}
    return outs[active if active in outs else versions[-1]["id"]], outs


def main():
    if yf is None:
        raise SystemExit("yfinance is not installed")
    uni = page_universe()
    names = {a["t"]: a.get("n", a["t"]) for a in uni}
    meta = {a["t"]: a for a in uni}
    print(f"Universe: {len(uni)} US-listed ETFs (leveraged/inverse removed)")
    sigb, acwi = bench(SIG_BENCH), bench(PERF_BENCH)
    cash_px = bench(CASH_ETF, required=False)
    frames, failed = download([a["t"] for a in uni])
    if len(frames) < 50:
        raise SystemExit("only %d ETFs downloaded - stopping so the old file is kept" % len(frames))
    cal = sigb.index
    P = prepare(frames, sigb, cal, perf_bench=acwi, cash_px=cash_px, meta=meta)
    out, outs = run_all(P, cal, names, acwi, sigb, dict(requested=len(uni), loaded=len(frames), failed=failed))
    for vid, o in outs.items():
        write_json(OUT.replace(".json", "_%s.json" % vid), o)
    size = write_json(OUT, out)
    s = out["stats"]["portfolio"]
    print(f"Done. Active version {out['version']['id']}: {out['trade_stats'].get('closed', 0)} closed trades, CAGR {s['cagr']}% vs ACWI {out['stats']['acwi']['cagr']}%, max DD {s['max_dd']}% | {size // 1024} KB")


if __name__ == "__main__":
    main()
