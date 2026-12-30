#!/usr/bin/env python3
"""
Builds the small, fast files that the RH AI Agent reads (the big scanner files are too heavy to read on every question).

Reads  data/*.json   (everything your other scanners already write)
Writes data/agent/   catalog.json            what every data file is, when it was updated, its columns
                     digest/<file>.json      a short look at EVERY data file (so new files are covered automatically)
                     screen_<universe>.json  one wide table per universe (stocks / india_etf / global_etf), one row per symbol
                     cards_<universe>_<X>.json  full detail per symbol, split by first letter
                     models.json             every Quant Scan model: stats, holdings, latest changes, next rebalance
                     portfolios.json         model portfolios (long term, short term, ETF, global) and RH Global Opportunities
                     market.json             index trend / volatility regime, breadth, sectors, macro, RRG, signal counts

To add a NEW dataset later without touching this code: list it in agent/sources.json (see AGENT_SETUP.md).
Run:  python agent/build_agent_data.py
"""
import glob
import json
import math
import os
import re
import sys
import traceback
import datetime as dt

D = "data"
OUT = os.path.join(D, "agent")
LOG = []          # problems are written to the catalog instead of stopping the build


def say(msg):
    print(msg, flush=True)


def load(name):
    p = os.path.join(D, name)
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        LOG.append("could not read %s: %s" % (name, e))
        return None


def rnd(x, n=2):
    if isinstance(x, bool) or x is None:
        return x
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return None
        return round(x, n)
    return x


def sym(s):
    s = str(s or "").strip().upper()
    for suf in (".NS", ".BO"):
        if s.endswith(suf):
            s = s[:-len(suf)]
    return s


def write(name, obj, indent=None):
    os.makedirs(os.path.dirname(os.path.join(OUT, name)), exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":") if indent is None else None, indent=indent)
    return os.path.getsize(os.path.join(OUT, name))


def safe(label):
    """decorator: a failing source is logged and skipped, never fatal"""
    def deco(fn):
        def run(*a, **k):
            try:
                return fn(*a, **k)
            except Exception as e:
                LOG.append("%s failed: %s" % (label, e))
                traceback.print_exc()
                return None
        return run
    return deco


# ------------------------------------------------------------------ what each file is (plain words, used by the agent)
DESC = [
    (r"^quant_alerts_", "Quant Scan: next rebalance date and recent / pending model changes for one universe"),
    (r"^quant_log_", "Quant Scan: change log (entries / exits / swaps) for one universe"),
    (r"^quant_multi_(in|us)", "Quant Scan multi-asset models (Core-Satellite and CatBoost, India or US): equity + gold + debt + cash, regime, back-test"),
    (r"^quant_", "Quant Scan back-tested model library for one universe (stocks, india_etf, global_etf; suffix __Q = quarterly, __US = US-listed only)"),
    (r"^mp_long", "Long-term model portfolio (COT + relative strength, Nifty 500): open positions, signals, back-test"),
    (r"^mp_short", "Short-term model portfolio (COT + relative strength, Nifty 500): open positions, signals, back-test"),
    (r"^mp_backtest", "Model portfolio back-test signals and rules"),
    (r"^mp_", "Model portfolio (stocks / India ETF / global ETF): open positions, signals, trades, metrics"),
    (r"^model_portfolio", "Original Nifty 500 model portfolio: open positions, signals, trades"),
    (r"^global_model_portfolio", "Global ETF model portfolio (versions V0-V9, V9 = liquidity filter): rules, holdings, stats"),
    (r"^rh_global_opportunities", "RH Global Opportunities Fund: holdings, sleeves, allocation, look-through"),
    (r"^growth", "Fundamental Scanner: forward EPS / revenue growth, industry PE, fair value, analyst targets for ~3,200 Indian stocks"),
    (r"^quality_(stocks|india_etf|global_etf)\.json", "Quality tab: valuation and quality ratios (stocks: PE, PBV, ROE, ROCE, margins, growth) or ETF facts (AUM, expense ratio, returns, drawdown, Sharpe)"),
    (r"^quality_", "Cache / history behind the Quality tab"),
    (r"^strength_", "Strength: RRG-style RS-Ratio (R) and RS-Momentum (M) vs benchmark, plus COT daily / weekly / monthly trend flags per symbol"),
    (r"^mansfield_", "Mansfield relative strength (weekly W and daily D): value, stage, slope per symbol"),
    (r"^cotrs_", "COTRS signals: stocks / ETFs that turned up against the benchmark (days since, up %, still beating now)"),
    (r"^buy_watchlist_", "Buy watchlist: names with the strongest combined COT + relative strength score"),
    (r"^dw_(?!nifty)", "Dorsey-Wright relative-strength rank (0-100) per symbol"),
    (r"^dwq_", "DW Quant: relative performance vs benchmark over 1M/3M/6M/12M with a weighted score"),
    (r"^dw_nifty|^dwq_nifty", "Dorsey-Wright / DW Quant for Nifty sector and thematic indices"),
    (r"^rrg_", "Relative Rotation Graph: weekly RS-Ratio and RS-Momentum paths (quadrant = Leading / Weakening / Lagging / Improving)"),
    (r"^rs_long_", "Long-history relative strength series"),
    (r"^rs_", "Relative-strength rankings, groups and benchmark series"),
    (r"^dow_trend", "Dow-theory trend flips (Bullish / Bearish with trigger level), daily / hourly / weekly / monthly"),
    (r"^global_etf_cot", "COT (Dow swing) trend signals for global ETFs, by timeframe"),
    (r"^breakouts_", "Breakout scanners: 52-week high, all-time high, Bollinger breakout, volume breakout, candlestick (lists of symbols)"),
    (r"^breakout-scanner", "Raw breakout scanner output (large)"),
    (r"^bo_", "Breakout / Reversal scanner variants"),
    (r"^rv_", "Reversal scanner variants"),
    (r"^sr_", "Support and Resistance scanner variants"),
    (r"^patterns_", "Chart patterns (double bottom, triple bottom, V pattern ...) on daily and weekly"),
    (r"^breadth-history", "Market breadth history: % of index stocks above 200-day average"),
    (r"^breadth-extra", "Market breadth: new 52-week highs / lows and net high-low"),
    (r"^cot_breadth", "COT breadth history for indices"),
    (r"^(nifty50|nifty500|niftymidcap150|niftysc250|nasdaq100|nasdaqcomp|sp500)-price", "Index price history"),
    (r"^idx_history", "Nifty index price history (about 175 indices)"),
    (r"^etf-history|^global-etf-history", "ETF price history"),
    (r"^live\.json", "Live macro snapshot: sector moves, India VIX, USDINR, Brent, flows"),
    (r"^acwi_alloc", "ACWI constituents with weights and valuation"),
    (r"^us_etf", "US ETF valuation through look-through of holdings"),
    (r"^ratio_", "Ratio charts between indices / sectors"),
    (r"^tv_fields", "TradingView field list used by the fundamental fetch"),
    (r"^yahoo_cache", "Cache of Yahoo lookups"),
]


def describe(name):
    for pat, text in DESC:
        if re.search(pat, name):
            return text
    return None


# ------------------------------------------------------------------ generic digest of any json
def short(v, n=60):
    if isinstance(v, str):
        return v[:n]
    if isinstance(v, float):
        return rnd(v, 3)
    if isinstance(v, list):
        return [short(x, 30) for x in v[:5]] + (["..."] if len(v) > 5 else [])
    if isinstance(v, dict):
        return {k: short(x, 30) for k, x in list(v.items())[:6]}
    return v


def table_of(o):
    """find the main table in a json: returns (key, kind, rows) with kind 'dicts' | 'lists' | 'map'"""
    if isinstance(o, list) and o:
        if isinstance(o[0], dict):
            return "<top>", "dicts", o
        if isinstance(o[0], list):
            return "<top>", "lists", o
    if isinstance(o, dict):
        best = None
        for k, v in o.items():
            if isinstance(v, list) and len(v) > 5 and v and isinstance(v[0], (dict, list)) and not (isinstance(v[0], list) and v[0] and isinstance(v[0][0], (int, float)) and len(v[0]) < 3):
                if best is None or len(v) > len(best[2]):
                    best = (k, "dicts" if isinstance(v[0], dict) else "lists", v)
            elif isinstance(v, dict) and len(v) > 5:
                first = next(iter(v.values()))
                if isinstance(first, dict):
                    if best is None or len(v) > len(best[2]):
                        best = (k, "map", v)
        return best if best else (None, None, None)
    return None, None, None


def digest(name, o):
    d = {"file": name}
    if isinstance(o, dict):
        d["meta"] = {k: short(v) for k, v in o.items() if not (isinstance(v, (list, dict)) and len(json.dumps(v)) > 400)}
        d["keys"] = {k: (type(v).__name__ + ("(%d)" % len(v) if hasattr(v, "__len__") else "")) for k, v in list(o.items())[:60]}
    elif isinstance(o, list):
        d["n"] = len(o)
        d["first"] = short(o[0]) if o else None
        d["last"] = short(o[-1]) if o else None
    k, kind, rows = table_of(o)
    if rows is not None:
        n = len(rows)
        d["table"] = {"key": k, "rows": n, "kind": kind}
        if kind == "dicts":
            cols = []
            for r in rows[:50]:
                for c in r:
                    if c not in cols:
                        cols.append(c)
            d["table"]["columns"] = cols[:60]
            d["table"]["sample"] = [{c: short(v) for c, v in r.items()} for r in rows[:6]]
        elif kind == "lists":
            d["table"]["sample"] = [[short(x) for x in r[:12]] for r in rows[:6]]
            if isinstance(o, dict) and "cols" in o and isinstance(o["cols"], list):
                d["table"]["columns"] = o["cols"]
        else:
            items = list(rows.items())[:5]
            d["table"]["sample"] = {a: {c: short(v) for c, v in b.items()} for a, b in items}
            d["table"]["columns"] = list(items[0][1].keys())[:40]
    s = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
    if len(s) > 16000 and "table" in d:
        d["table"].pop("sample", None)
    return d


# ------------------------------------------------------------------ catalog + digests
def build_catalog():
    files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(D, "*.json")))
    cat = []
    for fn in files:
        p = os.path.join(D, fn)
        size = os.path.getsize(p)
        e = {"file": fn, "kb": round(size / 1024), "describe": describe(fn)}
        try:
            if size < 40e6:
                o = load(fn)
                if isinstance(o, dict):
                    e["asof"] = o.get("asof") or o.get("data_date") or o.get("updated")
                    k, kind, rows = table_of(o)
                    if rows is not None:
                        e["rows"] = len(rows)
                elif isinstance(o, list):
                    e["rows"] = len(o)
                    if o and isinstance(o[-1], list) and o[-1] and isinstance(o[-1][0], str):
                        e["asof"] = o[-1][0]
                dg = digest(fn, o)
                write("digest/%s" % fn, dg)
                if e["describe"] is None:
                    e["describe"] = "NEW / unlabelled dataset - see its digest. Top-level: " + ", ".join(list(dg.get("keys", {}).keys())[:10])
                del o
        except Exception as ex:
            LOG.append("digest %s failed: %s" % (fn, ex))
        cat.append(e)
    return cat


# ------------------------------------------------------------------ universe tables
STOCK_COLS = [
    ("name", "Company name"), ("sector", "Sector"), ("industry", "Industry"), ("cmp", "Last price"), ("mcap_cr", "Market cap, Rs crore"),
    ("pe", "Trailing PE"), ("ind_pe", "Industry PE"), ("eps_g1", "Fwd EPS growth FY1 %"), ("eps_g2", "Fwd EPS growth FY2 %"),
    ("rev_g1", "Fwd revenue growth FY1 %"), ("rev_g2", "Fwd revenue growth FY2 %"), ("ev_sales", "EV / Sales"),
    ("fv_diff", "Fair value vs CMP % (negative = trades above fair value)"), ("tgt1_up", "Analyst target 1Y upside %"), ("tgt2_up", "Analyst target 2Y upside %"),
    ("pbv", "Price / book"), ("roe", "ROE %"), ("roce", "ROCE %"), ("debt_eq", "Debt / equity"), ("opm", "Operating margin %"), ("npm", "Net margin %"),
    ("rev_g5", "Revenue growth 5Y %"), ("np_g5", "Net profit growth 5Y %"), ("div_yld", "Dividend yield %"), ("beta", "Beta"),
    ("rs_ratio", "RRG RS-Ratio vs Nifty 500 (above 100 = outperforming)"), ("rs_mom", "RRG RS-Momentum (above 100 = improving)"),
    ("rrg_quad", "RRG quadrant: Leading / Weakening / Lagging / Improving"),
    ("cot_d", "COT trend daily (1 up, -1 down)"), ("cot_w", "COT trend weekly"), ("cot_m", "COT trend monthly"), ("chg_pct", "Day change %"),
    ("bw_score", "Buy-watchlist strength score (0-100), blank = not on the list"), ("bw_since", "On buy watchlist since"),
    ("cotrs_days", "COTRS signal: days since it turned up (0 = today)"), ("cotrs_up_pct", "COTRS: % rise since signal level"), ("cotrs_beating", "COTRS: still beating benchmark now"),
    ("mans_w", "Mansfield RS weekly"), ("mans_stage_w", "Mansfield stage weekly (1 base, 2 advance, 3 top, 4 decline)"), ("mans_d", "Mansfield RS daily"),
    ("dw_rank", "Dorsey-Wright RS score 0-100 (100 = strongest)"), ("dwq_score", "DW Quant weighted relative-performance score"),
    ("rel_1m", "Relative return vs Nifty 500, 1M %"), ("rel_3m", "3M %"), ("rel_6m", "6M %"), ("rel_12m", "12M %"),
    ("dow_d", "Dow trend daily: Bullish/Bearish"), ("dow_d_days", "days since the daily Dow flip"), ("dow_w", "Dow trend weekly"), ("dow_w_days", "days since weekly flip"),
    ("dow_m", "Dow trend monthly"), ("dow_m_days", "days since monthly flip"),
    ("hi52", "1 = fresh 52-week-high breakout"), ("ath", "1 = fresh all-time-high breakout"), ("bb_bo", "1 = Bollinger upper-band breakout"), ("vol_bo", "1 = volume breakout"),
    ("pat_d", "Chart patterns on daily"), ("pat_w", "Chart patterns on weekly"),
    ("quant_models", "Quant Scan models that hold it today (comma list of model ids)"), ("in_mp_long", "1 = open in Long-term model portfolio"), ("in_mp_short", "1 = open in Short-term model portfolio"),
]

ETF_COLS = [
    ("name", "Fund name"), ("category", "Category"), ("cmp", "Last price"), ("ret_1y", "1Y return %"), ("ret_3y", "3Y return % (annualised)"), ("ret_5y", "5Y return %"),
    ("vol", "Volatility %"), ("max_dd", "Max drawdown %"), ("from_52h", "Distance from 52-week high %"), ("vs_200d", "Distance from 200-day average %"),
    ("sharpe", "Sharpe"), ("aum", "AUM"), ("exp_ratio", "Expense ratio %"), ("yld", "Yield %"), ("beta", "Beta"), ("family", "Fund family"), ("currency", "Currency"),
    ("rs_ratio", "RRG RS-Ratio"), ("rs_mom", "RRG RS-Momentum"), ("rrg_quad", "RRG quadrant"), ("cot_d", "COT daily"), ("cot_w", "COT weekly"), ("cot_m", "COT monthly"), ("chg_pct", "Day change %"),
    ("bw_score", "Buy-watchlist score"), ("bw_since", "On watchlist since"), ("cotrs_days", "COTRS days since"), ("cotrs_up_pct", "COTRS up %"), ("cotrs_beating", "COTRS beating now"),
    ("mans_w", "Mansfield weekly"), ("mans_stage_w", "Mansfield stage weekly"), ("mans_d", "Mansfield daily"),
    ("dw_rank", "Dorsey-Wright RS 0-100"), ("dwq_score", "DW Quant score"), ("rel_1m", "Relative 1M %"), ("rel_3m", "3M %"), ("rel_6m", "6M %"), ("rel_12m", "12M %"),
    ("dow_d", "Dow daily"), ("dow_d_days", "days since"), ("dow_w", "Dow weekly"), ("dow_w_days", "days since"), ("dow_m", "Dow monthly"), ("dow_m_days", "days since"),
    ("hi52", "52-week-high breakout"), ("ath", "all-time-high breakout"), ("bb_bo", "Bollinger breakout"), ("vol_bo", "volume breakout"),
    ("pat_d", "Patterns daily"), ("pat_w", "Patterns weekly"), ("quant_models", "Quant Scan models holding it"), ("in_model_pf", "1 = held in the ETF model portfolio"),
]


def quad(r, m):
    if r is None or m is None:
        return None
    return "Leading" if r >= 100 and m >= 100 else "Weakening" if r >= 100 else "Improving" if m >= 100 else "Lagging"


def ensure(R, s):
    if s not in R:
        R[s] = {}
    return R[s]


def put_all(R, s, **kw):
    r = ensure(R, s)
    for k, v in kw.items():
        if v is not None and v != "":
            r[k] = rnd(v)


@safe("growth")
def src_growth(R):
    g = load("growth.json")
    for x in (g or {}).get("rows", []):
        put_all(R, sym(x.get("s")), name=x.get("n"), sector=x.get("sec"), industry=x.get("ind"), cmp=x.get("cmp"), mcap_cr=x.get("mc"),
                pe=x.get("pe"), ind_pe=x.get("ipe"), eps_g1=x.get("eg1"), eps_g2=x.get("eg2"), rev_g1=x.get("rg1"), rev_g2=x.get("rg2"),
                ev_sales=x.get("evs"), fv_diff=x.get("fvd"), tgt1_up=x.get("t1d"), tgt2_up=x.get("t2d"))


@safe("quality stocks")
def src_quality_stocks(R):
    q = load("quality_stocks.json")
    for x in (q or {}).get("rows", []):
        s = sym(x.get("s"))
        r = ensure(R, s)
        put_all(R, s, name=r.get("name") or x.get("n"), sector=r.get("sector") or x.get("sec"), industry=r.get("industry") or x.get("ind"),
                cmp=r.get("cmp") or x.get("cmp"), mcap_cr=r.get("mcap_cr") or x.get("mc"), pe=r.get("pe") if r.get("pe") is not None else x.get("pe"),
                pbv=x.get("pbv"), roe=x.get("roe"), roce=x.get("roce"), debt_eq=x.get("de"), opm=x.get("opm"), npm=x.get("npm"),
                rev_g5=x.get("rev_g5"), np_g5=x.get("np_g5"), div_yld=x.get("dy"), beta=x.get("beta"))


@safe("quality etf")
def src_quality_etf(R, u):
    q = load("quality_%s.json" % u)
    for x in (q or {}).get("rows", []):
        put_all(R, sym(x.get("s")), name=x.get("n"), category=x.get("cat"), cmp=x.get("cmp"), ret_1y=x.get("r1"), ret_3y=x.get("c3"), ret_5y=x.get("c5"),
                vol=x.get("vol"), max_dd=x.get("mdd"), from_52h=x.get("h52"), vs_200d=x.get("sma200"), sharpe=x.get("sharpe"), aum=x.get("aum"),
                exp_ratio=x.get("er"), yld=x.get("yld"), beta=x.get("beta"), family=x.get("fam"), currency=x.get("cur"))


@safe("strength")
def src_strength(R, u):
    s = load("strength_%s.json" % u)
    for k, x in ((s or {}).get("rows") or {}).items():
        R_, M_ = x.get("R"), x.get("M")
        put_all(R, sym(k), name=x.get("n"), rs_ratio=R_, rs_mom=M_, rrg_quad=quad(R_, M_), cot_d=x.get("d"), cot_w=x.get("w"), cot_m=x.get("m"), chg_pct=x.get("ch"),
                cmp=x.get("c"))


@safe("buy watchlist")
def src_bw(R, u):
    b = load("buy_watchlist_%s.json" % u)
    for x in (b or {}).get("rows", []):
        put_all(R, sym(x.get("sym")), bw_score=x.get("score"), bw_since=x.get("since"), name=x.get("name"))


@safe("cotrs")
def src_cotrs(R, u):
    c = load("cotrs_%s.json" % u)
    for x in (c or {}).get("results", []):
        put_all(R, sym(x.get("symbol")), cotrs_days=x.get("days_since"), cotrs_up_pct=x.get("up_pct"), cotrs_beating=1 if x.get("beating_now") else 0, name=x.get("name"))


@safe("mansfield")
def src_mansfield(R, u):
    m = load("mansfield_%s.json" % u)
    for x in (m or {}).get("rows", []):
        w, d = x.get("W") or {}, x.get("D") or {}
        put_all(R, sym(x.get("s")), mans_w=w.get("m"), mans_stage_w=w.get("st"), mans_d=d.get("m"), name=x.get("n"))


@safe("dwq")
def src_dwq(R, u):
    d = load("dwq_%s.json" % u)
    for x in (d or {}).get("rows", []):
        if len(x) >= 7:
            put_all(R, sym(x[0]), name=x[1], dwq_score=x[2], rel_1m=x[3], rel_3m=x[4], rel_6m=x[5], rel_12m=x[6])


@safe("dw")
def src_dw(R, u):
    d = load("dw_%s.json" % u)
    for x in (d or {}).get("rows", []):
        if len(x) >= 3:
            put_all(R, sym(x[0]), name=x[1], dw_rank=x[2])


@safe("rrg")
def src_rrg(R, u):
    d = load("rrg_%s.json" % u)
    for x in (d or {}).get("rows", []):
        try:
            a, b = x[4], x[5]
            if isinstance(a, list) and isinstance(b, list) and a and b:
                put_all(R, sym(x[0]), name=x[1], rs_ratio=a[-1], rs_mom=b[-1], rrg_quad=quad(a[-1], b[-1]))
        except Exception:
            pass


@safe("dow trend")
def src_dow(R, u):
    files = {"d": "dow_trend.json", "w": "dow_trend_1W.json", "m": "dow_trend_1M.json"} if u == "stocks" else \
            {"d": "global_etf_cot.json", "w": "global_etf_cot_1W.json", "m": "global_etf_cot_1M.json"} if u == "global_etf" else {}
    for tf, fn in files.items():
        d = load(fn)
        for x in (d or {}).get("results", []):
            put_all(R, sym(x.get("symbol")), **{"dow_" + tf: x.get("direction"), "dow_%s_days" % tf: x.get("days_since")})


@safe("breakouts")
def src_breakouts(R, u):
    b = load("breakouts_%s.json" % u)
    if not b:
        return
    for key, col in (("hi", "hi52"), ("ath", "ath"), ("bb", "bb_bo"), ("vol", "vol_bo")):
        for x in b.get(key, []) or []:
            put_all(R, sym(x.get("s")), **{col: 1})


@safe("patterns")
def src_patterns(R, u):
    p = load("patterns_%s.json" % u)
    if not p:
        return
    names = {x["id"]: x["name"] for x in p.get("patterns", [])}
    for tf, col in (("D", "pat_d"), ("W", "pat_w")):
        for x in p.get(tf, []) or []:
            pats = sorted({names.get(q[0], str(q[0])) for q in x.get("p", []) if q})
            if pats:
                put_all(R, sym(x.get("s")), **{col: ", ".join(pats)})


@safe("quant holdings")
def src_quant_hold(R, u, extra_files=()):
    held = {}
    for fn in (("quant_%s.json" % u),) + tuple(extra_files):
        q = load(fn)
        for m in (q or {}).get("models", []):
            for h in m.get("holdings", []):
                held.setdefault(sym(h.get("s")), set()).add(m.get("id"))
    for s, ids in held.items():
        if s in R:
            R[s]["quant_models"] = ",".join(sorted(i for i in ids if i))


@safe("model portfolios membership")
def src_mp(R, u):
    files = {"stocks": [("mp_long.json", "in_mp_long"), ("mp_short.json", "in_mp_short")], "india_etf": [("mp_india_etf.json", "in_model_pf")],
             "global_etf": [("mp_global_etf.json", "in_model_pf"), ("global_model_portfolio.json", "in_model_pf")]}.get(u, [])
    for fn, col in files:
        d = load(fn)
        for x in (d or {}).get("open", []) or []:
            s = sym(x.get("s"))
            if s in R:
                R[s][col] = 1
        for x in (d or {}).get("holdings", []) or []:
            s = sym(x.get("s") or x.get("ticker"))
            if s in R:
                R[s][col] = 1


@safe("custom sources")
def src_custom(R, u):
    """agent/sources.json lets you add a new dataset without code:
       [{"file":"my_new_scan.json","universe":"stocks","table":"rows","symbol":"s","prefix":"mynew","columns":{"score":"My new score"}}]"""
    p = os.path.join("agent", "sources.json")
    if not os.path.exists(p):
        return
    extra = []
    for spec in json.load(open(p, encoding="utf-8")):
        if spec.get("universe") != u:
            continue
        o = load(spec["file"])
        rows = o.get(spec.get("table", "rows")) if isinstance(o, dict) else o
        for x in rows or []:
            kw = {}
            for col, label in spec.get("columns", {}).items():
                kw["%s_%s" % (spec.get("prefix", "x"), col)] = x.get(col)
            put_all(R, sym(x.get(spec.get("symbol", "s"))), **kw)
        for col, label in spec.get("columns", {}).items():
            extra.append(("%s_%s" % (spec.get("prefix", "x"), col), label))
    return extra


def build_universe(u):
    R = {}
    if u == "stocks":
        src_growth(R)
        src_quality_stocks(R)
    else:
        src_quality_etf(R, u)
    for fn in (src_strength, src_bw, src_cotrs, src_mansfield, src_dwq, src_dw, src_rrg, src_dow, src_breakouts, src_patterns, src_mp):
        fn(R, u)
    src_quant_hold(R, u, extra_files=("quant_multi_in.json",) if u == "stocks" else ())
    extra_cols = src_custom(R, u) or []
    cols = [c for c in (STOCK_COLS if u == "stocks" else ETF_COLS)] + extra_cols
    # keep only symbols that have a name and a price
    keep = {s: r for s, r in R.items() if s and r.get("name") and r.get("cmp") is not None}
    names = [c for c, _ in cols]
    used = [c for c in names if any(c in r for r in keep.values())]
    rows = []
    for s in sorted(keep):
        r = keep[s]
        rows.append([s] + [r.get(c) for c in used])
    first = {"stocks": "Indian stocks (NSE)", "india_etf": "Indian ETFs", "global_etf": "Global ETFs"}[u]
    desc = dict(cols)
    scr = {"universe": u, "label": first, "built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "columns": ["symbol"] + used,
           "col_desc": {c: desc.get(c, "") for c in used}, "rows": rows}
    n1 = write("screen_%s.json" % u, scr)
    # cards: same row, plus a few raw details, split by first letter so each file stays small
    shards = {}
    for s, r in keep.items():
        k = s[0] if s[0].isalpha() else "0"
        shards.setdefault(k, {})[s] = r
    for k, v in shards.items():
        write("cards_%s_%s.json" % (u, k), v)
    say("   %s: %d symbols, %d columns, screen file %d KB, %d card files" % (u, len(rows), len(used), n1 // 1024, len(shards)))
    return {"universe": u, "symbols": len(rows), "columns": used}


# ------------------------------------------------------------------ models
MODEL_STATS = ["start", "years", "total", "cagr", "bcagr", "excess", "vol", "sharpe", "sortino", "maxdd", "curdd", "calmar", "beta", "alpha", "turnover",
               "trades", "win", "pf", "hold_m", "open_n", "pos_months", "cost_drag"]


@safe("models")
def build_models():
    out = {"built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "files": {}}
    for p in sorted(glob.glob(os.path.join(D, "quant_*.json"))):
        fn = os.path.basename(p)
        if fn.startswith(("quant_alerts_", "quant_log_")):
            continue
        q = load(fn)
        if not q or "models" not in q:
            continue
        e = {"label": q.get("label"), "asof": q.get("asof"), "universe_size": q.get("eligible"), "freq": q.get("freq"), "next_rebal": q.get("next_rebal"),
             "bench": q.get("bench_name"), "models": {}}
        for m in q["models"]:
            st = m.get("stats") or {}
            mm = {"name": m.get("name"), "level": m.get("level"), "desc": (m.get("desc") or "")[:260], "rules": [r[:200] for r in (m.get("rules") or [])[:10]],
                  "stats": {k: rnd(st.get(k)) for k in MODEL_STATS if k in st},
                  "holdings": [{k: rnd(h.get(k)) for k in ("s", "n", "g", "w", "since", "ret")} for h in (m.get("holdings") or [])[:30]],
                  "cash": rnd(m.get("cash")), "last_rebal": m.get("last_rebal"), "changes": [[rnd(c) if not isinstance(c, str) else c for c in ch] for ch in (m.get("changes") or [])[:40]]}
            if m.get("extra"):
                ex = m["extra"]
                mm["extra"] = {k: (rnd(v) if not isinstance(v, (list, dict)) else v) for k, v in ex.items() if k in ("regime", "now", "avg", "lo", "hi", "bands", "turn_split")}
            if m.get("yearly"):
                mm["yearly"] = m["yearly"] if len(json.dumps(m["yearly"])) < 1500 else None
            e["models"][m["id"]] = mm
        out["files"][fn.replace(".json", "").replace("quant_", "")] = e
    out["alerts"] = {}
    for p in sorted(glob.glob(os.path.join(D, "quant_alerts_*.json"))):
        a = load(os.path.basename(p))
        if a:
            out["alerts"][a.get("id")] = {k: a.get(k) for k in ("label", "asof", "next_rebal", "pending")} | {"recent": (a.get("recent") or [])[:20]}
    n = write("models.json", out)
    say("   models.json %d KB (%d model files)" % (n // 1024, len(out["files"])))
    return {"files": list(out["files"].keys())}


# ------------------------------------------------------------------ portfolios
SKIP_KEYS = {"dates", "pf", "bm", "invested", "eq", "dd", "monthly", "weeks", "performance", "variants", "syms", "exposure", "cash_hist"}


def slim(o, depth=0, maxlist=30):
    if isinstance(o, dict):
        return {k: slim(v, depth + 1, maxlist) for k, v in o.items() if k not in SKIP_KEYS}
    if isinstance(o, list):
        if o and all(isinstance(x, (int, float)) for x in o[:5]) and len(o) > 12:
            return {"n": len(o), "last": rnd(o[-1]), "first": rnd(o[0])}
        r = [slim(x, depth + 1, maxlist) for x in o[:maxlist]]
        if len(o) > maxlist:
            r.append("... %d more" % (len(o) - maxlist))
        return r
    return rnd(o)


@safe("portfolios")
def build_portfolios():
    out = {"built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "portfolios": {}}
    for key, fn in (("long_term", "mp_long.json"), ("short_term", "mp_short.json"), ("stocks_cot_rs", "mp_stocks.json"), ("india_etf", "mp_india_etf.json"),
                    ("global_etf", "mp_global_etf.json"), ("nifty500_original", "model_portfolio.json"), ("global_model_v9", "global_model_portfolio.json"),
                    ("rh_global_opportunities", "rh_global_opportunities.json")):
        o = load(fn)
        if o is None:
            continue
        s = slim(o)
        if isinstance(s.get("config"), dict):
            s["config"] = {k: v for k, v in s["config"].items() if not isinstance(v, (list, dict))}
        out["portfolios"][key] = s
    n = write("portfolios.json", out)
    say("   portfolios.json %d KB" % (n // 1024))
    return list(out["portfolios"].keys())


# ------------------------------------------------------------------ market
def series_stats(arr):
    """arr = [[date, close], ...] -> trend and volatility facts"""
    if not arr or len(arr) < 260:
        return None
    px = [float(x[1]) for x in arr]
    dates = [x[0] for x in arr]
    last = px[-1]

    def ret(n):
        return round((last / px[-1 - n] - 1) * 100, 2) if len(px) > n else None
    sma200 = sum(px[-200:]) / 200
    hi52 = max(px[-252:])
    rets = [px[i] / px[i - 1] - 1 for i in range(len(px) - 60, len(px))]
    mean = sum(rets) / len(rets)
    vol60 = (sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)) ** 0.5 * math.sqrt(252) * 100
    above = last > sma200
    if above and vol60 < 14:
        reg = "Strong Bull (trend up, volatility under 14%)"
    elif above:
        reg = "Normal / High-Vol (trend up, volatility 14% or more)"
    else:
        reg = "Caution (below 200-day average)"
    return {"date": dates[-1], "close": rnd(last), "d1": ret(1), "w1": ret(5), "m1": ret(21), "m3": ret(63), "m6": ret(126), "y1": ret(252),
            "from_52w_high_pct": round((last / hi52 - 1) * 100, 2), "above_200dma": above, "pct_vs_200dma": round((last / sma200 - 1) * 100, 2),
            "vol60_ann_pct": round(vol60, 1), "regime_trend_vol_only": reg}


@safe("market")
def build_market():
    out = {"built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "note": "regime_trend_vol_only uses the Core-Satellite rulebook trend and 14% volatility lines; the full regime also needs the portfolio drawdown."}
    idx = {}
    for key, fn in (("Nifty 50", "nifty50-price.json"), ("Nifty 500", "nifty500-price.json"), ("Nifty Midcap 150", "niftymidcap150-price.json"),
                    ("Nifty Smallcap 250", "niftysc250-price.json"), ("S&P 500", "sp500-price.json"), ("Nasdaq 100", "nasdaq100-price.json"), ("Nasdaq Composite", "nasdaqcomp-price.json")):
        st = series_stats(load(fn))
        if st:
            idx[key] = st
    out["indices"] = idx
    br = {}
    for key, fn in (("Nifty 50", "breadth-history-nifty50.json"), ("Nifty 500", "breadth-history.json"), ("Midcap 150", "breadth-history-midcap150.json"),
                    ("Smallcap 250", "breadth-history-sc250.json"), ("S&P 500", "breadth-history-sp500.json"), ("Nasdaq 100", "breadth-history-nasdaq100.json"),
                    ("Nasdaq Composite", "breadth-history-nasdaqcomp.json")):
        a = load(fn)
        if a and len(a) > 25:
            br[key] = {"date": a[-1][0], "pct_above_200dma": rnd(a[-1][1]), "month_ago": rnd(a[-22][1]), "3m_ago": rnd(a[-64][1]) if len(a) > 64 else None}
    out["breadth_pct_above_200dma"] = br
    hl = {}
    for fn in ("breadth-extra.json", "breadth-extra-nasdaq.json"):
        b = load(fn) or {}
        for k, v in b.items():
            try:
                hl[k] = {"date": v["dates"][-1], "new_highs": v["newHighs"][-1], "new_lows": v["newLows"][-1], "net": v["netHL"][-1]}
            except Exception:
                pass
    out["new_highs_lows_latest"] = hl
    lv = load("live.json")
    if lv:
        out["live"] = {k: lv.get(k) for k in ("sectors", "macro", "asof")}
    rr = load("rrg_nifty_indices.json")
    if rr:
        q = {"Leading": [], "Improving": [], "Weakening": [], "Lagging": []}
        for x in rr.get("rows", []):
            try:
                a, b = x[4], x[5]
                qd = quad(a[-1], b[-1])
                q[qd].append({"index": x[0], "rs_ratio": rnd(a[-1]), "rs_mom": rnd(b[-1]), "4w_ago_ratio": rnd(a[-5]) if len(a) > 5 else None})
            except Exception:
                pass
        for k in q:
            q[k].sort(key=lambda z: -z["rs_ratio"])
            q[k] = q[k][:25]
        out["sector_rrg_vs_nifty500"] = {"asof": rr.get("asof"), **q}
    dq = load("dwq_nifty_indices.json")
    if dq:
        rows = sorted(dq.get("rows", []), key=lambda r: -(r[2] or 0))
        out["index_dwq_leaders"] = [[r[0], rnd(r[2]), rnd(r[3]), rnd(r[4]), rnd(r[5]), rnd(r[6])] for r in rows[:12]]
        out["index_dwq_laggards"] = [[r[0], rnd(r[2])] for r in rows[-8:]]
        out["index_dwq_columns"] = ["index", "score", "rel_1m", "rel_3m", "rel_6m", "rel_12m"]
    sig = {}
    b = load("breakouts_stocks.json") or {}
    sig["stocks_52w_high_breakouts"] = len(b.get("hi", []) or [])
    sig["stocks_all_time_high_breakouts"] = len(b.get("ath", []) or [])
    sig["stocks_bollinger_breakouts"] = len(b.get("bb", []) or [])
    sig["stocks_volume_breakouts"] = len(b.get("vol", []) or [])
    c = load("cotrs_stocks.json") or {}
    sig["stocks_cotrs_new_today_or_yesterday"] = sum(1 for x in c.get("results", []) if (x.get("days_since") or 9) <= 1)
    w = load("buy_watchlist_stocks.json") or {}
    sig["stocks_buy_watchlist_count"] = w.get("count")
    sig["stocks_buy_watchlist_new_today"] = w.get("new_today")
    d = load("dow_trend.json") or {}
    r = d.get("results", [])
    sig["stocks_dow_daily_bullish_flips_0_1d"] = sum(1 for x in r if x.get("direction") == "Bullish" and (x.get("days_since") or 9) <= 1)
    sig["stocks_dow_daily_bearish_flips_0_1d"] = sum(1 for x in r if x.get("direction") == "Bearish" and (x.get("days_since") or 9) <= 1)
    out["signal_counts"] = sig
    n = write("market.json", out)
    say("   market.json %d KB" % (n // 1024))
    return {"indices": list(idx.keys())}


# ------------------------------------------------------------------ main
def main():
    os.makedirs(OUT, exist_ok=True)
    say("Building agent data ...")
    catalog = build_catalog()
    uni = [build_universe(u) for u in ("stocks", "india_etf", "global_etf")]
    models = build_models()
    pf = build_portfolios()
    mk = build_market()
    brief_meta = None
    p = os.path.join(OUT, "brief.json")
    if os.path.exists(p):
        try:
            b = json.load(open(p, encoding="utf-8"))
            brief_meta = {"generated": b.get("generated"), "headline": b.get("headline")}
        except Exception:
            pass
    write("catalog.json", {
        "built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "tools_hint": "screen_<universe>.json, cards_<universe>_<LETTER>.json, models.json, portfolios.json, market.json, digest/<file>",
        "universes": uni, "models": models, "portfolios": pf, "market": mk, "latest_brief": brief_meta,
        "problems": LOG[:40], "files": catalog})
    say("catalog: %d data files described; %d problem(s) logged" % (len(catalog), len(LOG)))
    for m in LOG[:10]:
        say("   ! " + m)


if __name__ == "__main__":
    main()
