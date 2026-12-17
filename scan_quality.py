"""
Fundamentals / Quality scan  ->  data/quality_<universe>.json      (universe: stocks | india_etf | global_etf)

stocks      : one request to TradingView's public scanner (no extra package needed) for every NSE stock - ROE, ROCE, D/E, margins,
              P/E, P/B, EPS / sales / operating-profit / net-profit growth (1 year and 5 year where TradingView has them).
              The script first asks TradingView which fields exist and picks the matching ones, then writes
              data/quality_fields.json so you can see exactly which ratios were found.
              Industry P/E and industry P/B are the median of the industry inside this scan.
ETFs        : Yahoo Finance - price vs NAV, AUM (and its month-on-month change from the history this script keeps),
              expense ratio, yield, 1 / 3 / 5 year returns, volatility, drawdown.
"""
import json, math, os, re, sys, time
from datetime import datetime, timezone

import requests

UNI = (sys.argv[1] if len(sys.argv) > 1 else "stocks").strip()
OUT = os.environ.get("Q_OUT", "data/quality_%s.json" % UNI)
CACHE = "data/quality_cache_%s.json" % UNI
HIST = "data/quality_hist_%s.json" % UNI
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36", "Content-Type": "application/json", "Origin": "https://www.tradingview.com", "Referer": "https://www.tradingview.com/"}


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def today():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def age_days(ds):
    try:
        return (datetime.now(timezone.utc) - datetime.strptime(ds, "%Y-%m-%d").replace(tzinfo=timezone.utc)).days
    except Exception:
        return 10 ** 6


def num(v, d=2):
    try:
        v = float(v)
        return round(v, d) if math.isfinite(v) else None
    except Exception:
        return None


# ------------------------------------------------------------------ stocks (TradingView)
# metric key -> candidate TradingView field names, in order of preference.  "~text" = regular expression over all field names.
CANDS = {
    "pe": ["price_earnings_ttm"],
    "pbv": ["price_book_fq", "price_book_ratio"],
    "ps": ["price_sales_current", "price_sales_ratio"],
    "evebitda": ["enterprise_value_ebitda_ttm"],
    "eps": ["earnings_per_share_diluted_ttm", "earnings_per_share_basic_ttm"],
    "eps_g1": ["earnings_per_share_diluted_yoy_growth_ttm", "earnings_per_share_diluted_yoy_growth_fy", "~earnings_per_share.*yoy_growth"],
    "eps_g5": ["~earnings_per_share.*(cagr|growth).*5y", "~eps.*5y"],
    "roe": ["return_on_equity", "return_on_equity_fq"],
    "roce": ["return_on_capital_employed", "~capital_employed", "return_on_invested_capital"],
    "roa": ["return_on_assets", "return_on_assets_fq"],
    "de": ["debt_to_equity", "debt_to_equity_fq"],
    "cr": ["current_ratio", "current_ratio_fq"],
    "icr": ["~interest_cover", "~times_interest"],
    "opm": ["operating_margin", "operating_margin_ttm"],
    "npm": ["net_margin", "net_margin_ttm"],
    "gpm": ["gross_margin", "gross_margin_ttm"],
    "fcfm": ["free_cash_flow_margin_ttm", "~free_cash_flow_margin"],
    "rev": ["total_revenue_ttm", "total_revenue"],
    "rev_g1": ["total_revenue_yoy_growth_ttm", "total_revenue_yoy_growth_fy", "~revenue.*yoy_growth"],
    "rev_g5": ["~(total_revenue|revenue|sales).*(cagr|growth).*5y"],
    "op": ["oper_income_ttm", "operating_income_ttm", "~oper.*income_ttm"],
    "op_g1": ["oper_income_yoy_growth_ttm", "operating_income_yoy_growth_ttm", "~oper.*income.*yoy_growth"],
    "op_g5": ["~oper.*income.*5y"],
    "np": ["net_income_ttm", "net_income"],
    "np_g1": ["net_income_yoy_growth_ttm", "net_income_yoy_growth_fy", "~net_income.*yoy_growth"],
    "np_g5": ["~net_income.*5y"],
    "fcf": ["free_cash_flow_ttm", "free_cash_flow"],
    "dy": ["dividends_yield_current", "dividend_yield_recent", "dividends_yield"],
    "pledge": ["~pledg"],
    "promoter": ["~promoter"],
    "beta": ["beta_1_year"],
}
BASE = ["name", "description", "sector", "industry", "market_cap_basic", "close"]


def tv_fields(market):
    try:
        r = requests.post("https://scanner.tradingview.com/%s/metainfo" % market, headers=UA, data=json.dumps({"query": {"types": []}}), timeout=40)
        r.raise_for_status()
        j = r.json()
        return [f["n"] for f in j.get("fields", []) if isinstance(f, dict) and "n" in f]
    except Exception as e:
        print("could not read TradingView's field list:", str(e)[:150])
        return []


def resolve(names):
    got, missing = {}, []
    ns = set(names)
    for k, cands in CANDS.items():
        pick = None
        for c in cands:
            if c.startswith("~"):
                rx = re.compile(c[1:])
                hit = sorted([n for n in names if rx.search(n) and not n.endswith(("_h", "_l")) and "|" not in n], key=len)
                if hit:
                    pick = hit[0]
                    break
            elif not names or c in ns:
                pick = c
                break
        if pick:
            got[k] = pick
        else:
            missing.append(k)
    return got, missing


def scan_stocks():
    names = tv_fields("india")
    got, missing = resolve(names)
    print("TradingView fields found: %d of %d (%s)" % (len(got), len(CANDS), ", ".join(sorted(got))), flush=True)
    if missing:
        print("not available from TradingView:", ", ".join(missing), flush=True)
    cols = list(BASE)
    inv = {}
    for k, f in got.items():
        if f not in cols:
            cols.append(f)
    body = {"filter": [{"left": "exchange", "operation": "equal", "right": "NSE"}, {"left": "type", "operation": "equal", "right": "stock"}],
            "options": {"lang": "en"}, "markets": ["india"], "symbols": {"query": {"types": []}, "tickers": []}, "columns": cols,
            "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"}, "range": [0, 4000]}
    rows, tries = None, 0
    while rows is None and tries < 40:
        tries += 1
        r = requests.post("https://scanner.tradingview.com/india/scan", headers=UA, data=json.dumps(body), timeout=90)
        if r.status_code == 200:
            rows = r.json().get("data", [])
            break
        m = re.search(r'[Uu]nknown field ["\']?([A-Za-z0-9_\.\|\[\]]+)', r.text)
        if r.status_code == 400 and m and m.group(1) in cols:
            bad = m.group(1)
            print("  dropping unknown field", bad)
            cols.remove(bad)
            for k in [k for k, f in got.items() if f == bad]:
                got.pop(k)
                missing.append(k)
            body["columns"] = cols
            continue
        raise SystemExit("TradingView scan failed: HTTP %s %s" % (r.status_code, r.text[:200]))
    if not rows:
        raise SystemExit("TradingView returned no rows")
    ix = {c: i for i, c in enumerate(cols)}
    out = []
    for d in rows:
        v = d["d"]
        sym = str(d["s"]).split(":")[-1]
        row = {"s": sym, "n": v[ix["description"]] or v[ix["name"]] or sym, "sec": v[ix["sector"]], "ind": v[ix["industry"]],
               "mc": num((v[ix["market_cap_basic"]] or 0) / 1e7, 0), "cmp": num(v[ix["close"]])}
        for k, f in got.items():
            x = v[ix[f]] if f in ix else None
            row[k] = num(x, 2)
        if row.get("rev") is not None:
            row["rev"] = num(row["rev"] / 1e7, 0)          # crore
        if row.get("op") is not None:
            row["op"] = num(row["op"] / 1e7, 0)
        if row.get("np") is not None:
            row["np"] = num(row["np"] / 1e7, 0)
        if row.get("fcf") is not None:
            row["fcf"] = num(row["fcf"] / 1e7, 0)
        out.append(row)
    # industry medians
    by = {}
    for r in out:
        by.setdefault(r.get("ind") or "Other", []).append(r)

    def med(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2] if xs else None
    for ind, rs in by.items():
        pe = med([r["pe"] for r in rs if r.get("pe") and 0 < r["pe"] < 300])
        pb = med([r["pbv"] for r in rs if r.get("pbv") and 0 < r["pbv"] < 60])
        for r in rs:
            r["ipe"] = num(pe)
            r["ipbv"] = num(pb)
            r["pe_vs"] = num((r["pe"] / pe - 1) * 100, 0) if pe and r.get("pe") and r["pe"] > 0 else None
            r["pbv_vs"] = num((r["pbv"] / pb - 1) * 100, 0) if pb and r.get("pbv") and r["pbv"] > 0 else None
    os.makedirs("data", exist_ok=True)
    json.dump({"updated": now(), "found": got, "missing": sorted(set(missing)), "all_fields_seen": len(names)}, open("data/quality_fields.json", "w"), indent=1)
    if names:
        json.dump(sorted(names), open("data/tv_fields.json", "w"))
    return {"updated": now(), "uni": UNI, "count": len(out), "found": sorted(got), "missing": sorted(set(missing)), "rows": out}


# ------------------------------------------------------------------ ETFs (Yahoo)
def page_list(var_name):
    text = open("index.html", encoding="utf-8").read()
    m = re.search(r"var\s+%s\s*=\s*(\[.*?\]);\s*\n" % var_name, text, re.S)
    if not m:
        raise SystemExit("could not find %s inside index.html (is index.html in the repo's main folder?)" % var_name)
    return json.loads(m.group(1))


def etf_universe():
    out = []
    if UNI == "india_etf":
        for a in page_list("TREE"):
            t = str(a.get("t", "")).strip().upper()
            if t:
                out.append((t + ".NS", t, a.get("sub") or t, str(a.get("cat") or "ETF")))
    else:
        for a in page_list("GLOBAL_ETFS"):
            t = str(a.get("t", "")).strip()
            if t:
                out.append((t, t, a.get("n", t), str(a.get("cat") or "")))
        out = out[:int(os.environ.get("Q_GLOBAL_N", 700))]
    seen, res = set(), []
    for u in out:
        if u[0] not in seen:
            seen.add(u[0])
            res.append(u)
    return res


class RateStop(Exception):
    pass


def guarded(fn, state):
    """Run a Yahoo call; wait and retry when Yahoo says too many requests."""
    for wait in (20, 60, 120, None):
        try:
            r = fn()
            state["fails"] = 0
            return r
        except Exception as e:
            msg = (type(e).__name__ + " " + str(e)).lower()
            if "rate" in msg or "429" in msg or "too many" in msg:
                if wait:
                    print("   Yahoo is limiting requests - waiting %ss" % wait, flush=True)
                    time.sleep(wait)
                    continue
                state["fails"] = state.get("fails", 0) + 1
                if state["fails"] >= 3:
                    raise RateStop()
            return None
    return None


def cagr(a, b, yrs):
    return ((b / a) ** (1 / yrs) - 1) * 100 if a and b and a > 0 and b > 0 else None


def scan_etfs():
    import numpy as np
    import pandas as pd
    import yfinance as yf
    uni = etf_universe()
    print("%s: %d ETFs" % (UNI, len(uni)), flush=True)
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    hist = json.load(open(HIST)) if os.path.exists(HIST) else {}
    # prices in bulk
    closes = {}
    tk = [u[0] for u in uni]
    for i in range(0, len(tk), 80):
        chunk = tk[i:i + 80]
        try:
            df = yf.download(chunk, period="6y", interval="1d", auto_adjust=True, progress=False, group_by="ticker", threads=True)
        except Exception as e:
            print("  download failed:", str(e)[:100])
            continue
        for t in chunk:
            try:
                s = (df[t]["Close"] if len(chunk) > 1 else df["Close"]).dropna()
                if len(s) > 60:
                    closes[t] = s
            except Exception:
                pass
        print("  prices %d/%d" % (min(i + 80, len(tk)), len(tk)), flush=True)
    state, new = {}, 0
    MAXNEW = int(os.environ.get("Q_MAX_NEW", 350))
    for t, sym, name, cat in uni:
        c = cache.get(t)
        if c and age_days(c.get("d", "")) < 7:
            continue
        if new >= MAXNEW:
            break

        def go():
            info = yf.Ticker(t).info or {}
            return {"nav": num(info.get("navPrice"), 4), "aum": num(info.get("totalAssets"), 0), "er": num(info.get("netExpenseRatio") or info.get("annualReportExpenseRatio"), 3),
                    "yld": num(info.get("yield") or info.get("trailingAnnualDividendYield"), 4), "px": num(info.get("regularMarketPrice") or info.get("previousClose"), 4),
                    "beta": num(info.get("beta3Year") or info.get("beta"), 2), "fam": info.get("fundFamily"), "ycat": info.get("category"), "cur": info.get("currency"),
                    "pe": num(info.get("trailingPE"), 1), "ytd": num(info.get("ytdReturn"), 2)}
        try:
            d = guarded(go, state)
        except RateStop:
            print("Yahoo keeps refusing - stopping look-ups, cache kept")
            break
        new += 1
        if d:
            d["d"] = today()
            cache[t] = d
        time.sleep(0.4)
    json.dump(cache, open(CACHE, "w"), separators=(",", ":"))
    out = []
    for t, sym, name, cat in uni:
        s = closes.get(t)
        c = cache.get(t, {})
        r = {"s": sym, "n": name, "cat": cat, "y": t}
        if s is not None:
            last = float(s.iloc[-1])
            n = len(s)

            def back(days):
                i = n - 1 - days
                return float(s.iloc[i]) if i >= 0 else None
            r["cmp"] = num(last, 2)
            r["r1"] = num((last / back(252) - 1) * 100, 1) if back(252) else None
            r["c3"] = num(cagr(back(756), last, 3), 1)
            r["c5"] = num(cagr(back(1260), last, 5), 1)
            ret = s.pct_change().dropna()
            r["vol"] = num(float(ret.iloc[-252:].std()) * math.sqrt(252) * 100, 1) if len(ret) > 60 else None
            w = s.iloc[-756:]
            r["mdd"] = num(float((w / w.cummax() - 1).min()) * 100, 1)
            r["h52"] = num((last / float(s.iloc[-252:].max()) - 1) * 100, 1)
            r["sma200"] = num((last / float(s.iloc[-200:].mean()) - 1) * 100, 1) if n >= 200 else None
            r["sharpe"] = num(((r["c3"] or 0) - 6) / r["vol"], 2) if r.get("c3") is not None and r.get("vol") else None
        for k in ("nav", "aum", "er", "yld", "beta", "fam", "ycat", "cur"):
            if c.get(k) is not None:
                r[k] = c[k]
        px = r.get("cmp") or c.get("px")
        if c.get("nav") and px:
            r["pnav"] = num((px / c["nav"] - 1) * 100, 2)
        if c.get("aum"):
            h = hist.setdefault(t, [])
            if not h or age_days(h[-1][0]) >= 6:
                h.append([today(), c["aum"]])
                del h[:-30]
            old = [x for x in h if 25 <= age_days(x[0]) <= 60]
            if old:
                r["aum_mom"] = num((c["aum"] / old[-1][1] - 1) * 100, 1)
        out.append(r)
    json.dump(hist, open(HIST, "w"), separators=(",", ":"))
    return {"updated": now(), "uni": UNI, "count": len(out), "rows": out}


def main():
    res = scan_stocks() if UNI == "stocks" else scan_etfs()
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    json.dump(res, open(OUT, "w"), separators=(",", ":"))
    print("wrote %s: %d rows" % (OUT, res["count"]))


if __name__ == "__main__":
    main()
