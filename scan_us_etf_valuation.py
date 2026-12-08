#!/usr/bin/env python3
"""
Growth & Valuation of US-listed ETFs, built from the stocks inside each ETF (same idea as the Indian ETF view).
  1. ETF holdings + weights: Yahoo's top holdings of each ETF (usually the top ~10, i.e. a part of the fund - the share covered is shown as "Coverage").
  2. For every holding stock: price, trailing EPS, EPS estimate for the current year (0y) and next year (+1y), industry PE (median of the stocks fetched, same Yahoo industry).
  3. ETF numbers = the stocks' numbers added up with their weights (earnings added up, like the Indian ETF view):
       EPS growth next year = sum(w x EPS+1y / price) / sum(w x EPS0y / price) - 1
       fair value vs price  = weighted average of (industry PE x trailing EPS / price)
       target vs price      = weighted average of (industry PE x EPS+1y / price)
Writes data/us_etf_valuation.json (read by Growth & Valuation -> US ETFs) and data/us_etf_cache.json (so each run only fetches what is old).
Env: USV_MIN_VOL (avg volume, default 10000), USV_MAX_NEW (max Yahoo lookups per run, default 2500), USV_HOLD_DAYS (30), USV_EPS_DAYS (6)
"""
import json, math, os, statistics, sys, time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None

OUT = os.environ.get("USV_OUT", "data/us_etf_valuation.json")
CACHE = os.environ.get("USV_CACHE", "data/us_etf_cache.json")
MIN_VOL = float(os.environ.get("USV_MIN_VOL", 10000))
MAX_NEW = int(os.environ.get("USV_MAX_NEW", 2500))
HOLD_DAYS = int(os.environ.get("USV_HOLD_DAYS", 30))
EPS_DAYS = int(os.environ.get("USV_EPS_DAYS", 6))
SKIP_CATS = {"Commodities", "Fixed Income"}
RATE_WAITS = (20, 60, 150)
PAUSE = float(os.environ.get("USV_PAUSE", 0.4))
BAND_MIN_PEERS = 8
FUND_SYMBOLS = ()


def today():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def age_days(ds):
    try:
        return (datetime.now(timezone.utc) - datetime.strptime(ds, "%Y-%m-%d").replace(tzinfo=timezone.utc)).days
    except Exception:
        return 10 ** 6


def num(v):
    try:
        v = float(v)
        return v if math.isfinite(v) else None
    except Exception:
        return None


class RateStop(Exception):
    pass


def guarded(fn, state):
    """Run a Yahoo call; wait and retry when Yahoo says 'too many requests'. Raises RateStop when Yahoo keeps refusing."""
    for i in range(len(RATE_WAITS) + 1):
        try:
            r = fn()
            state["fails"] = 0
            return r
        except Exception as e:
            msg = (type(e).__name__ + " " + str(e)).lower()
            if "rate" in msg or "429" in msg or "too many" in msg:
                if i < len(RATE_WAITS):
                    print(f"   Yahoo is limiting requests - waiting {RATE_WAITS[i]}s", flush=True)
                    time.sleep(RATE_WAITS[i])
                    continue
                state["fails"] = state.get("fails", 0) + 1
                if state["fails"] >= 3:
                    raise RateStop()
                return None
            return None
    return None


def load_etfs():
    """US-listed ETFs from the GLOBAL_ETFS list inside index.html (the same list the other scans use)."""
    import re
    text = open(os.environ.get("USV_PAGE", "index.html"), encoding="utf-8").read()
    m = re.search(r"var\s+GLOBAL_ETFS\s*=\s*(\[.*?\]);\s*\n", text, re.S)
    if not m:
        raise SystemExit("could not find GLOBAL_ETFS inside index.html")
    out = []
    for r in json.loads(m.group(1)):
        t = str(r.get("t", "")).strip()
        if "." in t or not t or (r.get("cat") or "") in SKIP_CATS:
            continue
        vol = num(r.get("vol")) or 0
        if vol >= MIN_VOL:
            out.append(dict(t=t, n=str(r.get("n", t)).strip(), cat=r.get("cat") or "", vol=vol))
    out.sort(key=lambda x: -x["vol"])
    return out


ISSUER_LOG = {}


def _known_issuer(name):
    try:
        import us_issuer_holdings as UI
        return UI.issuer_of(name)[0] is not None
    except Exception:
        return False


def get_holdings(t, name=""):
    """-> (holdings, source). The fund company's full list when we can read it, otherwise Yahoo's top-10."""
    try:
        import us_issuer_holdings as UI
        label, fn = UI.issuer_of(name)
    except Exception:
        label, fn = None, None
    if fn:
        try:
            h = fn(t, name)
            ISSUER_LOG.setdefault(label, [0, 0])[0] += 1
            return h, label
        except Exception as e:
            ISSUER_LOG.setdefault(label, [0, 0])[1] += 1
            if ISSUER_LOG[label][1] <= 3:
                print(f"   {label} holdings for {t} not read ({type(e).__name__}: {str(e)[:80]}) - using Yahoo's top 10", flush=True)
    return get_holdings_yahoo(t), "Yahoo top 10"


def get_holdings_yahoo(t):
    fd = yf.Ticker(t).funds_data
    df = fd.top_holdings
    res = []
    if df is None or len(df) == 0:
        return res
    col = [c for c in df.columns if "percent" in str(c).lower()]
    ncol = [c for c in df.columns if "name" in str(c).lower()]
    for sym, row in df.iterrows():
        w = num(row[col[0]]) if col else None
        if not sym or w is None or w <= 0:
            continue
        res.append([str(sym).strip(), round(w * 100 if w <= 1.0001 else w, 3), (str(row[ncol[0]]) if ncol else "")[:40]])
    return res


def get_stock(s):
    tk = yf.Ticker(s)
    info = tk.info or {}
    out = dict(n=(info.get("shortName") or info.get("longName") or s)[:40], sec=info.get("sector") or "", ind=info.get("industry") or "",
               p=num(info.get("currentPrice") or info.get("regularMarketPrice")), eps_ttm=num(info.get("trailingEps")), pe=num(info.get("trailingPE")))
    e0 = e1 = None
    try:
        ee = tk.earnings_estimate
        if ee is not None and len(ee):
            e0 = num(ee.loc["0y", "avg"]) if "0y" in ee.index else None
            e1 = num(ee.loc["+1y", "avg"]) if "+1y" in ee.index else None
    except Exception:
        pass
    if e1 is None:
        e1 = num(info.get("forwardEps"))
    if e0 is None:
        e0 = out["eps_ttm"]
    out.update(e0=e0, e1=e1)
    return out


def prices(tickers):
    px = {}
    for i in range(0, len(tickers), 100):
        part = tickers[i:i + 100]
        try:
            d = yf.download(part, period="7d", interval="1d", group_by="ticker", auto_adjust=False, progress=False, threads=True)
            multi = isinstance(d.columns, pd.MultiIndex)
            for t in part:
                try:
                    c = (d[t] if multi else d)["Close"].dropna()
                    if len(c):
                        px[t] = float(c.iloc[-1])
                except Exception:
                    pass
        except Exception as e:
            print("   price batch failed:", type(e).__name__, flush=True)
        time.sleep(1)
    return px


def build(cache, etfs, px_etf):
    """Pure calculation from the cache -> output dict (no Yahoo calls)."""
    stocks = cache["stocks"]
    # industry PE: median trailing PE of stocks with a positive PE <= 100; the industry, or the sector when the industry has too few peers
    by_ind, by_sec = {}, {}
    for s, r in stocks.items():
        pe = r.get("pe")
        if pe and 0 < pe <= 100:
            by_ind.setdefault(r.get("ind"), []).append(pe)
            by_sec.setdefault(r.get("sec"), []).append(pe)
    allpe = [p for v in by_ind.values() for p in v]
    glob = statistics.median(allpe) if allpe else None

    def ipe(r):
        a = by_ind.get(r.get("ind")) or []
        if len(a) >= BAND_MIN_PEERS:
            return statistics.median(a)
        b = by_sec.get(r.get("sec")) or []
        return statistics.median(b) if len(b) >= BAND_MIN_PEERS else glob

    sd, used = {}, set()
    out_etfs = []
    clamp = lambda v, lo, hi: max(lo, min(hi, v))
    for e in etfs:
        h = cache["holdings"].get(e["t"])
        if not h or not h.get("h"):
            continue
        items = []
        for sym, w, nm in h["h"]:
            r = stocks.get(sym)
            if not r or not r.get("p") or r["p"] <= 0:
                continue
            items.append((sym, w, r))
        if len(items) < 2:
            continue
        tw = sum(w for _, w, _ in items)
        E0 = E1 = Wg = Wpe = Epe = Wpf = Epf = Wfv = Sfv = Wt = St = 0.0
        cov = 0.0
        for sym, w, r in items:
            f = w / tw
            p, e0, e1, et = r["p"], r.get("e0"), r.get("e1"), r.get("eps_ttm")
            ip = ipe(r)
            if et and et > 0:
                Wpe += f; Epe += f * et / p
                if ip:
                    Wfv += f; Sfv += f * clamp(ip * et / p, 0.2, 5)
            if e1 and e1 > 0:
                Wpf += f; Epf += f * e1 / p; cov += w
                if ip:
                    Wt += f; St += f * clamp(ip * e1 / p, 0.2, 5)
                if e0 and e0 > 0:
                    Wg += f; E0 += f * e0 / p; E1 += f * e1 / p
            used.add(sym)
        d = lambda a, b: a / b if b > 0 else None
        egA = (E1 / E0 - 1) * 100 if E0 > 0 else None
        fvR, t1R = d(Sfv, Wfv), d(St, Wt)
        out_etfs.append(dict(t=e["t"], n=e["n"], cat=e["cat"], cmp=px_etf.get(e["t"]), nh=len(items), cov=round(cov, 1), src=h.get("src") or "Yahoo top 10",
                             eg=None if egA is None else round(egA, 2), pe=None if not Epe else round(d(Wpe, Epe), 2), pef=None if not Epf else round(d(Wpf, Epf), 2),
                             fvd=None if fvR is None else round((fvR - 1) * 100, 2), t1d=None if t1R is None else round((t1R - 1) * 100, 2),
                             h=[[sym, round(w, 2)] for sym, w, _ in items]))
    for s in used:
        r = stocks[s]
        ip = ipe(r)
        p, e0, e1, et = r["p"], r.get("e0"), r.get("e1"), r.get("eps_ttm")
        sd[s] = dict(n=r.get("n"), sec=r.get("sec"), p=round(p, 2), pe=None if not r.get("pe") else round(r["pe"], 1), ipe=None if not ip else round(ip, 1),
                     eg=round((e1 / e0 - 1) * 100, 1) if e0 and e0 > 0 and e1 else None,
                     fvd=round((clamp(ip * et / p, 0.2, 5) - 1) * 100, 1) if ip and et and et > 0 else None,
                     t1d=round((clamp(ip * e1 / p, 0.2, 5) - 1) * 100, 1) if ip and e1 and e1 > 0 else None)
    return dict(updated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), universe=len(etfs), built=len(out_etfs), stocks=sd, etfs=out_etfs)


def write(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    text = json.dumps(obj, separators=(",", ":"), allow_nan=False)
    json.loads(text)
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)
    return len(text)


def main():
    if yf is None:
        raise SystemExit("yfinance is not installed")
    etfs = load_etfs()
    print(f"US ETFs in the list with average volume >= {MIN_VOL:,.0f}: {len(etfs)}", flush=True)
    try:
        cache = json.load(open(CACHE))
    except Exception:
        cache = {}
    cache.setdefault("holdings", {}); cache.setdefault("stocks", {})
    state, new = {}, 0
    try:
        for e in etfs:                                       # 1. holdings (liquid ETFs first)
            c = cache["holdings"].get(e["t"])
            if c and c.get("src") and age_days(c.get("d")) < (7 if c["src"] == "Yahoo top 10" and _known_issuer(e["n"]) else HOLD_DAYS):
                continue                                     # (an older entry without a source, or a fund-company fallback, is fetched again)
            if new >= MAX_NEW:
                break
            r = guarded(lambda: get_holdings(e["t"], e["n"]), state)
            new += 1
            if r is not None:
                cache["holdings"][e["t"]] = dict(d=today(), h=r[0], src=r[1])
            time.sleep(PAUSE)
        weight = {}                                          # 2. the stocks those ETFs hold, biggest weights first
        for e in etfs:
            for sym, w, _ in (cache["holdings"].get(e["t"], {}).get("h") or []):
                weight[sym] = weight.get(sym, 0) + w
        for sym in sorted(weight, key=lambda s: -weight[s]):
            c = cache["stocks"].get(sym)
            if c and age_days(c.get("d")) < EPS_DAYS:
                continue
            if new >= MAX_NEW:
                break
            r = guarded(lambda: get_stock(sym), state)
            new += 1
            if r is not None:
                r["d"] = today()
                cache["stocks"][sym] = r
            time.sleep(PAUSE)
    except RateStop:
        print("Yahoo keeps refusing requests - stopping early and saving what was fetched", flush=True)
    for k, (ok, bad) in ISSUER_LOG.items():
        print(f"Full holdings from {k}: {ok} read, {bad} failed", flush=True)
    print(f"Yahoo lookups this run: {new} | holdings cached: {len(cache['holdings'])} | stocks cached: {len(cache['stocks'])}", flush=True)
    # 3. today's prices of the stocks and the ETFs (cheap batch download)
    syms = list(cache["stocks"])
    px = prices(syms + [e["t"] for e in etfs])
    for s in syms:
        if s in px:
            cache["stocks"][s]["p"] = px[s]
    write(CACHE, cache)
    out = build(cache, etfs, {e["t"]: px.get(e["t"]) for e in etfs})
    if out["built"] < 5 and not os.path.exists(OUT):
        print("Too few ETFs built yet - writing the file anyway; the next runs fill in more.", flush=True)
    size = write(OUT, out)
    print(f"Done: {out['built']} of {len(etfs)} ETFs built, {len(out['stocks'])} stocks, {size // 1024} KB", flush=True)


if __name__ == "__main__":
    main()
