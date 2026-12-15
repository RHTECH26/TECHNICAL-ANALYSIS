#!/usr/bin/env python3
"""
ACWI allocation data for the INDEX ALLOCATION tab.

 1. Full holdings of the iShares MSCI ACWI ETF (ACWI) - every stock with its weight, GICS sector and country (location). Read from ishares.com.
    If that download fails, put the file you downloaded from the ACWI page on ishares.com (Holdings -> Download) at  index_lists/acwi_holdings.csv  and it is used instead.
 2. Valuation and growth for the largest US-listed holdings from Yahoo Finance: market cap, trailing PE, trailing EPS, next-year EPS growth, next-year revenue growth.
    Holdings outside the US are not looked up (their Yahoo symbols differ by exchange), so the coverage % of every figure on the page is shown.
    Looked-up values are cached in data/acwi_cache.json (refreshed every EPS_DAYS days, MAX_NEW lookups per run).

Writes data/acwi_alloc.json.      Usage: python scan_acwi_alloc.py
"""
import csv, io, json, os, re, time
from datetime import datetime, timezone

import yfinance as yf

import us_issuer_holdings as U
import scan_us_etf_valuation as V

OUT = os.environ.get("ACWI_OUT", "data/acwi_alloc.json")
CACHE = os.environ.get("ACWI_CACHE", "data/acwi_cache.json")
LOCAL = os.path.join("index_lists", "acwi_holdings.csv")
TOP_US = int(os.environ.get("ACWI_TOP_US", 450))      # largest US holdings that get Yahoo fundamentals
MAX_NEW = int(os.environ.get("ACWI_MAX_NEW", 900))
EPS_DAYS = int(os.environ.get("ACWI_EPS_DAYS", 6))
PAUSE = float(os.environ.get("ACWI_PAUSE", 0.4))


def num(v):
    return V.num(v)


def _looks_ok(txt):
    return any(l.lstrip('"\ufeff \t').lower().startswith("ticker") for l in txt.splitlines()[:80])


def read_holdings():
    txt, src = None, ""
    if os.path.exists(LOCAL):
        txt = open(LOCAL, encoding="utf-8-sig", errors="replace").read()
        src = "file index_lists/acwi_holdings.csv"
        if not _looks_ok(txt):
            print("index_lists/acwi_holdings.csv has no 'Ticker' header row - ignoring it")
            txt = None
    if txt is None:
        urls = []
        if not U._ISH:
            try:
                U.ishares("IVV")
            except Exception as e:
                print("iShares product list not readable:", str(e)[:120])
        if U._ISH.get("ACWI"):
            urls.append("https://www.ishares.com" + U._ISH["ACWI"])
        urls.append("https://www.ishares.com/us/products/239600/ishares-msci-acwi-etf")
        tails = ["/1467271812596.ajax?fileType=csv&fileName=ACWI_holdings&dataType=fund",
                 "/1467271812596.ajax?tab=all&fileType=csv&fileName=ACWI_holdings&dataType=fund",
                 "/1467271812596.ajax?fileType=csv&dataType=fund"]
        for u in urls:
            for t in tails:
                try:
                    r = U._get(u + t, headers={"Referer": u, "Accept": "text/csv,*/*"})
                    r.encoding = "utf-8"
                    tx = r.text
                except Exception as e:
                    print("  failed", u + t, str(e)[:100])
                    continue
                if _looks_ok(tx):
                    txt, src = tx, "iShares (ishares.com)"
                    break
                print("  no holdings table at", u + t, "- first characters:", repr(tx[:150]))
            if txt:
                break
    if txt is None:
        raise SystemExit("Could not read the ACWI holdings from iShares. Fix: open https://www.ishares.com/us/products/239600/ishares-msci-acwi-etf , click 'Detailed Holdings and Analytics' > Download (CSV), "
                         "upload that file to the repo as index_lists/acwi_holdings.csv and run this action again.")
    m = re.search(r'Fund Holdings as of,\s*"?([^"\n]+?)"?\s*$', txt, re.M)
    asof = m.group(1).strip() if m else ""
    rows = U._csv_after(txt, "Ticker")
    out = []
    for r in rows:
        if (r.get("Asset Class") or "").strip().lower() != "equity":
            continue
        w = U._pct(r.get("Weight (%)"))
        t = (r.get("Ticker") or "").strip()
        if not w or w <= 0 or not t or t == "-":
            continue
        out.append(dict(t=t, n=(r.get("Name") or "").strip()[:42], sec=(r.get("Sector") or "").strip() or "Other", cty=(r.get("Location") or "").strip() or "Other",
                        w=round(w, 4), ex=(r.get("Exchange") or "").strip()))
    if len(out) < 500:
        raise SystemExit("only %d equity rows were read from the ACWI holdings - nothing written" % len(out))
    return out, src, asof


def key(h):
    return U._sym(h["t"]) or h["t"].replace(".", "-")


def get_stock(s, state):
    def go():
        tk = yf.Ticker(s)
        info = tk.info or {}
        d = dict(mc=num(info.get("marketCap")), pe=num(info.get("trailingPE")), eps_ttm=num(info.get("trailingEps")), p=num(info.get("currentPrice") or info.get("regularMarketPrice")))
        e0 = e1 = rg = None
        try:
            ee = tk.earnings_estimate
            if ee is not None and len(ee):
                e0 = num(ee.loc["0y", "avg"]) if "0y" in ee.index else None
                e1 = num(ee.loc["+1y", "avg"]) if "+1y" in ee.index else None
        except Exception:
            pass
        try:
            re_ = tk.revenue_estimate
            if re_ is not None and len(re_) and "+1y" in re_.index:
                g = num(re_.loc["+1y", "growth"])
                rg = None if g is None else g * 100
        except Exception:
            pass
        if e1 is None:
            e1 = num(info.get("forwardEps"))
        if e0 is None:
            e0 = d["eps_ttm"]
        d.update(e0=e0, e1=e1, rg=rg)
        return d
    return V.guarded(go, state)


def main():
    hold, src, asof = read_holdings()
    print(f"ACWI: {len(hold)} holdings read from {src} (as of {asof})", flush=True)
    cache = {}
    if os.path.exists(CACHE):
        try:
            cache = json.load(open(CACHE))
        except Exception:
            cache = {}
    us = [h for h in hold if h["cty"] == "United States" and re.fullmatch(r"[A-Z]{1,5}", h["t"].replace(".", "").replace("-", ""))]
    us.sort(key=lambda h: -h["w"])
    todo = us[:TOP_US]
    state, new = {}, 0
    for h in todo:
        s = key(h)
        c = cache.get(s)
        if c and V.age_days(c.get("d", "")) < EPS_DAYS:
            continue
        if new >= MAX_NEW:
            break
        try:
            d = get_stock(s, state)
        except V.RateStop:
            print("Yahoo keeps refusing - stopping the look-ups for this run (the cache is kept)", flush=True)
            break
        new += 1
        if d:
            d["d"] = V.today()
            cache[s] = d
        time.sleep(PAUSE)
        if new % 50 == 0:
            print(f"  {new} looked up", flush=True)
    os.makedirs(os.path.dirname(CACHE) or ".", exist_ok=True)
    json.dump(cache, open(CACHE, "w"), separators=(",", ":"))
    rows = []
    for h in hold:
        r = [h["t"], h["n"], h["sec"], h["cty"], h["w"]]
        c = cache.get(key(h)) if h["cty"] == "United States" else None
        if c:
            e0, e1 = c.get("e0"), c.get("e1")
            eg = (e1 / e0 - 1) * 100 if e0 and e1 and e0 > 0 and e1 > 0 else None
            r += [c.get("mc"), c.get("pe"), c.get("eps_ttm"), e1, None if eg is None else round(eg, 1), None if c.get("rg") is None else round(c["rg"], 1), c.get("p")]
        rows.append(r)
    cov = sum(h["w"] for h, r in zip(hold, rows) if len(r) > 5 and r[6])
    payload = dict(updated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), asof=asof, source=src, count=len(rows), looked_up=sum(1 for r in rows if len(r) > 5),
                   coverage_pe=round(cov / sum(h["w"] for h in hold) * 100, 1), cols=["t", "n", "sec", "cty", "w", "mc", "pe", "eps_ttm", "eps1", "eg1", "rg1", "cmp"], rows=rows)
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    json.dump(payload, open(OUT, "w"), separators=(",", ":"))
    print(f"Done. {len(rows)} holdings | {payload['looked_up']} with Yahoo data ({payload['coverage_pe']}% of the weight with a PE) | {os.path.getsize(OUT)//1024} KB", flush=True)


if __name__ == "__main__":
    main()
