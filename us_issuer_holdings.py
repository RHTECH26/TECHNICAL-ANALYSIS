"""
Full holdings of US ETFs straight from the fund companies' own downloads (iShares, SPDR / State Street, Invesco, Vanguard, Global X, First Trust).
Every function returns [[symbol, weight_percent, name], ...] for the stocks in the fund (cash, futures and bonds are dropped), or raises.
Symbols are turned into Yahoo format (BRK.B -> BRK-B). Foreign shares that come without an exchange suffix cannot be matched and are skipped.
These links are the fund companies' public download links; if one of them changes, only that company falls back to Yahoo's top-10 list.
"""
import csv, io, json, re
from datetime import datetime, timedelta, timezone

import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36", "Accept": "*/*"}
TIMEOUT = 40
_ISH = {}


def _get(url, **kw):
    r = requests.get(url, headers=dict(UA, **kw.pop("headers", {})), timeout=TIMEOUT, **kw)
    r.raise_for_status()
    return r


def _sym(s):
    s = str(s or "").strip().upper().replace("/", "-").replace(" ", "-")
    s = {"BRKB": "BRK-B", "BRKA": "BRK-A", "BFB": "BF-B", "BFA": "BF-A"}.get(s, s)
    if s in ("", "-", "--", "N/A", "NAN", "CASH", "USD") or not re.fullmatch(r"[A-Z0-9]{1,6}(-[A-Z])?(\.[A-Z]{1,2})?", s):
        return None
    return re.sub(r"^([A-Z]+)\.([A-Z])$", r"\1-\2", s)


def _pct(v):
    try:
        return float(str(v).replace("%", "").replace(",", "").strip())
    except Exception:
        return None


def _clean(rows):
    out, seen = [], set()
    for sym, w, nm in rows:
        sym, w = _sym(sym), _pct(w)
        if sym and w and w > 0 and sym not in seen:
            seen.add(sym)
            out.append([sym, round(w, 4), str(nm or "")[:40]])
    if not out:
        raise ValueError("no stock rows")
    return out


def _csv_after(text, first_cell):
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.lstrip('"﻿').lower().startswith(first_cell.lower()):
            return list(csv.DictReader(io.StringIO("\n".join(lines[i:]))))
    raise ValueError("header not found")


# ---------------- iShares
def ishares(t, name=""):
    if not _ISH:
        j = _get("https://www.ishares.com/us/product-screener/product-screener-v3.1.jsn?dcrPath=/templatedata/config/product-screener-v3/data/en/us-ishares/ishares-product-screener-backend-config&siteEntryPassthrough=true").json()
        data = j if isinstance(j, list) else j.get("data", j)
        for k, v in (data.items() if isinstance(data, dict) else enumerate(data)):
            if isinstance(v, dict):
                tk = (v.get("localExchangeTicker") or {}).get("r") if isinstance(v.get("localExchangeTicker"), dict) else v.get("localExchangeTicker")
                url = (v.get("productPageUrl") or {}).get("r") if isinstance(v.get("productPageUrl"), dict) else v.get("productPageUrl")
                if tk and url:
                    _ISH[str(tk).upper()] = url
    url = _ISH.get(t.upper())
    if not url:
        raise ValueError("not in the iShares list")
    txt = _get("https://www.ishares.com" + url + "/1467271812596.ajax?fileType=csv&fileName=%s_holdings&dataType=fund" % t).text
    rows = _csv_after(txt, "Ticker")
    return _clean([(r.get("Ticker"), r.get("Weight (%)"), r.get("Name")) for r in rows if (r.get("Asset Class") or "Equity").strip().lower() == "equity"])


# ---------------- State Street (SPDR)
def spdr(t, name=""):
    import pandas as pd
    raw = _get("https://www.ssga.com/us/en/intermediary/etfs/library-content/products/fund-data/etfs/us/holdings-daily-us-en-%s.xlsx" % t.lower()).content
    df = pd.read_excel(io.BytesIO(raw), header=None)
    h = next(i for i in range(min(len(df), 25)) if str(df.iloc[i, 0]).strip().lower() == "name")
    df.columns = [str(c).strip() for c in df.iloc[h]]
    df = df.iloc[h + 1:]
    sc = "Ticker" if "Ticker" in df.columns else "Identifier"
    return _clean([(r[sc], r["Weight"], r["Name"]) for _, r in df.iterrows()])


# ---------------- Invesco
def invesco(t, name=""):
    j = _get("https://dng-api.invesco.com/cache/v1/accounts/en_US/shareclasses/%s/holdings/fund?idType=ticker&productType=ETF" % t.upper()).json()
    hs = j.get("holdings") if isinstance(j, dict) else j
    return _clean([(h.get("ticker"), h.get("percentageOfTotalNetAssets"), h.get("issuerName") or h.get("name")) for h in hs if str(h.get("securityTypeName") or h.get("assetClass") or "equity").lower().find("equity") >= 0 or "stock" in str(h.get("securityTypeName") or "").lower() or not (h.get("securityTypeName") or h.get("assetClass"))])


# ---------------- Vanguard
def vanguard(t, name=""):
    j = _get("https://investor.vanguard.com/investment-products/etfs/profile/api/%s/portfolio-holding/stock" % t.upper(), headers={"Referer": "https://investor.vanguard.com/"}).json()
    ents = (j.get("fund") or {}).get("entity") or j.get("holdings") or []
    return _clean([(e.get("ticker"), e.get("percentWeight"), e.get("longName") or e.get("shortName")) for e in ents])


# ---------------- Global X
def globalx(t, name=""):
    last = None
    for back in range(0, 8):
        d = (datetime.now(timezone.utc) - timedelta(days=back)).strftime("%Y%m%d")
        try:
            txt = _get("https://assets.globalxetfs.com/funds/holdings/%s_full-holdings_%s.csv" % (t.upper(), d)).text
            rows = _csv_after(txt, "Ticker")
            wk = next((k for k in rows[0] if "net assets" in k.lower() or "weight" in k.lower()), None)
            return _clean([(r.get("Ticker"), r.get(wk), r.get("Name")) for r in rows])
        except Exception as e:
            last = e
    raise last


# ---------------- First Trust
def firsttrust(t, name=""):
    import pandas as pd
    html = _get("https://www.ftportfolios.com/Retail/etf/etfholdings.aspx?Ticker=%s" % t.upper()).text
    for tb in pd.read_html(io.StringIO(html)):
        cols = {str(c).strip().lower(): c for c in tb.columns}
        wc = next((cols[k] for k in cols if "weight" in k), None)
        ic = next((cols[k] for k in cols if k in ("identifier", "ticker", "symbol")), None)
        nc = next((cols[k] for k in cols if "name" in k), None)
        if wc is not None and ic is not None:
            return _clean([(r[ic], r[wc], r[nc] if nc is not None else "") for _, r in tb.iterrows()])
    raise ValueError("no holdings table")


# ---------------- VanEck (the holdings sit in an HTML table on the fund's download page)
def vaneck(t, name=""):
    import pandas as pd
    slug = re.sub(r"[^a-z0-9]+", "-", re.sub(r"\bvaneck\b|\bvectors\b", "", str(name), flags=re.I).lower()).strip("-")
    last = None
    for sl in dict.fromkeys([slug + "-" + t.lower(), re.sub(r"-?%s$" % t.lower(), "", slug) + "-" + t.lower()]):
        try:
            html = _get("https://www.vaneck.com/us/en/investments/%s/downloads/holdings/" % sl).text
            for tb in pd.read_html(io.StringIO(html)):
                cols = {str(c).strip().lower(): c for c in tb.columns}
                tc = next((cols[k] for k in cols if k in ("ticker", "symbol")), None)
                wc = next((cols[k] for k in cols if "net assets" in k or "weight" in k), None)
                nc = next((cols[k] for k in cols if "name" in k), None)
                if tc is not None and wc is not None:
                    return _clean([(r[tc], r[wc], r[nc] if nc is not None else "") for _, r in tb.iterrows()])
            last = ValueError("no holdings table")
        except Exception as e:
            last = e
    raise last


ISSUERS = [("iShares", re.compile(r"\bishares\b", re.I), ishares), ("State Street", re.compile(r"\b(spdr|state street)\b", re.I), spdr),
           ("Invesco", re.compile(r"\binvesco\b", re.I), invesco), ("Vanguard", re.compile(r"\bvanguard\b", re.I), vanguard),
           ("Global X", re.compile(r"\bglobal x\b", re.I), globalx), ("First Trust", re.compile(r"\bfirst trust\b", re.I), firsttrust),
           ("VanEck", re.compile(r"\bvaneck\b", re.I), vaneck)]


def issuer_of(name):
    for label, rx, fn in ISSUERS:
        if rx.search(name or ""):
            return label, fn
    return None, None
