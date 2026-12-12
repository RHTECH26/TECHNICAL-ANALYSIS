#!/usr/bin/env python3
"""
Market Breadth for the NASDAQ COMPOSITE and the NASDAQ 100 - every indicator the Nifty indices have on the Market Breadth tab:
  * index price (for the price chart with its 200-day SMA)                   ->  nasdaqcomp-price.json / nasdaq100-price.json
  * % of members above their own 200-day SMA                                 ->  breadth-history-nasdaqcomp.json / breadth-history-nasdaq100.json
  * new 52-week highs, new 52-week lows, net highs (H-L)                     ->  breadth-extra-nasdaq.json
  * NET AD LINE (members closing up minus members closing down)             ->  cot_breadth_nasdaq.json
  * Dow COT: members in an uptrend / downtrend and fresh trend changes (swing 3, 5, 8 bars)   ->  cot_breadth_nasdaq.json
Members: Nasdaq 100 from Wikipedia (or the file index_lists/nasdaq100.csv), Nasdaq Composite from the Nasdaq Trader symbol list (or the file index_lists/nasdaqcomp.csv).
Both lists are TODAY's members for the whole history (same as the Nifty breadth), so stocks that were delisted earlier are not in the history.
Usage: python scan_nasdaq_breadth.py
"""
import io, json, os, re, time, urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

from scan_cot_breadth import dow_states          # the same Dow COT rule as the Nifty indices

OUT_DIR = os.environ.get("NQB_OUT_DIR", "data")
LIST_DIR = "index_lists"
START = os.environ.get("NQB_START", "2003-01-01")
CHUNK = 100
MIN_BARS = 120
SWINGS = [3, 5, 8]
MIN_MEMBERS_FOR_DAY = 20
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
INDICES = {
    "nasdaqcomp": {"name": "Nasdaq Composite", "ticker": "^IXIC", "price": "nasdaqcomp-price.json", "pct": "breadth-history-nasdaqcomp.json"},
    "nasdaq100":  {"name": "Nasdaq 100", "ticker": "^NDX", "price": "nasdaq100-price.json", "pct": "breadth-history-nasdaq100.json"},
}


# ---------------------------------------------------------------- members
def _get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def _clean(sym):
    s = str(sym).strip().upper().replace(".", "-")
    return s if re.fullmatch(r"[A-Z0-9\-]{1,8}", s) else None


def _from_local(name):
    p = os.path.join(LIST_DIR, name)
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    col = next((c for c in df.columns if str(c).strip().lower() in ("symbol", "ticker")), df.columns[0])
    out = [_clean(x) for x in df[col].dropna()]
    out = [x for x in out if x]
    print(f"  {name}: {len(out)} symbols read from the saved file")
    return out or None


# last-resort Nasdaq 100 list (used only when every online source fails; replace it any time with the file index_lists/nasdaq100.csv)
FALLBACK_NDX = """AAPL MSFT NVDA AMZN GOOGL GOOG META AVGO TSLA COST NFLX PLTR ASML AMD CSCO TMUS AZN LIN PEP ISRG QCOM ARM INTU ADBE TXN BKNG AMGN HON AMAT PDD GILD PANW
CMCSA MU LRCX ADP VRTX ADI KLAC MELI SBUX CRWD APP CEG INTC CDNS FTNT ORLY DASH PYPL MRVL SNPS CTAS MDLZ ABNB REGN ADSK WDAY CSX MAR AXON TEAM ROP PCAR NXPI CPRT FAST
KDP ROST PAYX IDXX CHTR MNST DDOG EA ODFL XEL EXC AEP TTWO VRSK BKR CCEP GEHC LULU KHC CSGP TTD ZS CTSH ON DXCM BIIB MDB GFS CDW WBD FANG TRI SHOP MCHP TMUS CEG DASH""".split()


def _tickers_from_tables(html):
    for t in pd.read_html(io.StringIO(html)):
        for c in t.columns:
            name = " ".join(map(str, c)) if isinstance(c, tuple) else str(c)
            if re.search(r"ticker|symbol", name, re.I):
                out = [_clean(x) for x in t[c].dropna()]
                out = [x for x in out if x]
                if len(set(out)) >= 90:
                    return list(dict.fromkeys(out))
    return None


def members_nasdaq100():
    local = _from_local("nasdaq100.csv")
    if local:
        return local
    for label, fn in (
        ("Wikipedia", lambda: _tickers_from_tables(_get("https://en.wikipedia.org/wiki/Nasdaq-100"))),
        ("slickcharts", lambda: _tickers_from_tables(_get("https://www.slickcharts.com/nasdaq100"))),
        ("Nasdaq API", lambda: [_clean(r["symbol"]) for r in json.loads(_get("https://api.nasdaq.com/api/quote/list-type/nasdaq100"))["data"]["data"]["rows"]]),
    ):
        try:
            out = fn()
            out = [x for x in (out or []) if x]
            if len(out) >= 90:
                print(f"  Nasdaq 100: {len(out)} members read from {label}")
                return out
            print(f"  Nasdaq 100: {label} gave no usable list")
        except Exception as e:
            print(f"  Nasdaq 100: {label} failed ({type(e).__name__}: {str(e)[:80]})")
    out = list(dict.fromkeys(FALLBACK_NDX))
    print(f"  WARNING: using the built-in Nasdaq 100 list ({len(out)} names, may be slightly out of date). To fix, add index_lists/nasdaq100.csv with a Symbol column.")
    return out


BAD_NAME = re.compile(r"\b(warrants?|rights?|units?|preferred|notes?|debentures?|subordinated|trust preferred|etn|bond)\b", re.I)


def _composite_from_txt(txt):
    lines = [l for l in txt.splitlines() if l and not l.startswith("File Creation Time")]
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep="|", dtype=str)
    df = df[(df["Test Issue"] == "N") & (df["ETF"] == "N")]
    df = df[~df["Security Name"].fillna("").str.contains(BAD_NAME)]
    return sorted({x for x in (_clean(v) for v in df["Symbol"]) if x})


def _composite_from_api():
    rows = json.loads(_get("https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=10000&exchange=nasdaq"))["data"]["table"]["rows"]
    return sorted({x for x in (_clean(r["symbol"]) for r in rows if not BAD_NAME.search(r.get("name", ""))) if x})


def members_nasdaqcomp():
    local = _from_local("nasdaqcomp.csv")
    if local:
        return local
    for label, fn in (
        ("Nasdaq Trader (https)", lambda: _composite_from_txt(_get("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"))),
        ("Nasdaq Trader (ftp)", lambda: _composite_from_txt(_get("ftp://ftp.nasdaqtrader.com/symboldirectory/nasdaqlisted.txt"))),
        ("Nasdaq screener API", _composite_from_api),
    ):
        try:
            out = fn()
            if len(out) >= 1500:
                print(f"  Nasdaq Composite: {len(out)} common stocks read from {label}")
                return out
            print(f"  Nasdaq Composite: {label} gave only {len(out)} symbols")
        except Exception as e:
            print(f"  Nasdaq Composite: {label} failed ({type(e).__name__}: {str(e)[:80]})")
    return None


# ---------------------------------------------------------------- download
def fetch(tickers, tries=4):
    waits = (20, 60, 150)
    for a in range(tries):
        try:
            d = yf.download(tickers, start=START, interval="1d", group_by="ticker", auto_adjust=True, threads=True, progress=False)
            if d is not None and len(d):
                return d
            print("   no data (Yahoo may be limiting the requests)", flush=True)
        except Exception as e:
            print("   chunk failed:", type(e).__name__, flush=True)
        if a < tries - 1:
            time.sleep(waits[min(a, len(waits) - 1)])
    return None


def index_series(ticker):
    d = fetch([ticker])
    if d is None:
        raise RuntimeError("could not download " + ticker)
    df = d[ticker] if isinstance(d.columns, pd.MultiIndex) else d
    c = df["Close"].dropna()
    c = c[~c.index.duplicated()]
    return c


class Acc:
    """running per-day counts for one index"""
    def __init__(self, n, members):
        self.members, self.with_data = members, 0
        z = lambda: np.zeros(n, np.int32)
        self.v200, self.above, self.vhl, self.nh, self.nl, self.adv, self.dec = z(), z(), z(), z(), z(), z(), z()
        self.st = {L: {k: z() for k in ("up", "dn", "bu", "be")} for L in SWINGS}


def add_stock(df, cal, accs):
    c = df["Close"]
    h, l = df["High"].to_numpy(float), df["Low"].to_numpy(float)
    ix = df.index
    ri = lambda s, **k: s.reindex(cal, **k)
    sma = c.rolling(200).mean()
    valid200 = ri(sma.notna().astype(float)).fillna(0).to_numpy().astype(np.int32)
    above = ri((c > sma).astype(float)).fillna(0).to_numpy().astype(np.int32)
    mx, mn = c.rolling(252).max(), c.rolling(252).min()
    vhl = ri(mx.notna().astype(float)).fillna(0).to_numpy().astype(np.int32)
    nh = ri((c >= mx).astype(float)).fillna(0).to_numpy().astype(np.int32)
    nl = ri((c <= mn).astype(float)).fillna(0).to_numpy().astype(np.int32)
    chg = c.diff()
    adv = ri((chg > 0).astype(float)).fillna(0).to_numpy().astype(np.int32)
    dec = ri((chg < 0).astype(float)).fillna(0).to_numpy().astype(np.int32)
    states = {}
    hh, ll, cc = h, l, c.to_numpy(float)
    for L in SWINGS:
        st, ev = dow_states(hh, ll, cc, L)
        s = ri(pd.Series(st.astype(float), index=ix), method=None).ffill(limit=5)
        e = ri(pd.Series(ev.astype(float), index=ix)).fillna(0)
        states[L] = (s.to_numpy(), e.to_numpy())
    for a in accs:
        a.with_data += 1
        a.v200 += valid200; a.above += above; a.vhl += vhl; a.nh += nh; a.nl += nl; a.adv += adv; a.dec += dec
        for L in SWINGS:
            s, e = states[L]
            a.st[L]["up"] += np.nan_to_num(s == 1).astype(np.int32)
            a.st[L]["dn"] += np.nan_to_num(s == -1).astype(np.int32)
            a.st[L]["bu"] += (e == 1).astype(np.int32)
            a.st[L]["be"] += (e == -1).astype(np.int32)


def dstr(idx):
    return [d.strftime("%Y-%m-%d") for d in idx]


def write(name, obj):
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, name)
    with open(p, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    return os.path.getsize(p)


def main():
    mem = {"nasdaq100": members_nasdaq100(), "nasdaqcomp": members_nasdaqcomp()}
    if mem["nasdaqcomp"]:
        mem["nasdaqcomp"] = sorted(set(mem["nasdaqcomp"]) | set(mem["nasdaq100"]))      # every Nasdaq 100 name is also in the Composite
    else:
        print("WARNING: the Nasdaq Composite member list could not be read - only the Nasdaq 100 is built this time. To fix, add index_lists/nasdaqcomp.csv (a Symbol column).", flush=True)
        del mem["nasdaqcomp"]
    active = {k: v for k, v in INDICES.items() if k in mem}
    print("members:", {k: len(v) for k, v in mem.items()}, flush=True)
    prices = {k: index_series(v["ticker"]) for k, v in active.items()}
    cal = prices["nasdaq100"].index if "nasdaqcomp" not in prices else prices["nasdaqcomp"].index
    n = len(cal)
    accs = {k: Acc(n, len(mem[k])) for k in active}
    universe = sorted({s for k in mem for s in mem[k]})
    failed = 0
    for i in range(0, len(universe), CHUNK):
        part = universe[i: i + CHUNK]
        print(f"Downloading {i + 1}-{i + len(part)} of {len(universe)}", flush=True)
        data = fetch(part)
        if data is None:
            failed += len(part); continue
        multi = isinstance(data.columns, pd.MultiIndex)
        for s in part:
            try:
                df = data[s] if multi else data
                df = df.dropna(subset=["High", "Low", "Close"])
                df = df[~df.index.duplicated()]
                if len(df) < MIN_BARS:
                    failed += 1; continue
                tgt = [accs[k] for k in active if s in mem[k]]
                add_stock(df, cal, tgt)
            except Exception as e:
                failed += 1
        time.sleep(1)
    if accs["nasdaq100"].with_data < 50 or ("nasdaqcomp" in accs and accs["nasdaqcomp"].with_data < 300):
        raise SystemExit("too little price data came back - nothing written")

    extra, cot_idx, start = {}, {}, None
    for k, meta in active.items():
        a = accs[k]
        size = write(meta["price"], [[d, round(float(v), 2)] for d, v in zip(dstr(prices[k].index), prices[k].to_numpy(float))])
        ok = a.v200 >= MIN_MEMBERS_FOR_DAY
        pct = [[d, round(float(x), 2)] for d, x, g in zip(dstr(cal), a.above / np.maximum(a.v200, 1) * 100, ok) if g]
        write(meta["pct"], pct)
        okh = a.vhl >= MIN_MEMBERS_FOR_DAY
        sel = [i for i in range(n) if okh[i]]
        extra[k] = {"dates": [dstr(cal)[i] for i in sel], "newHighs": a.nh[sel].tolist(), "newLows": a.nl[sel].tolist(), "netHL": (a.nh[sel] - a.nl[sel]).tolist()}
        tot = a.st[SWINGS[0]]["up"] + a.st[SWINGS[0]]["dn"]
        first = int(np.argmax(tot >= MIN_MEMBERS_FOR_DAY)) if (tot >= MIN_MEMBERS_FOR_DAY).any() else 0
        start = first if start is None else max(start, first)
        print(f"{meta['name']}: {a.with_data} of {a.members} members with data | latest % above 200 SMA = {pct[-1][1] if pct else 'n/a'} | price file {size // 1024} KB", flush=True)
    write("breadth-extra-nasdaq.json", extra)
    for k, meta in active.items():
        a = accs[k]
        e = {"name": meta["name"], "members": a.members, "with_data": a.with_data,
             "ad": {"adv": a.adv[start:].tolist(), "dec": a.dec[start:].tolist(), "net": (a.adv[start:] - a.dec[start:]).tolist()}}
        for L in SWINGS:
            e["s%d" % L] = {kk: a.st[L][kk][start:].tolist() for kk in ("up", "dn", "bu", "be")}
        cot_idx[k] = e
    payload = {"updated": datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC"), "params": {"options": SWINGS, "failed": failed, "stocks": max(a.with_data for a in accs.values())},
               "dates": dstr(cal)[start:], "indices": cot_idx}
    size = write("cot_breadth_nasdaq.json", payload)
    print(f"Done. {len(payload['dates'])} days, {failed} skipped, cot_breadth_nasdaq.json {size // 1024} KB", flush=True)


if __name__ == "__main__":
    main()
