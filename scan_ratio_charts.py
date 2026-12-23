"""
Ratio charts: index price, P/E and EPS history  ->  data/ratio_charts.json

Yahoo Finance has index PRICES but no history of index P/E or EPS, so:
  * Easiest when GitHub is blocked: run get_index_pe.js once in your own browser and upload index_pe_all.json to index_pe/
  * NEW: NSE daily all-index files (nsearchives.nseindia.com ind_close_all_*.csv) - close + P/E for every index, read automatically
  * P/E history   : NSE's own index P/E series (niftyindices.com "Historical PE/PB/Div-yield" - the numbers NSE publishes)
  * price history : niftyindices.com, falling back to Yahoo Finance
  * EPS           : index price / index P/E  (the earnings behind the index)
If niftyindices.com refuses the request from GitHub you can download the series by hand (see index_pe/README in the reply)
and save it as  index_pe/<INDEX NAME>.csv  (columns: Date, P/E  - optional: Close) - those files are used first.
Weekly (Friday) points are stored from 2005.
"""
import csv, io, json, os, re, sys, time
from datetime import datetime, timedelta, timezone

import requests

OUT = "data/ratio_charts.json"
START = int(os.environ.get("RC_START_YEAR", 2005))
# key, label, group, NSE names to try, Yahoo symbols to try for price
INDICES = [
    ("nifty50", "NIFTY 50", "Broad", ["NIFTY 50"], ["^NSEI"]),
    ("nifty100", "NIFTY 100", "Broad", ["NIFTY 100"], ["^CNX100"]),
    ("midcap150", "NIFTY MIDCAP 150", "Broad", ["NIFTY MIDCAP 150"], ["NIFTYMIDCAP150.NS"]),
    ("smallcap250", "NIFTY SMALLCAP 250", "Broad", ["NIFTY SMALLCAP 250"], ["NIFTYSMLCAP250.NS"]),
    ("nifty500", "NIFTY 500", "Broad", ["NIFTY 500"], ["^CRSLDX"]),
    ("capmkt", "NIFTY CAPITAL MARKETS", "Sectoral", ["NIFTY CAPITAL MARKETS"], ["NIFTY_CAPITAL_MKT.NS"]),
    ("finsrv", "NIFTY FINANCIAL SERVICES", "Sectoral", ["NIFTY FINANCIAL SERVICES"], ["NIFTY_FIN_SERVICE.NS", "^CNXFIN"]),
    ("realty", "NIFTY REALTY", "Sectoral", ["NIFTY REALTY"], ["^CNXREALTY"]),
    ("defence", "NIFTY INDIA DEFENCE", "Sectoral", ["NIFTY INDIA DEFENCE"], ["NIFTY_IND_DEFENCE.NS"]),
    ("pharma", "NIFTY PHARMA", "Sectoral", ["NIFTY PHARMA"], ["^CNXPHARMA"]),
    ("healthcare", "NIFTY HEALTHCARE", "Sectoral", ["NIFTY HEALTHCARE INDEX", "NIFTY HEALTHCARE"], ["NIFTY_HEALTHCARE.NS"]),
    ("metal", "NIFTY METAL", "Sectoral", ["NIFTY METAL"], ["^CNXMETAL"]),
    ("it", "NIFTY IT", "Sectoral", ["NIFTY IT"], ["^CNXIT"]),
    ("auto", "NIFTY AUTO", "Sectoral", ["NIFTY AUTO"], ["^CNXAUTO"]),
    ("power", "NIFTY POWER", "Sectoral", ["NIFTY POWER"], ["NIFTYPOWER.NS", "NIFTY_POWER.NS"]),
    ("fmcg", "NIFTY FMCG", "Sectoral", ["NIFTY FMCG"], ["^CNXFMCG"]),
    ("capgoods", "NIFTY CAPITAL GOODS", "Sectoral", ["NIFTY CAPITAL GOODS", "NIFTY INDIA CAPITAL GOODS"], ["NIFTY_CAP_GOODS.NS"]),
    ("cpse", "NIFTY CPSE", "Thematic", ["NIFTY CPSE"], ["NIFTY_CPSE.NS"]),
    ("utilities", "NIFTY UTILITIES", "Thematic", ["NIFTY INDIA UTILITIES", "NIFTY UTILITIES"], ["NIFTY_UTILITIES.NS"]),
]
HDR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
       "Content-Type": "application/json; charset=UTF-8", "Accept": "application/json, text/javascript, */*; q=0.01", "X-Requested-With": "XMLHttpRequest",
       "Origin": "https://www.niftyindices.com", "Referer": "https://www.niftyindices.com/reports/historical-data"}
BASE = "https://www.niftyindices.com/BackPage/"
SES = requests.Session()


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def pdate(s):
    s = str(s).strip()
    for f in ("%d %b %Y", "%d-%b-%Y", "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%b %d, %Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(s[:11] if f.startswith("%d %b") or f.startswith("%d-%b") else s, f).date()
        except Exception:
            pass
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def fnum(v):
    try:
        x = float(str(v).replace(",", "").strip())
        return x if x == x else None
    except Exception:
        return None


BLOCKED = [False]


def nse_call(endpoint, name, a, b):
    if BLOCKED[0]:
        return None
    body = {"cinfo": "{'name':'%s','startDate':'%s','endDate':'%s','indexName':'%s'}" % (name, a.strftime("%d-%b-%Y"), b.strftime("%d-%b-%Y"), name)}
    last = None
    for k in range(3):
        try:
            r = SES.post(BASE + endpoint, headers=HDR, data=json.dumps(body), timeout=60)
            if r.status_code != 200:
                last = "HTTP %s" % r.status_code
                time.sleep(2 + 3 * k)
                continue
            try:
                d = r.json().get("d")
            except Exception:
                BLOCKED[0] = True
                print("   niftyindices.com sent a web page instead of data - it blocks GitHub. Skipping the automatic download.")
                return None
            return json.loads(d) if isinstance(d, str) else (d or [])
        except Exception as e:
            last = str(e)[:80]
            time.sleep(2 + 3 * k)
    print("   NSE call failed:", endpoint, name, last)
    return None


def nse_series(name):
    """-> (pe{date:val}, px{date:val}) from niftyindices.com"""
    pe, px = {}, {}
    y = START
    today = datetime.now(timezone.utc).date()
    while y <= today.year:
        a, b = datetime(y, 1, 1).date(), min(datetime(y + 3, 12, 31).date(), today)
        for ep, store, keys in (("getpepbHistoricalDataDBtoString", pe, ("pe", "P/E", "PE")), ("getHistoricaldatatabletoString", px, ("CLOSE", "Close", "close"))):
            rows = nse_call(ep, name, a, b)
            if rows is None:
                if ep.startswith("getpepb") and not pe:
                    return None, None
                continue
            for r in rows:
                dt = pdate(r.get("DATE") or r.get("HistoricalDate") or r.get("Date") or "")
                v = None
                for k in keys:
                    if k in r:
                        v = fnum(r[k])
                        break
                if dt and v:
                    store[dt] = v
        y += 4
    return pe, px


_SER = {}


def load_bundle():
    import glob
    fs = sorted(glob.glob("index_pe/*.json"))
    print("index_pe folder: " + (", ".join(fs) if fs else "NO .json FILE FOUND - upload index_pe_all.json into a folder called index_pe in the main folder of the repo"), flush=True)
    for p in fs:
        try:
            _SER.update(json.load(open(p)).get("series", {}))
        except Exception as e:
            print("   cannot read", p, str(e)[:80])
    print("   indices inside: %d" % len(_SER), flush=True)


def bundle(names):
    """index_pe/*.json made by the browser helper (get_index_pe.js)"""
    for nm in names:
        x = _SER.get(nm)
        if x and x.get("d"):
            pe = {pdate(d): v for d, v in zip(x["d"], x["pe"]) if v}
            px = {pdate(d): v for d, v in zip(x["d"], x["px"]) if v}
            print("   using the uploaded file:", nm, len(pe), "weekly points")
            return pe, px
    return None, None


def local_csv(name):
    for fn in (name, name.replace(" ", "_"), name.lower(), name.replace(" ", "")):
        p = "index_pe/%s.csv" % fn
        if os.path.exists(p):
            pe, px = {}, {}
            rd = csv.reader(io.StringIO(open(p, encoding="utf-8-sig", errors="replace").read()))
            hdr = None
            for row in rd:
                if not row:
                    continue
                if hdr is None:
                    low = [c.strip().lower() for c in row]
                    if any("date" in c for c in low):
                        hdr = low
                    continue
                m = dict(zip(hdr, row))
                dt = pdate(next((m[k] for k in hdr if "date" in k), ""))
                v = next((fnum(m[k]) for k in hdr if k in ("p/e", "pe", "p/e ratio")), None)
                c = next((fnum(m[k]) for k in hdr if k in ("close", "closing", "close ")), None)
                if dt and v:
                    pe[dt] = v
                if dt and c:
                    px[dt] = c
            print("   using local file", p, len(pe), "P/E points")
            return pe, px
    return None, None


# ---------------------------------------------------------------------------------------------
# NSE daily "all indices" file  (one file per trading day, ~147 indices, has Close and P/E)
#   https://nsearchives.nseindia.com/content/indices/ind_close_all_DDMMYYYY.csv
# We read one day per week (Friday, else the day before) and keep a small cache in data/ratio_raw.json
# so later runs only add the newest weeks.
# ---------------------------------------------------------------------------------------------
ARCH = os.environ.get("ARCH_BASE", "https://nsearchives.nseindia.com/content/indices/")
RAW = "data/ratio_raw.json"
AHDR = {"User-Agent": HDR["User-Agent"], "Accept": "text/csv,*/*"}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def parse_day(text, want):
    """-> {normname: (close, pe)} for the wanted names"""
    out = {}
    rd = list(csv.reader(io.StringIO(text)))
    if not rd:
        return out
    hdr = [c.strip().lower() for c in rd[0]]
    try:
        ci = next(i for i, c in enumerate(hdr) if c.startswith("closing") or c == "close")
        pi = next(i for i, c in enumerate(hdr) if c in ("p/e", "pe"))
    except StopIteration:
        return out
    for r in rd[1:]:
        if len(r) <= max(ci, pi):
            continue
        n = norm(r[0])
        if n in want:
            c, p = fnum(r[ci]), fnum(r[pi])
            if c and p:
                out[n] = (c, p)
    return out


def get_day(d, want):
    """one calendar day -> ('ok', data) / ('none', None) = no file that day / ('err', None) = refused"""
    url = "%sind_close_all_%s.csv" % (ARCH, d.strftime("%d%m%Y"))
    try:
        r = SES.get(url, headers=AHDR, timeout=30)
    except Exception:
        return "err", None
    if r.status_code == 404:
        return "none", None
    if r.status_code != 200 or r.text.lstrip()[:1] == "<":
        return "err", None
    return "ok", parse_day(r.text, want)


def week_data(fri, want):
    errs = 0
    for k in range(0, 5):                                   # Fri, Thu, Wed, Tue, Mon
        d = fri - timedelta(days=k)
        st, data = get_day(d, want)
        if st == "ok" and data:
            return d, data, errs
        if st == "err":
            errs += 1
    return None, None, errs


def archive_series(wanted):
    """wanted: {normname: [names]} -> {normname: {date:(close,pe)}} or None when blocked"""
    from concurrent.futures import ThreadPoolExecutor
    want = set(wanted)
    cache = {"floor": None, "series": {}}
    if os.path.exists(RAW):
        try:
            cache = json.load(open(RAW))
        except Exception:
            pass
    ser = cache.setdefault("series", {})
    floor = cache.get("floor")
    today = datetime.now(timezone.utc).date()
    fri = today - timedelta(days=(today.weekday() - 4) % 7)
    start = datetime(START, 1, 1).date()
    have = {d for v in ser.values() for d in v}
    todo = []
    f = fri
    while f >= start:
        recent = (today - f).days <= 14
        if recent or (not any((f - timedelta(days=k)).isoformat() in have for k in range(5)) and not (floor and f.isoformat() < floor[:10] and (datetime.strptime(floor[:10], '%Y-%m-%d').date() - f).days > 8)):
            todo.append(f)
        f -= timedelta(days=7)
    if not todo:
        print("   archive cache is up to date")
    print("NSE daily index files: %d weeks to read (cache has %d days)" % (len(todo), len(have)), flush=True)
    miss = 0
    errtot = oktot = 0
    reached = None
    for i in range(0, len(todo), 16):
        batch = todo[i:i + 16]
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(lambda x: week_data(x, want), batch))
        for fr, (d, data, errs) in zip(batch, res):
            errtot += errs
            if data:
                oktot += 1
                miss = 0
                reached = d.isoformat()
                for n, (c, p) in data.items():
                    ser.setdefault(n, {})[d.isoformat()] = [c, p]
            else:
                miss += 1
        if oktot == 0 and i == 0:
            print("   first batch returned nothing (refused/blocked: %d errors)" % errtot)
            return None
        if miss >= 40:
            cache["floor"] = reached or batch[-1].isoformat()
            print("   no more files before ~%s - stopping there" % cache["floor"])
            break
        time.sleep(0.3)
    os.makedirs("data", exist_ok=True)
    json.dump(cache, open(RAW, "w"), separators=(",", ":"))
    print("   archive: %d weekly files read, %d refused" % (oktot, errtot))
    out = {}
    for n, v in ser.items():
        out[n] = {pdate(d): tuple(x) for d, x in v.items()}
    return out


_ARC = [None]


def archive(names):
    if _ARC[0] is None:
        want = {}
        for _, _, _, nms, _ in INDICES:
            for nm in nms:
                want[norm(nm)] = nm
        _ARC[0] = archive_series(want) or {}
    for nm in names:
        x = _ARC[0].get(norm(nm))
        if x and len(x) > 50:
            pe = {d: v[1] for d, v in x.items()}
            px = {d: v[0] for d, v in x.items()}
            print("   using NSE daily files:", nm, len(pe), "weekly points")
            return pe, px
    return None, None


def yahoo_px(cands):
    try:
        import yfinance as yf
    except Exception:
        return {}
    for t in cands:
        try:
            df = yf.download(t, start="%d-01-01" % START, progress=False, auto_adjust=False)
            s = df["Close"].squeeze().dropna()
            if len(s) > 200:
                print("   price from Yahoo", t)
                return {d.date(): float(v) for d, v in s.items()}
        except Exception:
            pass
    return {}


def weekly(pe, px):
    dates = sorted(set(pe) & set(px)) if px else sorted(pe)
    wk = {}
    for d in dates:
        wk[d.isocalendar()[:2]] = d                      # last trading day of each ISO week
    out = []
    for d in sorted(wk.values()):
        out.append((d.isoformat(), round(px[d], 2) if px and d in px else None, round(pe[d], 2)))
    return out


def main():
    os.makedirs("data", exist_ok=True)
    try:
        SES.get("https://www.niftyindices.com/", headers={"User-Agent": HDR["User-Agent"]}, timeout=40)
    except Exception as e:
        print("niftyindices home page:", str(e)[:100])
    load_bundle()
    res, bad = [], []
    for k, label, grp, names, ysyms in INDICES:
        print(label, flush=True)
        pe = px = None
        used = None
        pe, px = bundle(names)
        if pe:
            used = names[0]
        for nm in names:
            if pe:
                break
            pe, px = local_csv(nm)
            if pe:
                used = nm
                break
        if not pe:
            pe, px = archive(names)
            if pe:
                used = names[0]
        if not pe:
            for nm in names:
                pe, px = nse_series(nm)
                if pe:
                    used = nm
                    break
        if not pe or len(pe) < 100:
            bad.append(label)
            print("   no P/E history found")
            continue
        if not px or len(set(px) & set(pe)) < 100:
            ypx = yahoo_px(ysyms)
            px = ypx or px
        w = weekly(pe, px)
        if len(w) < 50:
            bad.append(label)
            continue
        res.append({"k": k, "l": label, "g": grp, "d": [x[0] for x in w], "px": [x[1] for x in w], "pe": [x[2] for x in w], "src": used})
        print("   %d weekly points %s .. %s" % (len(w), w[0][0], w[-1][0]))
    if not res:
        raise SystemExit("No index history could be read. niftyindices.com probably blocks GitHub; download the P/E history by hand and upload it to index_pe/ (see instructions).")
    json.dump({"updated": now(), "missing": bad, "indices": res}, open(OUT, "w"), separators=(",", ":"))
    print("wrote %s with %d indices; missing: %s" % (OUT, len(res), ", ".join(bad) or "none"))


if __name__ == "__main__":
    main()
