#!/usr/bin/env python3
"""
The NSE / Nifty indices as a universe for every relative strength view of the site.

Source: the file NSE publishes every trading day with the closing value of ALL its indices ("All Indices Daily Close"):
    https://nsearchives.nseindia.com/content/indices/ind_close_all_DDMMYYYY.csv      (no login; weekends and holidays return 404)
One file is fetched per trading day and the closes are kept in data/idx_history.json (about six years), so after the first run only the newest
day or two are downloaded.

Writes, for the Nifty 500 as the benchmark (debt, volatility, hybrid, leveraged and similar non-equity indices are left out):
  data/rrg_nifty_indices.json   the RRG tab            (same calculation as stocks and ETFs: scan_dw.make_rrg)
  data/dwq_nifty_indices.json   the DW Quant tab        (scan_dw.make_dwq)
  data/dw_nifty_indices.json    the DW P&F tab          (scan_dw.make_dw)
  data/rs_nifty_indices.json    the Momentum tab        ({"dates": [...], "stocks": [{"s": name, "n": type, "cat": type, "c": [closes]}]}, the layout of rs_stocks.json)
The RRG, DW Quant and DW P&F use the last two years, like the other universes; Momentum gets the whole history so the dates can go back as far as it goes.

Settings (environment): IDX_BASE (the folder the files are in), IDX_DAYS (calendar days of history, default 2300), IDX_WORKERS, OUT_DIR, IDX_TODAY (a date, for tests).
Exit code 1 if anything is wrong, so the GitHub job turns red instead of silently leaving a stale file.
"""
import os, sys, re, csv, io, json, time, urllib.request, urllib.error
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import scan_dw as dw                      # the RRG calculation, the strict JSON writer and the problem list are shared

BASE = os.environ.get("IDX_BASE", "https://nsearchives.nseindia.com/content/indices/")
DAYS = int(os.environ.get("IDX_DAYS", 2300))
WORKERS = int(os.environ.get("IDX_WORKERS", 6))
OUT_DIR = os.environ.get("OUT_DIR", "data")
CACHE = os.path.join(OUT_DIR, "idx_history.json")
BENCH_KEY = "nifty 500"
STALE_DAYS = 7
WINDOW_DAYS = 730                         # the last two years, as for the stocks and ETFs
OLD_DAYS = 60                             # a file older than this that cannot be read is skipped, not an error
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36", "Accept": "text/csv,*/*"}

# ---------------------------------------------------------------- which indices, and what kind
NOT_EQUITY = re.compile(r"\bvix\b|g-?sec|gilt|bond|treasury|t-?bill|\bsdl\b|debt|hybrid|arbitrage|savings|money market|1d rate|rate index|composite|futures|leverag|inverse|\busd\b|\bpr\b|\btr\b|\btri\b|\b\d+x\b|\bgold\b|\bsilver\b|liquid fund|overnight|\baaa\b", re.I)
BROAD = re.compile(r"^nifty ?(50|next 50|100|200|500|total market|midcap ?(50|100|150|select)|smallcap ?(50|100|250)|large ?midcap ?250|mid ?smallcap ?400|microcap ?250)$|^nifty ?500 multicap", re.I)
SECTORAL = re.compile(r"^nifty ?(auto|bank|financial services|fin ?service|fmcg|healthcare|it|media|metal|pharma|private bank|psu bank|realty|consumer durables|oil ?(&|and) ?gas|chemicals|capital markets?|midsmall ?(healthcare|financial services|it ?(&|and) ?telecom))", re.I)
STRATEGY = re.compile(r"alpha|quality|momentum|\bvalue\b|low ?vol|dividend|equal[ -]?(weight|cap)|risk control|multi-?factor|\btop \d+|shariah|esg|enhanced|buyback|high beta|low beta|liquid ?15|growth sectors|\bfactor", re.I)
THEMATIC = re.compile(r"commodit|consumption|cpse|energy|infra|\bmnc\b|\bpse\b|service|digital|manufactur|defen[cs]e|housing|transport|logistic|\bev\b|mobility|tourism|rural|non-?cyclical|new age|internet|india|group|waves|capital market", re.I)


def classify(name):
    if BROAD.match(name):
        return "Broad Market"
    if STRATEGY.search(name):
        return "Strategy"
    if SECTORAL.match(name):
        return "Sectoral"
    if THEMATIC.search(name):
        return "Thematic"
    return "Other"


def clean(name):
    return re.sub(r"\s+", " ", str(name or "").strip())


# ---------------------------------------------------------------- one day's file
def parse_csv(text):
    rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
    if not rows:
        raise ValueError("empty file")
    head = [h.strip().lower() for h in rows[0]]
    try:
        ni = next(i for i, h in enumerate(head) if "index name" in h)
        ci = next(i for i, h in enumerate(head) if h.startswith("clos"))
    except StopIteration:
        raise ValueError("the columns 'Index Name' and 'Closing Index Value' were not found (got: " + ", ".join(head[:6]) + ")")
    out = {}
    for r in rows[1:]:
        if len(r) <= max(ni, ci):
            continue
        name = clean(r[ni])
        try:
            v = float(r[ci].replace(",", "").strip())
        except ValueError:
            continue
        if name and np.isfinite(v) and v > 0:
            out[name] = v
    if not out:
        raise ValueError("no index values in the file")
    return out


def fetch_day(d):
    """('ok', {name: close}) | ('none', None) for a day without a file (weekend / holiday) | ('error', message)"""
    url = BASE + f"ind_close_all_{d:%d%m%Y}.csv"
    last = "no attempt"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                text = r.read().decode("utf-8", "ignore")
            try:
                return "ok", parse_csv(text)
            except ValueError as e:
                return "bad", str(e)                  # downloaded, but not in the layout expected: no use retrying
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "none", None
            last = f"HTTP {e.code}"
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(1.5 * (attempt + 1))
    return "error", last


# ---------------------------------------------------------------- the history kept between runs
def load_cache():
    try:
        j = json.load(open(CACHE))
        df = pd.DataFrame(j["series"], index=pd.to_datetime(j["dates"]))
        return df.sort_index(), set(j.get("holidays", [])), j.get("display", {})
    except Exception:
        return pd.DataFrame(), set(), {}


def save_cache(df, holidays, display):
    df = df.sort_index()
    obj = {"dates": [str(d.date()) for d in df.index], "series": {c: [None if not np.isfinite(v) else round(float(v), 2) for v in df[c]] for c in df.columns},
           "holidays": sorted(holidays), "display": display}
    return dw.write_json(CACHE, obj)


def update(df, holidays, display, today):
    """Fetches the days that are not in the history yet. Returns the new frame and the numbers for the health check."""
    start = today - timedelta(days=DAYS)
    want = [d for d in pd.bdate_range(start, today) if str(d.date()) not in holidays and d not in df.index]
    print(f"  history: {len(df)} days kept | to fetch: {len(want)} days ({'first run: about two years of files' if len(df) == 0 else 'the newest days'})", flush=True)
    got, errs, none, bad = {}, [], [], []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for d, (status, val) in zip(want, ex.map(lambda x: fetch_day(x), want)):
            if status == "ok":
                got[d] = val
            elif status == "none":
                none.append(d)
            elif status == "bad" and (today - d).days > OLD_DAYS:
                bad.append((d, val))                  # an old file in another layout: skipped
            else:
                errs.append((d, val))
    if bad:
        print(f"  {len(bad)} old files could not be read and were skipped (for example {bad[0][0]:%d %b %Y}: {bad[0][1]})", flush=True)
        for d, _ in bad:
            holidays.add(str(d.date()))
    for d in none:
        if (today - d).days > 3:                 # a missing file for a recent day may just not be published yet: it is tried again next run
            holidays.add(str(d.date()))
    if got:
        new = {}
        for d, vals in got.items():
            for nm, v in vals.items():
                key = nm.lower()
                display[key] = nm
                new.setdefault(key, {})[d] = v
        add = pd.DataFrame({k: pd.Series(v) for k, v in new.items()})
        df = df.reindex(columns=sorted(set(df.columns) | set(add.columns)))
        df = add.reindex(columns=df.columns).combine_first(df) if len(df) else add
        df = df.sort_index()
    keep_from = today - timedelta(days=DAYS + 30)
    df = df[df.index >= pd.Timestamp(keep_from)]
    return df, holidays, display, {"wanted": len(want), "ok": len(got), "none": len(none), "errors": errs, "bad": len(bad)}


# ---------------------------------------------------------------- main
def main():
    today = pd.Timestamp(os.environ.get("IDX_TODAY") or (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).date())
    del dw.PROBLEMS[:]
    os.makedirs(OUT_DIR, exist_ok=True)
    print("===== Nifty indices =====", flush=True)
    df, holidays, display = load_cache()
    df, holidays, display, st = update(df, holidays, display, today)
    print(f"  fetched {st['ok']} files, {st['none']} days without a file (weekend / holiday), {len(st['errors'])} errors", flush=True)
    if st["errors"]:
        sample = "; ".join(f"{d:%d %b}: {m}" for d, m in st["errors"][:3])
        if st["ok"] == 0 or len(st["errors"]) > max(3, 0.25 * max(1, st["wanted"])):      # nothing came through, or a large share failed
            dw.problem(f"{len(st['errors'])} of {st['wanted']} daily files could not be downloaded from NSE ({sample}). Nothing was changed.")
            print("\n===== Summary =====\n  the old files are left as they were")
            sys.exit(1)
        print(f"  (a few files failed and will be tried again next run: {sample})")
    if df.empty:
        dw.problem(f"no index data could be read: {st['wanted']} days were asked for, {st['none']} had no file (404) and {len(st['errors'])} failed. If every day had no file, the location of the NSE file may have changed ({BASE}ind_close_all_DDMMYYYY.csv).")
        print("\n===== Summary =====\n  the old files are left as they were")
        sys.exit(1)
    save_cache(df, holidays, display)
    newest = df.index.max()
    if (today - newest).days > 6:
        dw.problem(f"the newest file NSE gave is for {newest.date()}, which is {(today - newest).days} days old")
    df.columns = [display.get(c, c) for c in df.columns]
    low = {c.lower(): c for c in df.columns}
    if BENCH_KEY not in low:
        dw.problem("the Nifty 500 (the benchmark) is not in the files")
        sys.exit(1)
    bname = low[BENCH_KEY]
    bser = df[bname].dropna()
    skipped, cols = {}, []
    last_valid = df.apply(lambda c: c.last_valid_index())
    for c in df.columns:
        if c == bname:
            skipped[c] = "this is the benchmark: it sits at the centre by definition"
        elif NOT_EQUITY.search(c):
            skipped[c] = "not an equity price index (debt, volatility, hybrid, leveraged and similar indices are left out)"
        elif last_valid[c] is None or (newest - last_valid[c]).days > STALE_DAYS:
            skipped[c] = f"its last value is {(newest - last_valid[c]).days if last_valid[c] is not None else '?'} days old (last published {last_valid[c].date() if last_valid[c] is not None else 'never'}): it may have been discontinued or renamed"
        else:
            cols.append(c)
    cat = {c: classify(c) for c in cols}
    ist = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    stamp = ist.strftime("%d %b %Y, %H:%M IST")
    win = df[df.index >= newest - pd.Timedelta(days=WINDOW_DAYS)]            # the last two years, as for the stocks and ETFs
    wbser = win[bname].dropna()
    meta = lambda c: ["", cat.get(c, classify(c))]
    nm = {c: "" for c in df.columns}
    # ---- the RRG ----
    try:
        payload = dw.make_rrg(win[cols].ffill(limit=5), wbser, nm, meta, "Nifty Indices", bname, stamp, newest, skipped)
        size = dw.write_json(os.path.join(OUT_DIR, "rrg_nifty_indices.json"), payload)
        counts = {k: sum(1 for r in payload["rows"] if r[3] == k) for k in sorted(set(cat.values()))}
        print(f"Done RRG Nifty Indices: {payload['n']} indices, {len(payload['weeks'])} weeks ({payload['weeks'][0]} to {payload['weeks'][-1]}) vs {bname} | {size // 1024} KB | {counts}", flush=True)
    except Exception as e:
        dw.problem(f"the RRG of the indices failed: {type(e).__name__}: {e}")
    # ---- DW quant and DW Point & Figure: the equity indices with a full two years, the benchmark included ----
    rank_cols = [c for c in [bname] + cols if win[c].notna().sum() >= dw.MIN_BARS]
    rank_df = win[rank_cols].ffill(limit=5)
    try:
        payload = dw.make_dwq(rank_df, wbser, nm, meta, "Nifty Indices", bname, stamp, newest)
        size = dw.write_json(os.path.join(OUT_DIR, "dwq_nifty_indices.json"), payload)
        print(f"Done DW quant Nifty Indices: {payload['n']} ranked vs {bname} | top: {', '.join(r[0] + ' ' + str(r[2]) for r in payload['rows'][:3])} | {size // 1024} KB", flush=True)
    except Exception as e:
        dw.problem(f"the DW quant of the indices failed: {type(e).__name__}: {e}")
    try:
        payload = dw.make_dw(rank_df, nm, meta, "Nifty Indices", stamp, newest)
        size = dw.write_json(os.path.join(OUT_DIR, "dw_nifty_indices.json"), payload)
        print(f"Done Point & Figure Nifty Indices: {payload['n']} ranked | top: {', '.join(r[0] + ' ' + str(r[2]) for r in payload['rows'][:3])} | {size // 1024} KB", flush=True)
    except Exception as e:
        dw.problem(f"the Point & Figure of the indices failed: {type(e).__name__}: {e}")
    # ---- Momentum: the closes of every equity index over the whole history, in the layout of rs_stocks.json ----
    try:
        mom_cols = [c for c in [bname] + cols if df[c].notna().sum() >= 40]
        rows = []
        for c in sorted(mom_cols):
            t = cat.get(c) or classify(c)
            rows.append({"s": c, "n": t, "cat": t, "c": [None if not np.isfinite(v) else round(float(v), 2) for v in df[c]]})
        size = dw.write_json(os.path.join(OUT_DIR, "rs_nifty_indices.json"), {"updated": stamp, "dates": [str(d.date()) for d in df.index], "stocks": rows, "failed": []})
        print(f"Done Momentum Nifty Indices: {len(rows)} indices x {len(df)} days ({df.index[0].date()} to {df.index[-1].date()}) | {size // 1024} KB", flush=True)
    except Exception as e:
        dw.problem(f"the Momentum file of the indices failed: {type(e).__name__}: {e}")
    print("\n===== Summary =====")
    print(f"  files written now: {', '.join(f for f in ('rrg_nifty_indices.json', 'dwq_nifty_indices.json', 'dw_nifty_indices.json', 'rs_nifty_indices.json', 'idx_history.json') if os.path.exists(os.path.join(OUT_DIR, f)))}")
    if dw.PROBLEMS:
        print(f"\n{len(dw.PROBLEMS)} problem(s):")
        for m in dw.PROBLEMS:
            print("  -", m)
        sys.exit(1)


if __name__ == "__main__":
    main()
