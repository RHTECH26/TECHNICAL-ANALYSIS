#!/usr/bin/env python3
"""
Strength data for the PORTFOLIO SCANNER tab. For EVERY security of a universe (not only the ones that pass the BUY watchlist) it stores the raw ingredients:
  - Dow COT trend on the DAILY, WEEKLY and MONTHLY chart (+1 up, -1 down, 0 unknown)
  - RRG weekly RS-Ratio and RS-Momentum
  - the gain versus the benchmark since the benchmark's latest confirmed swing HIGH and swing LOW, for several swing sizes (the page lets you choose)
The page turns these into a strength score and an INCREASE / HOLD / WATCH / EXIT suggestion for the holdings you upload.
It is called from scan_buy_watchlist.py (same download, no extra Yahoo calls) and writes data/strength_<universe>.json
"""
import os
import numpy as np
import pandas as pd
import scan_global_mp as G

SWINGS = [5, 10, 15, 20]          # benchmark swing sizes (bars each side) offered on the page
W_SWING, M_SWING = 3, 2           # COT swing size on the weekly and the monthly chart


def _resample(df, rule):
    try:
        g = df.resample(rule)
    except Exception:
        g = df.resample("M" if rule == "ME" else rule)
    out = pd.DataFrame({"High": g["High"].max(), "Low": g["Low"].min(), "Close": g["Close"].last()}).dropna()
    return out


def _last_trend(df, L):
    if len(df) < 2 * L + 3:
        return 0
    return int(G.dow_trend(df["High"].to_numpy(float), df["Low"].to_numpy(float), df["Close"].to_numpy(float), L)[-1])


def _f(v, d=2):
    return None if v is None or v != v else round(float(v), d)


def build(frames, bser, cal, P, uni):
    """frames {yahoo: OHLC df}; P = signal matrices from G.prepare (columns follow P['syms'])."""
    t = len(cal) - 1
    B = bser.reindex(cal).ffill().to_numpy(float)
    meta = {u[0]: u for u in uni}
    anchors, bench_info = {}, {}
    for s in SWINGS:
        pha, pla = G.bench_anchors(B, s, s)
        anchors[s] = (pha[t], pla[t])
        bench_info[str(s)] = {k: ({"date": str(cal[a].date()), "level": _f(B[a])} if a >= 0 else None) for k, a in (("high", pha[t]), ("low", pla[t]))}
    # weekly closes (last 3 years) so the page can measure from ANY custom date; every week uses its Friday label, the last one the latest close
    asof = cal[t]
    cdf = pd.DataFrame(P["C"], index=cal, columns=P["syms"])
    wkc = cdf.resample("W-FRI").last()
    bwk = pd.Series(B, index=cal).resample("W-FRI").last()
    keep = wkc.index[-156:]
    wlabels = [str(min(d, asof).date()) for d in keep]
    wkc, bwk = wkc.loc[keep], bwk.loc[keep]
    wk_arr = wkc.to_numpy(float)
    rows = {}
    for k, sym in enumerate(P["syms"]):
        df = frames[sym]
        C = P["C"][:, k]
        c = C[t]
        if c != c:
            continue
        prev = C[t - 1]
        exh, exl = [], []
        for s in SWINGS:
            out = []
            for a in anchors[s]:
                if a < 0 or not (C[a] == C[a] and C[a] > 0):
                    out.append(None)
                else:
                    out.append(_f(((c / C[a] - 1) - (B[t] / B[a] - 1)) * 100))
            exh.append(out[0]); exl.append(out[1])
        _, disp, name, grp = meta[sym]
        rows[disp] = dict(y=sym, n=name, g=grp, c=_f(c, 4), ch=_f((c / prev - 1) * 100) if prev == prev and prev else None,
                          d=1 if P["cot"][t, k] else -1,
                          w=_last_trend(_resample(df, "W-FRI"), W_SWING), m=_last_trend(_resample(df, "ME"), M_SWING),
                          R=_f(P["R"][t, k]), M=_f(P["M"][t, k]), h=exh, l=exl,
                          p=[_f(v, 3) for v in wk_arr[:, k]])
    return dict(asof=str(cal[t].date()), swings=SWINGS, bench_anchors=bench_info, weeks=wlabels, bench_weekly=[_f(v, 2) for v in bwk.to_numpy(float)], bench_last=_f(B[t], 2), rows=rows)
