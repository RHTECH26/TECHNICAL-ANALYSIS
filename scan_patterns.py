#!/usr/bin/env python3
"""
Chart pattern scanner (Indian stocks, Indian ETFs, Global ETFs) on DAILY (1D) and WEEKLY (1W) charts.

Bullish: V-Pattern, Double Bottom, Triple Bottom, Inverted Head & Shoulders, Rectangle (breakout up), Ascending Triangle, Falling Wedge
Bearish: Inverted V, Double Top, Triple Top, Head & Shoulders, Rectangle (breakdown), Descending Triangle, Rising Wedge

How a pattern is found
  1. Swing points (zigzag): a swing high / low is the highest / lowest bar within N bars each side; swings smaller than a volatility-based
     minimum (about 4x the typical bar range, between 4% and 12% daily, 6% and 20% weekly) are ignored.
  2. The last swing points are tested against each pattern's rules (equal tops / bottoms within a tolerance, head lower than both shoulders, converging lines ...).
  3. BREAKOUT = the first CLOSE beyond the pattern's trigger line (neckline, resistance / support, trend line) after the pattern's last swing point.
     A breakout is kept when it happened in the last 20 bars; the pattern is dropped if price first closed beyond the opposite side of the pattern.
  4. PENDING = pattern complete, no breakout yet, close within 3% of the trigger.
  Earlier breakouts are found by also testing the swing points as they were before the later swings formed.
Each row keeps: pattern, bars since the breakout, trigger level, close vs trigger %, pattern height %, duration (bars), move since the breakout %, measured-move target.

Writes data/patterns_<universe>.json.   Usage: python scan_patterns.py stocks india_etf     or     python scan_patterns.py global_etf
"""
import os, sys
from datetime import datetime, timezone

os.environ.setdefault("GMP_DOWNLOAD_FROM", "2019-06-01")

import numpy as np
import pandas as pd

import scan_global_mp as G
import scan_buy_watchlist as B

OUT_DIR = os.environ.get("PAT_OUT_DIR", "data")
STALE_DAYS = 7
UNIVERSES = B.UNIVERSES
LOOK = 20                      # breakouts of the last 20 bars are kept
PEND_DIST = 3.0                # % from the trigger for a pattern that has not broken out yet

PATTERNS = [   # id, key, bias, label
    (0, "v", "bullish", "V-Pattern"), (1, "db", "bullish", "Double Bottom"), (2, "tb", "bullish", "Triple Bottom"), (3, "ihs", "bullish", "Inverted Head & Shoulders"),
    (4, "rect_up", "bullish", "Rectangle Breakout"), (5, "asc", "bullish", "Ascending Triangle"), (6, "fw", "bullish", "Falling Wedge"),
    (7, "iv", "bearish", "Inverted V"), (8, "dt", "bearish", "Double Top"), (9, "tt", "bearish", "Triple Top"), (10, "hs", "bearish", "Head & Shoulders"),
    (11, "rect_dn", "bearish", "Rectangle Breakdown"), (12, "desc", "bearish", "Descending Triangle"), (13, "rw", "bearish", "Rising Wedge"),
]
PID = {p[1]: p[0] for p in PATTERNS}

TFP = {
    "D": dict(k=4, devmin=0.04, devmax=0.12, devmult=4.0, minsep=10, vbars=25, pend_age=40, win=330, minspan=15),
    "W": dict(k=2, devmin=0.06, devmax=0.20, devmult=3.5, minsep=6, vbars=12, pend_age=16, win=160, minspan=8),
}


def _f(v, d=2):
    return None if v is None or not np.isfinite(v) else round(float(v), d)


# ---------------------------------------------------------------- swing points
def swings(H, L, k, dev):
    """alternating swing points [(index, price, 'H'|'L')] - each at least `dev` (fraction) away from the previous one"""
    n = len(H)
    raw = []
    for i in range(k, n - k):
        isH = H[i] >= H[i - k:i + k + 1].max()
        isL = L[i] <= L[i - k:i + k + 1].min()
        if isH and isL:
            isL = bool(raw and raw[-1][2] == "H")       # both on one bar: keep the swing that alternates with the previous one
            isH = not isL
        if isH:
            raw.append((i, H[i], "H"))
        elif isL:
            raw.append((i, L[i], "L"))
    out = []
    for p in raw:
        if not out:
            out.append(p); continue
        q = out[-1]
        if p[2] == q[2]:
            if (p[2] == "H" and p[1] > q[1]) or (p[2] == "L" and p[1] < q[1]):
                out[-1] = p
        else:
            if abs(p[1] / q[1] - 1) >= dev:
                out.append(p)
    return out


def tail_types(Z, s):
    n = len(s)
    return len(Z) >= n and "".join(z[2] for z in Z[-n:]) == s


def line_fit(pts):
    """slope / intercept through the pivots [(i, price)]"""
    x = np.array([p[0] for p in pts], float)
    y = np.array([p[1] for p in pts], float)
    if len(pts) == 2:
        s = (y[1] - y[0]) / (x[1] - x[0])
        return s, y[0] - s * x[0]
    s, b = np.polyfit(x, y, 1)
    return float(s), float(b)


# ---------------------------------------------------------------- detectors: each returns a candidate dict or None
# candidate: key, dir ('up'|'down'|'both'), trig (slope, intercept) for the break line (up line for 'both' = top, other = bottom),
#            last (index of the pattern's last swing), start, inval (price that cancels the pattern), height (price units)
def cand(key, dirn, trig, last, start, inval, height, trig2=None):
    return dict(key=key, dir=dirn, trig=trig, trig2=trig2, last=last, start=start, inval=inval, height=height)


def detect_all(Z, p, dev, C, Hh, Ll):
    tol = max(0.025, 0.5 * dev)                 # "equal level" tolerance
    out = []
    ms, vb = p["minsep"], p["vbars"]
    flat = lambda v: (0.0, float(v))
    # --- double bottom / top
    if tail_types(Z, "HLHL"):
        (i0, h0, _), (i1, l1, _), (i2, h2, _), (i3, l3, _) = Z[-4:]
        if abs(l3 / l1 - 1) <= tol and i3 - i1 >= ms and (h2 / max(l1, l3) - 1) >= dev:
            out.append(cand("db", "up", flat(h2), i3, i1, min(l1, l3) * (1 - tol), h2 - (l1 + l3) / 2))
    if tail_types(Z, "LHLH"):
        (i0, l0, _), (i1, h1, _), (i2, l2, _), (i3, h3, _) = Z[-4:]
        if abs(h3 / h1 - 1) <= tol and i3 - i1 >= ms and (1 - l2 / min(h1, h3)) >= dev:
            out.append(cand("dt", "down", flat(l2), i3, i1, max(h1, h3) * (1 + tol), (h1 + h3) / 2 - l2))
    # --- triple bottom / top
    if tail_types(Z, "HLHLHL"):
        z = Z[-6:]
        lows = [z[1][1], z[3][1], z[5][1]]
        if (max(lows) / min(lows) - 1) <= tol * 1.3 and z[5][0] - z[1][0] >= 2 * ms:
            neck = max(z[2][1], z[4][1])
            out.append(cand("tb", "up", flat(neck), z[5][0], z[1][0], min(lows) * (1 - tol), neck - float(np.mean(lows))))
    if tail_types(Z, "LHLHLH"):
        z = Z[-6:]
        highs = [z[1][1], z[3][1], z[5][1]]
        if (max(highs) / min(highs) - 1) <= tol * 1.3 and z[5][0] - z[1][0] >= 2 * ms:
            neck = min(z[2][1], z[4][1])
            out.append(cand("tt", "down", flat(neck), z[5][0], z[1][0], max(highs) * (1 + tol), float(np.mean(highs)) - neck))
    # --- inverted head & shoulders / head & shoulders
    sh = max(0.06, dev)
    if tail_types(Z, "HLHLHL"):
        z = Z[-6:]
        ls, hd, rs = z[1], z[3], z[5]
        base = min(ls[1], rs[1])
        if (base - hd[1]) / base >= max(0.03, 0.6 * dev) and abs(ls[1] / rs[1] - 1) <= sh and rs[0] - ls[0] >= 2 * ms and abs(z[4][1] / z[2][1] - 1) <= 0.08:
            s, b = line_fit([(z[2][0], z[2][1]), (z[4][0], z[4][1])])
            out.append(cand("ihs", "up", (s, b), rs[0], ls[0], hd[1], s * hd[0] + b - hd[1]))
    if tail_types(Z, "LHLHLH"):
        z = Z[-6:]
        ls, hd, rs = z[1], z[3], z[5]
        base = max(ls[1], rs[1])
        if (hd[1] - base) / base >= max(0.03, 0.6 * dev) and abs(ls[1] / rs[1] - 1) <= sh and rs[0] - ls[0] >= 2 * ms and abs(z[4][1] / z[2][1] - 1) <= 0.08:
            s, b = line_fit([(z[2][0], z[2][1]), (z[4][0], z[4][1])])
            out.append(cand("hs", "down", (s, b), rs[0], ls[0], hd[1], hd[1] - (s * hd[0] + b)))
    # --- rectangle (tries the last 6, then the last 4 swings), triangles and wedges (last 4-6 swings)
    for nn in (6, 5, 4):
        if len(Z) < nn:
            continue
        z = Z[-nn:]
        H = [(a[0], a[1]) for a in z if a[2] == "H"]
        Lw = [(a[0], a[1]) for a in z if a[2] == "L"]
        if len(H) < 2 or len(Lw) < 2:
            continue
        span = z[-1][0] - z[0][0]
        if span < p["minspan"]:
            continue
        hmax, hmin = max(v for _, v in H), min(v for _, v in H)
        lmax, lmin = max(v for _, v in Lw), min(v for _, v in Lw)
        top, bot = float(np.mean([v for _, v in H])), float(np.mean([v for _, v in Lw]))
        flat_h = hmax / hmin - 1 <= tol
        flat_l = lmax / lmin - 1 <= tol
        if flat_h and flat_l and top / bot - 1 >= 0.8 * dev and top / bot - 1 <= 0.5:
            out.append(cand("rect", "both", flat(top), z[-1][0], z[0][0], None, top - bot, trig2=flat(bot)))
            break
        if nn < 5 or span < 2 * p["minspan"]:
            continue                                                     # triangles and wedges need at least 5 swing points and a real duration
        sh_, bh = line_fit(H)
        sl_, bl = line_fit(Lw)
        if any(abs(v - (sh_ * i + bh)) / v > 0.02 for i, v in H) or any(abs(v - (sl_ * i + bl)) / v > 0.02 for i, v in Lw):
            continue                                                     # the swing points must lie on their lines
        i0, i1 = z[0][0], z[-1][0]
        w0 = (sh_ * i0 + bh) - (sl_ * i0 + bl)
        w1 = (sh_ * i1 + bh) - (sl_ * i1 + bl)
        if w0 <= 0 or w1 <= 0 or w1 / w0 > 0.75:                      # the two lines must converge
            continue
        px = float(np.mean([v for _, v in H + Lw]))
        nh, nl = sh_ / px * 100 * 100, sl_ / px * 100 * 100            # slopes in % per 100 bars, roughly
        rising_lows = (Lw[-1][1] / Lw[0][1] - 1) >= 0.4 * dev
        falling_highs = (1 - H[-1][1] / H[0][1]) >= 0.4 * dev
        if flat_h and rising_lows:
            out.append(cand("asc", "up", flat(hmax), z[-1][0], z[0][0], Lw[-1][1] * (1 - tol), w0))
            break
        if flat_l and falling_highs:
            out.append(cand("desc", "down", flat(lmin), z[-1][0], z[0][0], H[-1][1] * (1 + tol), w0))
            break
        if sh_ < 0 and sl_ < 0 and sl_ > sh_ and falling_highs:
            out.append(cand("fw", "up", (sh_, bh), z[-1][0], z[0][0], Lw[-1][1] * (1 - tol), w0))
            break
        if sh_ > 0 and sl_ > 0 and sl_ > sh_ and rising_lows:
            out.append(cand("rw", "down", (sl_, bl), z[-1][0], z[0][0], H[-1][1] * (1 + tol), w0))
            break
    # --- V pattern / inverted V: one sharp leg down (up) and the recovery back to where it started
    vmin = max(0.12, 2.5 * dev)
    if len(Z) >= 2 and Z[-1][2] == "L" and Z[-2][2] == "H":
        (ia, ha, _), (ib, lb, _) = Z[-2], Z[-1]
        jj = ia
        for q in range(ib, ia - 1, -1):                     # the fall starts at the last bar that was still near the high
            if C[q] >= ha - 0.15 * (ha - lb):
                jj = q; break
        if (ha - lb) / ha >= vmin and ib - jj <= vb and ib - jj >= 3:
            out.append(cand("v", "up", flat(ha), ib, jj, lb * (1 - tol), ha - lb))
    if len(Z) >= 2 and Z[-1][2] == "H" and Z[-2][2] == "L":
        (ia, la, _), (ib, hb, _) = Z[-2], Z[-1]
        jj = ia
        for q in range(ib, ia - 1, -1):
            if C[q] <= la + 0.15 * (hb - la):
                jj = q; break
        if (hb - la) / la >= vmin and ib - jj <= vb and ib - jj >= 3:
            out.append(cand("iv", "down", flat(la), ib, jj, hb * (1 + tol), hb - la))
    return out


def resolve(c, C, t, lim, p, allow_pending):
    """-> record [pid, bars_ago(-1 pending), trigger, close vs trigger %, height %, duration, move since breakout %, target] or None"""
    s, b = c["trig"]
    key = c["key"]
    j = c["last"] + 1
    hi = min(lim, t)
    first = None
    while j <= hi:
        up_line = s * j + b
        if c["dir"] == "both":
            dn_line = c["trig2"][0] * j + c["trig2"][1]
            if C[j] > up_line * 1.003:
                first, key, side = j, "rect_up", "up"; break
            if C[j] < dn_line * 0.997:
                first, key, side = j, "rect_dn", "down"; break
        elif c["dir"] == "up":
            if C[j] > up_line * 1.003:
                first, side = j, "up"; break
            if c["inval"] is not None and C[j] < c["inval"]:
                return None
        else:
            if C[j] < up_line * 0.997:
                first, side = j, "down"; break
            if c["inval"] is not None and C[j] > c["inval"]:
                return None
        j += 1
    if first is None:
        if not allow_pending or t - c["last"] > p["pend_age"]:
            return None
        line = s * t + b
        if c["dir"] == "both":
            line_dn = c["trig2"][0] * t + c["trig2"][1]
            line = line if abs(C[t] / line - 1) <= abs(C[t] / line_dn - 1) else line_dn
            side = "up" if line == s * t + b else "down"
        else:
            side = c["dir"]
        dist = (C[t] / line - 1) * 100
        if abs(dist) > PEND_DIST or (side == "up" and dist > 0) or (side == "down" and dist < 0):
            return None
        if c["dir"] == "both":
            key = "rect_up" if side == "up" else "rect_dn"
        # V patterns need to have recovered quickly; a pending V is only reported when the recovery already started
        return [PID[key], -1, _f(line, 4), _f(dist), _f(c["height"] / C[t] * 100), int(t - c["start"]), None, _f(line + (c["height"] if side == "up" else -c["height"]), 4)]
    age = t - first
    if age > LOOK:
        return None
    if key in ("v", "iv") and first - c["last"] > 2 * p["vbars"]:
        return None
    line = s * first + b if c["dir"] != "both" else ((s * first + b) if side == "up" else (c["trig2"][0] * first + c["trig2"][1]))
    tgt = line + c["height"] if side == "up" else line - c["height"]
    return [PID[key], int(age), _f(line, 4), _f((C[t] / line - 1) * 100), _f(c["height"] / C[first] * 100), int(first - c["start"]), _f((C[t] / C[first] - 1) * 100), _f(tgt, 4)]


def scan_tf(O, H, L, C, tf):
    p = TFP[tf]
    n = len(C)
    if n < 60:
        return []
    w = min(n, p["win"])
    off = n - w
    H, L, C = H[off:], L[off:], C[off:]
    n = len(C)
    t = n - 1
    pc = np.concatenate([[C[0]], C[:-1]])
    tr = np.maximum(H - L, np.maximum(np.abs(H - pc), np.abs(L - pc)))
    atrp = float(np.median(tr / np.maximum(C, 1e-9)))          # typical bar range over the window (not the last 14 bars, which a breakout inflates)
    dev = min(p["devmax"], max(p["devmin"], p["devmult"] * atrp))
    Z = swings(H, L, p["k"], dev)
    if len(Z) < 2:
        return []
    best = {}
    # the swing list as it was before the last 0..5 swings formed, so earlier breakouts are found as well
    for cut in range(0, min(6, len(Z) - 1)):
        Zt = Z[:len(Z) - cut]
        lim = Z[len(Z) - cut][0] if cut else t
        for c in detect_all(Zt, p, dev, C, H, L):
            r = resolve(c, C, t, lim, p, allow_pending=(cut == 0))
            if r is None:
                continue
            k = r[0]
            cur = best.get(k)
            if cur is None or (r[1] >= 0 and (cur[1] < 0 or r[1] < cur[1])):
                best[k] = r
    # one pattern can satisfy several rules: keep the most specific (a rectangle contains a double top / bottom, a triple contains a double)
    drop = set()
    for big, smalls, tolr in (("rect_up", ("db", "asc"), 2), ("rect_dn", ("dt", "desc"), 2), ("tb", ("db", "rect_up"), 2), ("tt", ("dt", "rect_dn"), 2),
                              ("ihs", ("asc", "fw", "db"), 5), ("hs", ("desc", "rw", "dt"), 5)):
        if PID[big] in best:
            for sm in smalls:
                r = best.get(PID[sm])
                if r is not None and abs(r[1] - best[PID[big]][1]) <= tolr:
                    drop.add(PID[sm])
    # a V is just a swing leg: when a bigger pattern of the same bias completes at about the same time, report only the bigger pattern
    for vk in ("v", "iv"):
        if PID[vk] in best:
            bias = PATTERNS[PID[vk]][2]
            for k2, r2 in best.items():
                if k2 != PID[vk] and k2 not in drop and PATTERNS[k2][2] == bias and abs(r2[1] - best[PID[vk]][1]) <= 3:
                    drop.add(PID[vk])
    return sorted((v for k, v in best.items() if k not in drop), key=lambda r: (r[1] < 0, r[1]))


def scan_universe(uid):
    meta = UNIVERSES[uid]
    uni = B.build_universe(uid)
    info = {u[0]: u for u in uni}
    print(f"\n===== Chart patterns: {meta['label']} ({len(uni)} securities) =====", flush=True)
    frames, failed = G.download([u[0] for u in uni])
    freshest = max(df.index[-1] for df in frames.values())
    fresh = {s: df for s, df in frames.items() if (freshest - df.index[-1]).days <= STALE_DAYS}
    if len(fresh) < max(20, 0.3 * len(uni)):
        raise SystemExit("only %d of %d securities downloaded for %s - stopping so the old file is kept" % (len(fresh), len(uni), uid))
    rows = {"D": [], "W": []}
    for sym, df in fresh.items():
        try:
            _, disp, name, grp = info[sym]
            d = df.dropna(subset=["Close", "High", "Low"])
            C = d["Close"].to_numpy(float)
            head = dict(s=disp, n=name, g=grp, c=_f(C[-1], 4), ch=_f((C[-1] / C[-2] - 1) * 100) if len(C) > 1 else None)
            wk = d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna(subset=["Close"])
            for tf, frame in (("D", d), ("W", wk)):
                pats = scan_tf(frame["Open"].to_numpy(float), frame["High"].to_numpy(float), frame["Low"].to_numpy(float), frame["Close"].to_numpy(float), tf)
                if pats:
                    rows[tf].append(dict(head, p=pats))
        except Exception as e:
            print("  skipped", sym, type(e).__name__, e, flush=True)
    out = dict(updated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), asof=str(freshest.date()), id=uid, label=meta["label"], universe=len(uni), scanned=len(fresh), failed=failed,
               look=LOOK, patterns=[dict(id=a, key=b, bias=c, name=dn) for a, b, c, dn in PATTERNS], D=rows["D"], W=rows["W"])
    size = G.write_json(os.path.join(OUT_DIR, "patterns_%s.json" % uid), out)
    print("Done %s: scanned %d | daily rows %d | weekly rows %d | %d KB" % (meta["label"], len(fresh), len(rows["D"]), len(rows["W"]), size // 1024), flush=True)


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    todo = [a for a in argv if a in UNIVERSES] or list(UNIVERSES)
    if G.yf is None:
        raise SystemExit("yfinance is not installed")
    bad = 0
    for uid in todo:
        try:
            scan_universe(uid)
        except SystemExit as e:
            print("ERROR:", e, file=sys.stderr); bad += 1
        except Exception as e:
            print("ERROR in %s: %s: %s" % (uid, type(e).__name__, e), file=sys.stderr); bad += 1
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
