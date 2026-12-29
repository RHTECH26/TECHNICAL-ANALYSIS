#!/usr/bin/env python3
"""
MULTI-ASSET quant models for the Quant scan tab   (used by scan_quant.py - nothing to run here)

Universes
  multi_in  Nifty 500 stocks + GOLDBEES + GILT5YBEES + LIQUIDCASE         (back-test in INR)
  multi_us  US-listed equity ETFs + GLD (gold) + IEF (treasuries) + BIL (cash)   (back-test in USD)

Models
  ms_corsat   Core-Satellite Regime-Switching (your rulebook): 8 deterministic core stocks + 8 LightGBM-LGBMRanker stocks + 4 long-term-loser-reversal stocks,
              4 market regimes, drawdown circuit breaker, gold / debt trend gates, quarterly rotation + daily risk scaling.
  ms_cat      CatBoost Ranker Multi-Asset: CatBoostRanker picks the equity names; equity 25-75%, gold 5-25%, debt 20-50%,
              cash at most 40% - set by a transparent trend / risk score.   (India: 20 Nifty 500 stocks, US: 10 ETFs)

Every model is back-tested DAY BY DAY with costs: signals use the close of day t-1, trades happen at the close of day t.
"""
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import scan_quant as Q

ANN = 252
MIN_DUST = 0.005          # a position is left alone if the target is within 0.5% of NAV of what is held

SPEC = {
    "multi_in": dict(
        label="Multi-Asset India (Nifty 500 + Gold + Debt)", short="Multi-Asset India", base="stocks", currency="INR", capital=1000000,
        bench="^CRSLDX", bench_name="Nifty 500", cost=0.0007, rf=0.06, min_tv=5e7, N=20, maxw=0.05, sector_cap=3, cat_cap=None,
        sleeves=dict(
            gold=dict(chain=["GOLDBEES.NS"], disp="GOLDBEES", name="Nippon India ETF Gold BeES", accrual=0.0),
            debt=dict(chain=["GILT5YBEES.NS"], disp="GILT5YBEES", name="Nippon India ETF 5 Year Gilt", accrual=0.07),
            cash=dict(chain=["LIQUIDCASE.NS", "LIQUIDBEES.NS"], disp="LIQUIDCASE", name="Liquid ETF (overnight cash)", accrual=0.06),
            index=dict(chain=["NIFTYBEES.NS"], disp="NIFTYBEES", name="Nippon India ETF Nifty 50 BeES", accrual=0.0)),
        models=("ms_corsat", "ms_cat", "ms_corsat_lc", "ms_cat_lc"), N_cat=20),
    "multi_us": dict(
        label="Multi-Asset US ETFs (+ Gold + Treasuries)", short="Multi-Asset US ETFs", base="global_etf", currency="USD", capital=100000,
        bench="^IXIC", bench_name="Nasdaq Composite", cost=0.0010, rf=0.03, min_tv=2e6, N=10, maxw=0.10, sector_cap=None, cat_cap=3,
        sleeves=dict(
            gold=dict(chain=["GLD"], disp="GLD", name="SPDR Gold Shares", accrual=0.0),
            debt=dict(chain=["IEF"], disp="IEF", name="iShares 7-10 Year Treasury Bond ETF", accrual=0.03),
            cash=dict(chain=["BIL", "SGOV"], disp="BIL", name="SPDR 1-3 Month T-Bill ETF (cash)", accrual=0.03),
            index=dict(chain=["SPY"], disp="SPY", name="SPDR S&P 500 ETF", accrual=0.0)),
        models=("ms_cat", "ms_cat_lc"), N_cat=10),
}

MODELS = [
    dict(id="ms_corsat", name="Core-Satellite Multi-Asset (LGBMRanker)", level="Multi-Asset", uni=("multi_in",), ml=True,
         desc="Your rulebook, adjusted: 8 deterministic relative-strength core stocks + 8 LightGBM-ranker stocks from the Nifty 500 + 4 long-term-loser-reversal stocks (changed only every 6 months), plus GOLDBEES, GILT5YBEES and LIQUIDCASE. "
              "Four market regimes set the equity / gold / debt / cash mix, a drawdown circuit breaker cuts equity to 25%, stocks rotate each quarter-end.",
         rules=["Regime from t-1 close: Strong Bull (portfolio drawdown above -5%, Nifty 500 above 200-day average, 60-day volatility below 14%) 70% equity; Normal / High-Vol 55%; Caution 40%; Hard Defense (drawdown -8% or worse) 25%",
                "Gold and Debt step down to their floors (5% / 20%) when the ETF is below its 100-day average; the excess goes to LIQUIDCASE (cash max 50%)",
                "Quarter-end: top 200 liquid Nifty 500 stocks, positive 12-1 month excess return over Nifty 500, relative-strength ratio above its 200-day average",
                "Core 8 (40% of the stock budget): score = 12-1 excess return / 120-day downside deviation, keep holdings inside the top 17, weights 1/Vol60, max 5% each",
                "ML 8: LGBMRanker (LambdaRank, depth 3, 7 leaves) trained expanding-window, refit every 6 months, 65-day embargo, target = next-quarter excess-return quintile; keep holdings inside the top 18, 40% of the stock budget, weights score/Vol60, max 4.5% each",
                "Loser-reversal 4 (20% of the stock budget): same universe as core and ML (top 200 Nifty 500 by 60-day traded value); changes only at the June and December rotation, nothing in between; lowest 3-year return skipping the latest year, skip anything down more than 35% over the last 12 months, not already in core or ML, equal weight, keep holdings inside the top 6, max 5% each. Max 3 stocks per sector across the 20; mid-quarter regime changes only scale the 20 held weights up or down (no stock swaps)",
                "Costs 7 bps per side (14 bps round trip); signals at the t-1 close, trades at the t close",
                "One practical addition to the rulebook: a switch to a MORE aggressive regime must hold for 3 closes in a row (stops whipsaw around the 14% volatility line); a more defensive switch is acted on at once"]),
    dict(id="ms_cat", name="CatBoost Ranker Multi-Asset", level="Multi-Asset", uni=("multi_in", "multi_us"), ml=True,
         desc="CatBoostRanker (YetiRank, trained walk-forward) picks the equity names; a transparent trend / risk score sets equity 25-75%, gold 5-25%, debt 20-50%, cash at most 40%.",
         rules=["Equity sleeve: CatBoostRanker on 11 price features, rank target = next-quarter return quintile, walk-forward with embargo, refit every 6 months",
                "Top N by predicted rank (keep holdings inside the top 1.5 x N), weights 1/Vol60 with caps and a sector / category limit; rotated each quarter-end",
                "Risk score (0 to 1) = market above 200-day average (x2) + positive 12-1 momentum + calm volatility + portfolio drawdown better than -5%; Equity = 25% + 50% x score",
                "Gold = 5% + up to 20% when gold is above its 100-day average and rising; Debt = 20% + up to 30% on the same test for the debt ETF",
                "If the total is over 100% debt, then gold, then equity are cut towards their floors; if cash would be above 40% debt, then equity, then gold are raised",
                "Portfolio drawdown of -8% or worse from its 1-year high forces equity to the 25% floor until the drawdown is back inside -5%; allocation is checked daily and traded only when it moves by 5% or more; a more aggressive mix must hold for 3 closes in a row, a more defensive one is acted on at once"]),
]

MODELS += [
    dict(id="ms_corsat_lc", name="Core-Satellite Multi-Asset · Low-Churn", level="Multi-Asset", uni=("multi_in",), ml=True,
         desc="Same rulebook, built for low turnover: the 20 stocks are held fixed between half-yearly rotations, the equity swing is done with ONE index ETF (NIFTYBEES), and the mix is only changed on big moves.",
         rules=["Stocks: same screens and the same 8 core + 8 LGBMRanker + 4 loser-reversal picks (loser-reversal from the same top-200 pool), but rotated only every 6 months (June, December) and a holding is kept until it falls out of the top 27 (core) / top 30 (ML) / top 12 (loser-reversal); equal weight inside each sleeve",
                "Between rotations the stocks are NOT re-sized when the regime changes. Up to 40% of NAV sits in stocks; any further equity is held in NIFTYBEES",
                "Stocks are never trimmed between rotations: if the equity target falls below what they hold, the index ETF goes to zero and equity stays slightly above target until the next rotation",
                "Regime and gate rules are the rulebook's, but they are checked at month-end only, a trade needs a 10-point move in equity, gold or debt, and a more aggressive change must show on 2 month-end checks in a row (the 8% drawdown breaker still acts at once)",
                "Positions within 1% of target are left alone; costs 7 bps per side"]),
    dict(id="ms_cat_lc", name="CatBoost Ranker Multi-Asset · Low-Churn", level="Multi-Asset", uni=("multi_in", "multi_us"), ml=True,
         desc="Same CatBoost picks and asset bands, built for low turnover: stocks fixed between half-yearly rotations, equity swing done with one index ETF, mix changed only on big moves.",
         rules=["Stocks: CatBoostRanker picks, rotated every 6 months, a holding is kept until it falls out of the top 2 x N; equal weights",
                "Up to 40% of NAV in the picked stocks; equity above that is held in the index ETF (NIFTYBEES for India, SPY for US)",
                "Bands unchanged: equity 25-75%, gold 5-25%, debt 20-50%, cash max 40%",
                "Allocation checked at month-end, traded only on a 10-point move in any asset class, a more aggressive change must show on 2 month-end checks in a row; the 8% drawdown breaker acts at once"]),
]
LC_STOCK_BUDGET = 0.40     # NAV share held in the picked stocks / ETFs in the low-churn versions
LC_BAND = 10.0             # points a target must move before the low-churn versions trade
LC_DUST = 0.01
LC_SLEEVE_TOL = 0.03       # between rotations a sleeve (index / gold / debt) is left alone if within 3 points of target

BANDS = {"ms_corsat": dict(eq=(25, 75), gold=(5, 25), debt=(20, 35), cash=(0, 50)),
         "ms_cat": dict(eq=(25, 75), gold=(5, 25), debt=(20, 50), cash=(0, 40))}
BANDS["ms_corsat_lc"], BANDS["ms_cat_lc"] = BANDS["ms_corsat"], BANDS["ms_cat"]


# ------------------------------------------------------------------ universes
def universe(uid):
    """returns (spec, uni, chains): uni = [(yahoo, display, name, group)] for EVERYTHING to download"""
    import scan_buy_watchlist as B
    sp = SPEC[uid]
    base = B.build_universe(sp["base"])
    if uid == "multi_us":
        base = [u for u in base if "." not in u[0] and not str(u[0]).startswith("^")
                and not str(u[3]).split("|")[-1] in ("Commodities", "Fixed Income")]
    uni = list(base)
    seen = {u[0] for u in uni}
    for role, s in sp["sleeves"].items():
        for tk in s["chain"]:
            if tk not in seen:
                uni.append((tk, tk, s["name"], "SLEEVE"))
                seen.add(tk)
    return sp, uni, {r: s["chain"] for r, s in sp["sleeves"].items()}


def clean_prices(C, thr, label=""):
    """remove impossible one-day jumps (bad Yahoo ticks, unadjusted splits / demergers): a daily move bigger than thr is treated as a data error and set to 0.
    returns (cleaned prices, list of (ticker, date, move) that were fixed)"""
    r = C.pct_change(fill_method=None)
    bad = r.abs() > thr
    fixed = []
    if bad.values.any():
        for t in bad.columns[bad.any()]:
            for d in bad.index[bad[t]]:
                fixed.append((t, str(d.date()), float(r.at[d, t])))
    r = r.mask(bad, 0.0)
    lvl = (1 + r.fillna(0.0)).cumprod()
    out = (lvl * C.bfill().iloc[0]).where(C.notna())
    return out, fixed


def splice(frames, chain, accrual, idx):
    """one price series from a chain of tickers: first available return wins, flat yearly accrual before any real data. returns (price, first real date)"""
    rets, first = None, None
    for k, tk in enumerate(chain):
        if tk not in frames:
            continue
        px = frames[tk]["Close"].reindex(idx).ffill(limit=5)
        px = clean_prices(px.to_frame("x"), 0.15)[0]["x"]
        r = px.pct_change(fill_method=None)
        if k == 0 and px.notna().any():
            first = px.first_valid_index()
        rets = r if rets is None else rets.fillna(r)
    if rets is None:
        rets = pd.Series(np.nan, index=idx)
    daily = (1 + accrual) ** (1 / ANN) - 1
    started = rets.notna().cumsum() > 0
    rets = rets.where(started, daily).fillna(0.0)
    return (100.0 * (1 + rets).cumprod()), first


# ------------------------------------------------------------------ rank learners
class Ranker:
    """walk-forward learning-to-rank. featfn(d) -> DataFrame of features (index = names) at position d, labels = next 63-day cross-sectional quintile"""

    def __init__(self, kind, featfn, P, Bv, cols, every=126, embargo=65, min_dates=24, max_dates=60, hz=63):
        self.kind, self.featfn, self.P, self.Bv, self.cols = kind, featfn, P, Bv, cols
        self.every, self.embargo, self.min_dates, self.max_dates, self.hz = every, embargo, min_dates, max_dates, hz
        self.cache, self.imp, self.ic, self.engine = {}, {}, [], kind
        self.n = P.shape[0]

    def _xy(self, d):
        if d in self.cache:
            return self.cache[d]
        X = self.featfn(d)
        y = None
        if X is not None and len(X) >= 30 and d + self.hz < self.n:
            j = [self.cols[t] for t in X.index]
            fw = self.P[d + self.hz, j] / self.P[d, j] - 1 - (self.Bv[d + self.hz] / self.Bv[d] - 1)
            fw = pd.Series(fw, index=X.index)
            ok = fw.notna() & np.isfinite(fw)
            if ok.sum() >= 30:
                q = np.floor(fw[ok].rank(pct=True, method="first") * 5 - 1e-9).clip(0, 4).astype(int)
                y = (q, fw[ok])
        self.cache[d] = (X, y)
        return self.cache[d]

    def _fit(self, tds):
        Xs, ys, gs = [], [], []
        for k, d in enumerate(tds):
            X, y = self._xy(d)
            if y is None:
                continue
            Xi = X.loc[y[0].index]
            Xs.append(Xi.values)
            ys.append(y[0].values)
            gs.append(np.full(len(Xi), k))
        if len(Xs) < self.min_dates:
            return None
        Xa, ya, ga = np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)
        names = list(self._xy(tds[0])[0].columns)
        if self.kind == "lgbm":
            import lightgbm as lgb
            m = lgb.LGBMRanker(objective="lambdarank", n_estimators=120, learning_rate=0.05, max_depth=3, num_leaves=7, min_child_samples=60,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=8.0, verbose=-1, n_jobs=2, random_state=7)
            m.fit(Xa, ya, group=np.bincount(ga)[np.unique(ga)])
            self.engine = "lightgbm LGBMRanker (lambdarank)"
            self.imp = dict(zip(names, [float(x) for x in m.feature_importances_]))
        else:
            from catboost import CatBoostRanker
            m = CatBoostRanker(loss_function="YetiRank", iterations=200, depth=4, learning_rate=0.06, l2_leaf_reg=6, random_seed=7,
                               verbose=False, thread_count=2, allow_writing_files=False)
            m.fit(Xa, ya, group_id=ga)
            self.engine = "CatBoostRanker (YetiRank)"
            self.imp = dict(zip(names, [float(x) for x in m.get_feature_importance(type="PredictionValuesChange")]))
        return m

    def run(self, dates, first=300):
        """{position: Series of predicted scores}. A date with too little history gets no prediction."""
        TD = list(range(first, self.n, 21))
        out, model, last = {}, None, -10 ** 9
        for s in sorted(dates):
            if model is None or s - last >= self.every:
                tds = [d for d in TD if d <= s - self.embargo][-self.max_dates:]
                m = self._fit(tds) if len(tds) >= self.min_dates else None
                if m is not None:
                    model, last = m, s
            if model is None:
                continue
            X = self.featfn(s)
            if X is None or len(X) < 10:
                continue
            out[s] = pd.Series(model.predict(X.values), index=X.index)
            _, y = self._xy(s)
            if y is not None and len(y[1]) > 20:
                c = out[s].reindex(y[1].index).dropna()
                if len(c) > 20:
                    self.ic.append(float(pd.Series(c).corr(y[1].reindex(c.index), method="spearman")))
        return out


# ------------------------------------------------------------------ the simulation
def capfill(rel, budget, cap):
    """weights = budget x rel, each at most cap (excess spread over the rest, what cannot be placed is returned as cash)"""
    w = {k: budget * v for k, v in rel.items() if v > 0}
    for _ in range(50):
        over = [k for k, v in w.items() if v > cap + 1e-12]
        if not over:
            break
        ex = sum(w[k] - cap for k in over)
        for k in over:
            w[k] = cap
        free = [k for k in w if w[k] < cap - 1e-12]
        tot = sum(w[k] for k in free)
        if not free or tot <= 0:
            break
        for k in free:
            w[k] += ex * w[k] / tot
    return w


def fit_bands(E, G, D, b):
    """bring (equity, gold, debt) inside the bands, cash = the rest, cash inside its band. all in % of NAV"""
    lo = dict(E=b["eq"][0], G=b["gold"][0], D=b["debt"][0])
    hi = dict(E=b["eq"][1], G=b["gold"][1], D=b["debt"][1])
    v = dict(E=min(max(E, lo["E"]), hi["E"]), G=min(max(G, lo["G"]), hi["G"]), D=min(max(D, lo["D"]), hi["D"]))
    over = sum(v.values()) - 100
    if over > 0:                                        # too much: cut debt, then gold, then equity down to their floors
        for k in ("D", "G", "E"):
            c = min(over, v[k] - lo[k])
            v[k] -= c
            over -= c
    cash_max = b["cash"][1]
    need = (100 - sum(v.values())) - cash_max
    if need > 0:                                        # too much cash: raise debt, then equity, then gold
        for k in ("D", "E", "G"):
            c = min(need, hi[k] - v[k])
            v[k] += c
            need -= c
    return v["E"], v["G"], v["D"], max(0.0, 100 - sum(v.values()))


class Sim:
    def __init__(self, uid, sp, C, Cfull, B, sleeve_cols, sleeve_px, grp, disp, name, sectors_cap):
        self.uid, self.sp = uid, sp
        self.C, self.B = C, B
        self.idx = C.index
        self.n = len(self.idx)
        self.eqcols = [c for c in C.columns if c not in sleeve_cols.values()]
        self.sc = sleeve_cols                                   # role -> column name
        self.allcols = list(C.columns)
        self.col = {t: i for i, t in enumerate(self.allcols)}
        self.P = Cfull.values
        self.grp, self.disp, self.name = grp, disp, name
        self.capn = sectors_cap

    # ---- market signals (numpy arrays over time, all as of the close of each day)
    def signals(self):
        B, idx = self.B, self.idx
        sma200 = B.rolling(200, min_periods=150).mean()
        self.mk_up = (B > sma200).values
        self.mk_ok = sma200.notna().values
        rb = B.pct_change()
        self.vol60 = (rb.rolling(60, min_periods=50).std() * math.sqrt(ANN)).values
        self.vol_med = pd.Series(self.vol60, index=idx).rolling(252, min_periods=120).median().values
        self.mom12 = (B.shift(21) / B.shift(252) - 1).values
        for role in ("gold", "debt"):
            px = self.C[self.sc[role]]
            s100 = px.rolling(100, min_periods=80).mean()
            setattr(self, role + "_up", (px > s100).fillna(True).values)
            setattr(self, role + "_mom", (px / px.shift(126) - 1).fillna(0).values)

    # ---- asset-class allocation at signal day s. dd = portfolio drawdown from its 1-year high.  returns (E,G,D,C in %, key, regime text)
    def alloc(self, kind, s, dd):
        if kind == "ms_corsat":
            up = bool(self.mk_up[s]) and bool(self.mk_ok[s])
            v = self.vol60[s]
            if dd <= -0.08:
                reg, (E, G, D, Cs) = 4, (25, 15, 20, 40)
            elif dd <= -0.05 or not up:
                reg, (E, G, D, Cs) = 3, (40, 20, 30, 10)
            elif np.isfinite(v) and v >= 0.14:
                reg, (E, G, D, Cs) = 2, (55, 15, 25, 5)
            else:
                reg, (E, G, D, Cs) = 1, (70, 10, 20, 0)
            gg, dg = (not self.gold_up[s]), (not self.debt_up[s])
            if gg and G > 5:
                Cs += G - 5
                G = 5
            if dg and D > 20:
                Cs += D - 20
                D = 20
            Cs = min(Cs, 50)
            names = {1: "Strong Bull", 2: "Normal / High-Vol", 3: "Caution", 4: "Hard Defense"}
            txt = names[reg] + (" · gold gate" if gg else "") + (" · debt gate" if dg else "")
            return E, G, D, Cs, (reg, gg, dg), txt
        # CatBoost multi-asset: transparent score
        up = bool(self.mk_up[s]) and bool(self.mk_ok[s])
        m12 = self.mom12[s]
        calm = bool(np.isfinite(self.vol60[s]) and np.isfinite(self.vol_med[s]) and self.vol60[s] <= self.vol_med[s])
        sc = (2 * (1 if up else 0) + (1 if (np.isfinite(m12) and m12 > 0) else 0) + (1 if calm else 0) + (1 if dd > -0.05 else 0)) / 5.0
        E = 25 + 50 * sc
        if dd <= -0.08:
            self.cb = True                  # circuit breaker latches until the drawdown is back inside -5%
        elif dd > -0.05:
            self.cb = False
        if getattr(self, "cb", False):
            E = 25
        g = 0.5 * (1 if self.gold_up[s] else 0) + 0.5 * (1 if self.gold_mom[s] > 0 else 0)
        d = 0.5 * (1 if self.debt_up[s] else 0) + 0.5 * (1 if self.debt_mom[s] > 0 else 0)
        G = 5 + 20 * g * (1 - 0.5 * sc)
        D = 20 + 30 * d * (1 - 0.5 * sc)
        E, G, D, Cs = fit_bands(E, G, D, BANDS["ms_cat"])
        key = (E, G, D, Cs)
        txt = "risk score %.1f%s" % (sc, " · circuit breaker" if getattr(self, "cb", False) else "")
        return E, G, D, Cs, key, txt


def run_sim(sim, kind, select, RB, s0, lc=False):
    """day-by-day back-test. select(s, held) -> (groups, held') at each quarter-end. returns res dict (same shape as scan_quant.run_model)"""
    n, P, idx = sim.n, sim.P, sim.idx
    sp = sim.sp
    cost = sp["cost"]
    cap_nav = {"ms_corsat": (0.05, 0.045, 0.05), "ms_cat": (sp["maxw"],)}[kind]
    ncol = len(sim.allcols)
    cashc, goldc, debtc = (sim.col[sim.sc[r]] for r in ("cash", "gold", "debt"))
    indexc = sim.col[sim.sc["index"]]
    dust = LC_DUST if lc else MIN_DUST
    turn_rot = turn_reg = 0.0
    last_t = (0.0, 0.0, 0.0)
    maxjump = (None, 0.0, [])
    units = np.zeros(ncol)
    eq = np.full(n, np.nan)
    wcls = np.full((n, 4), np.nan)
    nav_hist = np.full(n, np.nan)
    tx, ledger, closed = [], {}, []
    turn = costs = 0.0
    held, groups, last_key, started = {}, [], None, False
    last_E, pend_key, pend_n = 0.0, None, 0
    RBs = set(RB)
    t0 = s0 + 1
    names = sim.allcols
    hold_hist = []
    capital = sp["capital"]
    for t in range(t0, n):
        s = t - 1
        px = P[t]
        val = units * px
        nav = float(val.sum()) if started else 100.0
        nav_pre_, units_prev = nav, units.copy()
        nav_hist[t] = nav
        lo = max(t0, s - 251)
        peak = np.nanmax(nav_hist[lo:t]) if started and t > t0 else nav
        dd = (nav_hist[s] / peak - 1) if (started and s >= t0 and np.isfinite(nav_hist[s]) and peak > 0) else 0.0
        rot = (s in RBs and s >= s0) or not started
        E, G, D, Cs, key, txt = sim.alloc(kind, s, dd)
        if lc and started and not rot:
            # low-churn: month-end check, 10-point move needed, more aggressive needs 2 month-end checks, drawdown breaker is immediate
            urgent = dd <= -0.08 and E < last_t[0] - 1e-9
            month_end = t + 1 < n and idx[t + 1].month != idx[t].month
            if not urgent and not month_end:
                chg = False
            else:
                chg = urgent or max(abs(E - last_t[0]), abs(G - last_t[1]), abs(D - last_t[2])) >= LC_BAND
                if chg and not urgent and E > last_t[0] + 1e-9:
                    pend_n += 1
                    chg = pend_n >= 2
                elif not chg:
                    pend_n = 0
        elif kind == "ms_cat" and last_key is not None and not rot:
            chg = max(abs(a - b_) for a, b_ in zip(key, last_key)) >= 5.0
        else:
            chg = key != last_key
        if lc:
            pass
        elif chg and started and not rot and E > last_E + 1e-9:
            # a more aggressive mix has to hold for 3 closes in a row (stops whipsaw); a more defensive one is acted on at once
            pend_n = pend_n + 1 if key == pend_key else 1
            pend_key = key
            chg = pend_n >= 3
        elif not (chg and started and not rot):
            pend_key, pend_n = None, 0
        if rot or chg:
            curw = val / nav if started else np.zeros(ncol)
            if rot:
                groups, held = select(s, held)
            elif lc:
                pass
            else:
                # mid-quarter risk scaling: same stocks, current relative weights, no swaps
                ng = []
                for g in groups:
                    cw = {k: curw[sim.col[k]] for k in g["rel"] if curw[sim.col[k]] > 1e-9}
                    tot = sum(cw.values())
                    ng.append(dict(g, rel={k: v / tot for k, v in cw.items()} if tot > 0 else {}))
                groups = ng
            tw = np.zeros(ncol)
            stock_sum = 0.0
            if lc and not rot:
                # stocks are never touched between rotations: they stay as they are (drifted).
                # Equity moves only through the index ETF; if the equity target is below what the stocks already hold,
                # the index ETF goes to zero and equity stays a little above target until the next rotation.
                mem = [sim.col[k] for g in groups for k in g["rel"] if curw[sim.col[k]] > 1e-9]
                for j in mem:
                    tw[j] = curw[j]
                stock_sum = float(sum(curw[j] for j in mem))
            else:
                budget = min(E / 100.0, LC_STOCK_BUDGET) if lc else E / 100.0
                for g, cp in zip(groups, cap_nav):
                    w = capfill(g["rel"], budget * g["share"], cp)
                    for k, v in w.items():
                        tw[sim.col[k]] = v
                        stock_sum += v
            if lc:
                tw[indexc] = max(0.0, E / 100.0 - stock_sum)
            tw[goldc], tw[debtc] = G / 100.0, D / 100.0
            tw[cashc] = max(0.0, 1.0 - tw[goldc] - tw[debtc] - tw[indexc] - stock_sum)
            # leave tiny differences alone
            if started:
                for j in range(ncol):
                    dj = LC_SLEEVE_TOL if (lc and not rot and j in (goldc, debtc, indexc)) else dust
                    if j != cashc and curw[j] > 0 and tw[j] > 0 and abs(tw[j] - curw[j]) < dj:
                        tw[j] = curw[j]
                tw[cashc] = max(0.0, 1.0 - (tw.sum() - tw[cashc]))
            tot = tw.sum()
            if lc and not rot and tot > 1.0 + 1e-9:
                # between rotations the stocks are never scaled: take the excess from the index ETF first, then gold / debt pro-rata
                ex = tot - 1.0
                take = min(ex, tw[indexc]); tw[indexc] -= take; ex -= take
                if ex > 1e-12:
                    gd = tw[goldc] + tw[debtc]
                    if gd > 0:
                        f_ = max(0.0, 1.0 - ex / gd)
                        tw[goldc] *= f_; tw[debtc] *= f_
                tot = tw.sum()
            if tot > 1.0:
                tw /= tot
            dlt = tw - curw
            dlt[cashc] = 0.0
            tr = float(np.abs(dlt).sum())
            c_ = cost * tr
            costs += c_
            turn += tr / 2.0
            if rot:
                turn_rot += tr / 2.0
            else:
                turn_reg += tr / 2.0
            nav_post = nav * (1 - c_)
            for j in np.where(np.abs(dlt) > 1e-9)[0]:
                a, b = curw[j], tw[j]
                tk = names[j]
                pxj = float(px[j])
                if a < 1e-6 and b > 0:
                    act = "ENTER"
                    ledger[tk] = (t, pxj)
                    xr = None
                elif b < 1e-6:
                    act = "EXIT"
                    xr = None
                    if tk in ledger:
                        e0 = ledger.pop(tk)
                        closed.append((tk, e0[0], t, pxj / e0[1] - 1))
                        xr = [round((pxj / e0[1] - 1) * 100, 1), round((t - e0[0]) / 21.0, 1)]
                else:
                    act = "ADD" if b > a else "TRIM"
                    xr = None
                amt = (b - a) * nav / 100.0 * capital
                tx.append([str(idx[t].date()), sim.disp[tk], act, round(pxj, 2), round(a * 100, 2), round(b * 100, 2), round(amt),
                           int(round(abs(amt) / pxj)) if pxj else 0, round(cost * abs(b - a) * nav / 100.0 * capital, 1)] + (xr if xr else [None, None]))
            units = tw * nav_post / px
            val = units * px
            nav = float(val.sum())
            nav_hist[t] = nav
            last_key, started, last_E, pend_key, pend_n = key, True, E, None, 0
            last_t = (E, G, D)
            hold_hist.append((t, {names[j]: float(tw[j]) for j in np.where(tw > 1e-9)[0]}))
        eq[t] = nav
        if started and t > t0 and np.isfinite(eq[t - 1]) and eq[t - 1] > 0:
            rr = nav_pre_ / eq[t - 1] - 1
            if abs(rr) > abs(maxjump[1]):
                contrib = units_prev * (px - P[t - 1]) / eq[t - 1]
                top = np.argsort(-np.abs(contrib))[:3]
                maxjump = (str(idx[t].date()), float(rr), [(names[j], round(float(contrib[j]) * 100, 1)) for j in top])
        v2 = val / nav
        stocks_w = float(sum(v2[j] for j in range(ncol) if j not in (goldc, debtc, cashc)))
        wcls[t] = [stocks_w, v2[goldc], v2[debtc], v2[cashc]]
        sim.reg_now = txt
    cur = {names[j]: float(units[j] * P[n - 1, j] / eq[n - 1]) for j in range(ncol) if units[j] > 0}
    return dict(eq=eq, tx=tx, closed=closed, open=ledger, cur=cur, turn=turn, costs=costs, start_k=0, E=float(eq[n - 1]), hold_hist=hold_hist, turn_rot=turn_rot, turn_reg=turn_reg,
                wcls=wcls, maxjump=maxjump, held=held, groups=groups, last_alloc=(E, G, D, Cs), reg_now=txt)


# ------------------------------------------------------------------ selection logic
def build_selectors(sim, uid, kind, RB, F_in, FR, lc=False, shared=None):
    """returns (select function, ranker, preds)"""
    sp = sim.sp
    n = sim.n
    Ce = sim.C[sim.eqcols]
    P = sim.P
    Bv = sim.B.values
    cols = {t: sim.col[t] for t in sim.eqcols}
    idx_ = sim.idx
    sectors = sim.grp
    capn = sim.capn
    dates = sorted(set(RB) | {n - 1})
    if kind == "ms_corsat":
        r = Ce.pct_change(fill_method=None)
        Bs = sim.B
        ex12 = (Ce.shift(21) / Ce.shift(252) - 1).sub(Bs.shift(21) / Bs.shift(252) - 1, axis=0)
        ex6 = (Ce.shift(21) / Ce.shift(126) - 1).sub(Bs.shift(21) / Bs.shift(126) - 1, axis=0)
        RS = Ce.div(Bs, axis=0)
        rsd = (RS / RS.rolling(200, min_periods=160).mean() - 1).shift(21)
        dsd = np.sqrt((r.clip(upper=0) ** 2).rolling(120, min_periods=100).mean())
        vol60 = r.rolling(60, min_periods=50).std() * math.sqrt(ANN)
        Vf = (Ce * F_in["V"]).copy()
        tv20, tv60 = Vf.rolling(20, min_periods=15).mean(), Vf.rolling(60, min_periods=40).mean()
        m36 = Ce.shift(252) / Ce.shift(756) - 1          # 3-year return, skipping the latest year (loser-reversal score)
        m12 = Ce.shift(21) / Ce.shift(252) - 1           # raw 12-1 month return (crash filter)
        A = dict(ex12=ex12, ex6=ex6, rsd=rsd, dsd=dsd, vol60=vol60, tv20=tv20, tv60=tv60, m36=m36, m12=m12)

        def pool(d):
            """top 200 by 60-day turnover that have all features"""
            t60 = A["tv60"].iloc[d].dropna()
            t60 = t60[t60 > 0].nlargest(200)
            return t60.index

        def featfn(d):
            ix = pool(d)
            if len(ix) < 60:
                return None
            X = pd.DataFrame({k: A[k].iloc[d].reindex(ix) for k in ("ex12", "ex6", "rsd", "dsd", "vol60", "tv20")})
            X = X.dropna(thresh=4)
            if len(X) < 30:
                return None
            return X.rank(pct=True).fillna(0.5) - 0.5

        if shared is not None and kind in shared:
            rk, preds = shared[kind]
        else:
            rk = Ranker("lgbm", featfn, P, Bv, cols, every=126, embargo=65, min_dates=24)
            preds = rk.run(dates)
            if shared is not None:
                shared[kind] = (rk, preds)
        kc, km, kl = (27, 30, 12) if lc else (17, 18, 6)

        def select(s, held):
            ix = pool(s)
            e12, rs_, ds_, v60 = A["ex12"].iloc[s].reindex(ix), A["rsd"].iloc[s].reindex(ix), A["dsd"].iloc[s].reindex(ix), A["vol60"].iloc[s].reindex(ix)
            elig = [t for t in ix if np.isfinite(e12[t]) and e12[t] > 0 and np.isfinite(rs_[t]) and rs_[t] > 0 and np.isfinite(ds_[t]) and ds_[t] > 0 and np.isfinite(v60[t]) and v60[t] > 0]
            cnt = {}

            def can(t):
                g = sectors.get(t)
                return g is None or cnt.get(g, 0) < capn

            def take(t):
                g = sectors.get(t)
                if g is not None:
                    cnt[g] = cnt.get(g, 0) + 1
            score = pd.Series({t: e12[t] / ds_[t] for t in elig}).sort_values(ascending=False)
            rank = {t: i + 1 for i, t in enumerate(score.index)}
            core = []
            for t in held.get("core", []):
                if t in rank and rank[t] <= kc and can(t) and len(core) < 8:
                    core.append(t)
                    take(t)
            for t in score.index:
                if len(core) >= 8:
                    break
                if t not in core and can(t):
                    core.append(t)
                    take(t)
            ml = []
            ps = preds.get(s)
            if ps is not None:
                cand = ps.reindex([t for t in elig if t not in core]).dropna().sort_values(ascending=False)
                mrank = {t: i + 1 for i, t in enumerate(cand.index)}
                for t in held.get("ml", []):
                    if t in mrank and mrank[t] <= km and can(t) and len(ml) < 8:
                        ml.append(t)
                        take(t)
                for t in cand.index:
                    if len(ml) >= 8:
                        break
                    if t not in ml and can(t):
                        ml.append(t)
                        take(t)
                pr = cand.reindex(ml).rank(pct=True) + 0.5
            # loser-reversal sleeve: 3-year losers (skip the latest year) in the Large+Mid cap 250, not already held above
            used = set(core) | set(ml)
            tv_ = A["tv60"].iloc[s]
            pl = list(ix)                      # same universe as core and ML: top 200 Nifty 500 stocks by 60-day traded value
            m36s, m12s = A["m36"].iloc[s].reindex(pl), A["m12"].iloc[s].reindex(pl)
            okl = [t for t in pl if np.isfinite(m36s[t]) and np.isfinite(m12s[t]) and m12s[t] > -0.35 and tv_.get(t, 0) > 0 and t not in used]
            lsc = (-m36s.reindex(okl)).sort_values(ascending=False)
            lrank = {t: i + 1 for i, t in enumerate(lsc.index)}
            ltr = []
            if idx_[s].month not in (6, 12) and held.get("ltr"):
                # this sleeve changes only at the June / December rotation, in every version: nothing in between
                ltr = [t for t in held["ltr"] if np.isfinite(A["m36"].iloc[s].get(t, np.nan))][:4]
                for t in ltr:
                    take(t)
            for t in ([] if ltr else held.get("ltr", [])):
                if t in lrank and lrank[t] <= kl and can(t) and len(ltr) < 4:
                    ltr.append(t)
                    take(t)
            for t in (lsc.index if (idx_[s].month in (6, 12) or not ltr) else []):
                if len(ltr) >= 4:
                    break
                if t not in ltr and can(t):
                    ltr.append(t)
                    take(t)
            cw = {t: (1.0 if lc else 1.0 / v60[t]) for t in core}
            ct = sum(cw.values()) or 1.0
            g1 = dict(rel={t: v / ct for t, v in cw.items()}, share=0.4)
            if ml:
                mw = {t: (1.0 if lc else pr[t] / v60[t]) for t in ml}
                mt = sum(mw.values())
                g2 = dict(rel={t: v / mt for t, v in mw.items()}, share=0.4)
            else:
                g2 = dict(rel={}, share=0.4)
            if ltr:
                g3 = dict(rel={t: 1.0 / len(ltr) for t in ltr}, share=0.2)
            else:
                g3 = dict(rel={}, share=0.2)
            return [g1, g2, g3], dict(core=core, ml=ml, ltr=ltr)

        return select, rk, preds

    # ---- CatBoost multi-asset
    N = sp["N_cat"]
    Fx = F_in["F"]
    mt = sp["min_tv"]

    def featfn(d):
        f = Q.frame_at(Fx, d, mt)
        f = f.loc[[c for c in f.index if c in cols]]
        f = f.loc[f["tv"].fillna(0).nlargest(500).index]
        if len(f) < 30:
            return None
        return Q.rank_norm(f[Q.FEATS]).fillna(0)

    if shared is not None and kind in shared:
        rk, preds = shared[kind]
    else:
        rk = Ranker("cat", featfn, P, Bv, cols, every=126, embargo=65, min_dates=24)
        preds = rk.run(dates)
        if shared is not None:
            shared[kind] = (rk, preds)
    kb = 2.0 if lc else Q.BUFFER
    per = capn if capn else sp["cat_cap"]

    def select(s, held):
        ps = preds.get(s)
        if ps is None:
            return [dict(rel={}, share=1.0)], dict(eq=[])
        cand = ps.sort_values(ascending=False)
        rank = {t: i for i, t in enumerate(cand.index)}
        cnt, chosen = {}, []

        def can(t):
            g = sectors.get(t)
            return per is None or g is None or cnt.get(g, 0) < per

        def take(t):
            g = sectors.get(t)
            if g is not None:
                cnt[g] = cnt.get(g, 0) + 1
        for t in held.get("eq", []):
            if t in rank and rank[t] < int(kb * N) and can(t) and len(chosen) < N:
                chosen.append(t)
                take(t)
        for t in cand.index:
            if len(chosen) >= N:
                break
            if t not in chosen and can(t):
                chosen.append(t)
                take(t)
        vv = {t: float(Fx["vol12"].iloc[s].get(t, np.nan)) for t in chosen}
        w = {t: (1.0 if lc else 1.0 / v) for t, v in vv.items() if np.isfinite(v) and v > 0}
        if not w:
            w = {t: 1.0 for t in chosen}
        tot = sum(w.values())
        return [dict(rel={t: v / tot for t, v in w.items()}, share=1.0)], dict(eq=chosen)

    return select, rk, preds


# ------------------------------------------------------------------ one universe
def run_multi(uid, uni, frames, bser, chains, sectors=None, prev_out=None, quiet=False, models=None):
    sp = SPEC[uid]
    meta = {u[0]: u for u in uni}
    idx = bser.index
    B = bser.reindex(idx).ffill()
    sleeve_cols, sleeve_px, real_from = {}, {}, {}
    for role, s in sp["sleeves"].items():
        px, first = splice(frames, s["chain"], s["accrual"], idx)
        nm = "__" + role.upper()
        sleeve_cols[role] = nm
        sleeve_px[nm] = px
        real_from[role] = first
    chain_all = {tk for s in sp["sleeves"].values() for tk in s["chain"]}
    ysyms = [u[0] for u in uni if u[0] in frames and u[3] != "SLEEVE" and u[0] not in chain_all]
    C = pd.DataFrame({t: frames[t]["Close"] for t in ysyms}).reindex(idx).ffill(limit=5)
    C, fixes = clean_prices(C, 0.5)
    if fixes and not quiet:
        print("   data check: %d impossible one-day price jumps removed, e.g. %s" % (len(fixes), ", ".join("%s %s %+.0f%%" % (t, d, m * 100) for t, d, m in sorted(fixes, key=lambda x: -abs(x[2]))[:8])), flush=True)
    V = pd.DataFrame({t: (frames[t]["Volume"] if "Volume" in frames[t] else pd.Series(0.0, index=idx)) for t in ysyms}).reindex(idx).fillna(0.0)
    for nm, px in sleeve_px.items():
        C[nm] = px
    Cfull = C.ffill().bfill()
    F, R = Q.build_features(C[ysyms], V, B)
    disp = {t: meta[t][1] for t in ysyms}
    name = {t: meta[t][2] for t in ysyms}
    grp = {}
    for t in ysyms:
        g = meta[t][3] if uid == "multi_us" else (sectors or {}).get(meta[t][1])
        grp[t] = g if g and str(g) not in ("", "nan", "None") else None
    for role, nm in sleeve_cols.items():
        disp[nm], name[nm], grp[nm] = sp["sleeves"][role]["disp"], sp["sleeves"][role]["name"], role.capitalize()
    capn = sp["sector_cap"] or sp["cat_cap"]
    sim = Sim(uid, sp, C, Cfull, B, sleeve_cols, sleeve_px, grp, disp, name, capn)
    sim.signals()
    last = idx[-1]
    me_now = Q.is_period_end(last, 3)
    RB = [p for p in Q.month_ends(idx, me_now, 3) if p >= 300]
    if len(RB) < 8:
        raise SystemExit("not enough history to back-test %s" % uid)
    if not quiet:
        print("%s: %d securities + 3 sleeves, %d quarter-ends" % (uid, len(ysyms), len(RB)), flush=True)
    cx = Q.Ctx()
    cx.C, cx.P, cx.col, cx.disp = C, Cfull.values, sim.col, disp
    out_models, events = [], []
    prev_models = {x["id"]: x for x in (prev_out or {}).get("models", [])}
    axis_all = None
    n = len(idx)
    shared = {}
    for m in MODELS:
        if uid not in m["uni"] or (models is not None and m["id"] not in models):
            continue
        mid = m["id"]
        lc = mid.endswith("_lc")
        kind = mid[:-3] if lc else mid
        RBm = [p for p in RB if idx[p].month in (6, 12)] if lc else RB
        try:
            select, rk, preds = build_selectors(sim, uid, kind, RB, dict(V=V, F=F), None, lc, shared)
            ok_rb = [s for s in RB if s in preds]
            if not ok_rb:
                print("   %s: not enough history to train the ranker - skipped" % kind, flush=True)
                continue
            s0 = ok_rb[0]
            res = run_sim(sim, kind, select, RBm, s0, lc)
        except Exception as e:
            import traceback
            print("   model %s skipped: %s %s" % (kind, type(e).__name__, str(e)[:200]), flush=True)
            traceback.print_exc()
            continue
        mj = res.get("maxjump")
        if mj and mj[0] and abs(mj[1]) > 0.12:
            print("   WARNING %s: biggest one-day move %+.1f%% on %s, driven by %s" % (mid, mj[1] * 100, mj[0], mj[2]), flush=True)
        eqs = pd.Series(res["eq"], index=idx).dropna()
        if len(eqs) < 250:
            continue
        s_start = eqs.index[0]
        b = B.loc[s_start:]
        eqn = eqs / eqs.iloc[0] * 100
        bn = (b / b.iloc[0] * 100).reindex(eqn.index)
        st = Q.perf_stats(eqn, bn, sp["rf"])
        ts = Q.trade_stats(res, cx, n - 1, st["years"])
        ddser = eqn / eqn.cummax() - 1
        axis = list(range(n - 1, idx.get_loc(s_start) - 1, -5))[::-1]
        if axis_all is None or axis[0] < axis_all[0]:
            axis_all = axis
        # holdings today
        cur = res["cur"]
        hold = []
        for t, wt in sorted(cur.items(), key=lambda x: -x[1]):
            j = sim.col[t]
            e0 = res["open"].get(t)
            hold.append(dict(s=disp[t], n=name[t], g=grp.get(t), w=round(wt * 100, 2), px=round(float(Cfull.values[n - 1, j]), 2),
                             since=str(idx[e0[0]].date()) if e0 else None, ret=round(float(Cfull.values[n - 1, j] / e0[1] - 1) * 100, 1) if e0 else None))
        # preview: rebalance on the latest bar
        changes = []
        try:
            groups_p, _ = select(n - 1, dict(res["held"]))
            Ep, Gp, Dp, Cp, _, _ = sim.alloc(kind, n - 1, float(ddser.iloc[-1]) if len(ddser) else 0.0)
            capn_ = {"ms_corsat": (0.05, 0.045, 0.05), "ms_cat": (sp["maxw"],)}[kind]
            pw = {}
            bud = min(Ep / 100.0, LC_STOCK_BUDGET) if lc else Ep / 100.0
            for g, cp in zip(groups_p, capn_):
                for k, v in capfill(g["rel"], bud * g["share"], cp).items():
                    pw[k] = v
            if lc:
                pw[sleeve_cols["index"]] = max(0.0, Ep / 100.0 - sum(pw.values()))
            pw[sleeve_cols["gold"]], pw[sleeve_cols["debt"]] = Gp / 100.0, Dp / 100.0
            pw[sleeve_cols["cash"]] = max(0.0, 1 - sum(v for k, v in pw.items() if k != sleeve_cols["cash"]))
            if lc:   # low-churn versions only rotate in June / December: show today's picks only on those dates, otherwise no stock swaps
                pass
            for t in sorted(set(cur) | set(pw), key=lambda t: -(pw.get(t, 0) - cur.get(t, 0))):
                a, c_ = cur.get(t, 0.0), pw.get(t, 0.0)
                if abs(c_ - a) < max(Q.MIN_TRADE, MIN_DUST) and a > 0 and c_ > 0:
                    continue
                if abs(c_ - a) < 1e-9:
                    continue
                act = "ENTER" if a < 1e-6 else ("EXIT" if c_ < 1e-6 else ("ADD" if c_ > a else "TRIM"))
                changes.append([disp[t], name[t], act, round(a * 100, 2), round(c_ * 100, 2)])
        except Exception as e:
            print("   preview skipped:", type(e).__name__, str(e)[:100], flush=True)
        done = [p for p in RB if p + 1 <= n - 1 and p >= idx.get_loc(s_start) - 1]
        lastrb = str(idx[max(done) + 1].date()) if done else None
        pm = prev_models.get(mid)
        if pm and pm.get("last_rebal") and lastrb and pm["last_rebal"] != lastrb:
            old = {h["s"]: h["w"] for h in pm.get("holdings", [])}
            new = {h["s"]: h["w"] for h in hold}
            events.append(dict(rebal=lastrb, model=mid, name=m["name"], enter=sorted(set(new) - set(old)), exit=sorted(set(old) - set(new)),
                               adj=sorted(s_ for s_ in set(new) & set(old) if abs(new[s_] - old[s_]) >= 1)))
        sel = idx[axis]
        w_ = res["wcls"]
        wc = w_[~np.isnan(w_).any(axis=1)]
        bd = BANDS[kind]
        tt = res["turn_rot"] + res["turn_reg"]
        extra = dict(kind="multi", regime=res["reg_now"], now=[round(float(x) * 100, 1) for x in w_[n - 1]],
                     avg=[round(float(x) * 100, 1) for x in wc.mean(axis=0)],
                     lo=[round(float(x) * 100, 1) for x in wc.min(axis=0)], hi=[round(float(x) * 100, 1) for x in wc.max(axis=0)],
                     bands=[list(bd["eq"]), list(bd["gold"]), list(bd["debt"]), list(bd["cash"])], labels=["Equity", "Gold", "Debt", "Cash"],
                     turn_split=dict(rotation=round(res["turn_rot"] / tt * 100) if tt > 0 else None, regime=round(res["turn_reg"] / tt * 100) if tt > 0 else None))
        mm = dict(id=mid, name=m["name"], level=m["level"], desc=m["desc"], rules=m["rules"], uni=list(m["uni"]), ml=True,
                  start=str(s_start.date()), i0=0, eq=None, dd=None, stats=dict(st, **ts), holdings=hold, cash=round(float(w_[n - 1][3]) * 100, 1),
                  last_rebal=lastrb, changes=changes, tx=res["tx"], invested=len(hold), extra=extra, _w=w_, _eqn=eqn, _dd=ddser, _s0=s_start)
        mm["yearly"] = mm["stats"].pop("yearly")
        ic = rk.ic
        mm["mlinfo"] = dict(engine=rk.engine, ic=round(float(np.mean(ic)), 3) if ic else None,
                            icir=round(float(np.mean(ic) / np.std(ic)), 2) if len(ic) > 2 and np.std(ic) > 0 else None,
                            hit=round(float(np.mean([x > 0 for x in ic])) * 100) if ic else None, imp=rk.imp, months=len(ic))
        out_models.append(mm)
        if not quiet:
            print("   %-40s start %s  CAGR %6.1f%%  maxDD %6.1f%%  Sharpe %s  trades %d  IC %s" % (m["name"][:40], mm["start"], st["cagr"], st["maxdd"], st["sharpe"], ts["trades"], mm["mlinfo"]["ic"]), flush=True)
    if not out_models:
        raise SystemExit("no multi-asset model could be back-tested for %s" % uid)
    # common date axis (earliest start), every model aligned on it
    first_s = min(m["_s0"] for m in out_models)
    axis = list(range(n - 1, idx.get_loc(first_s) - 1, -5))[::-1]
    sel = idx[axis]
    for mm in out_models:
        eqn, ddser = mm.pop("_eqn"), mm.pop("_dd")
        mm.pop("_s0")
        i0 = next(i for i, p in enumerate(axis) if idx[p] >= eqn.index[0])
        sel_m = idx[axis[i0:]]
        mm["i0"] = i0
        mm["eq"] = [None if not np.isfinite(x) else round(float(x), 2) for x in eqn.reindex(sel_m).values]
        mm["dd"] = [None if not np.isfinite(x) else round(float(x * 100), 2) for x in ddser.reindex(sel_m).values]
        w_ = mm.pop("_w")
        mm["alloc"] = [[None if not np.isfinite(x) else round(float(x) * 100, 1) for x in w_[p]] for p in axis[i0:]]
    bm_axis = [round(float(B.iloc[p] / B.iloc[axis[0]] * 100), 2) for p in axis]
    nxt = last + (pd.offsets.BQuarterEnd(0, startingMonth=3) if not me_now else pd.offsets.BQuarterEnd(1, startingMonth=3))
    sl_note = []
    for role, s in sp["sleeves"].items():
        f = real_from[role]
        sl_note.append("%s (%s): real prices from %s%s" % (s["disp"], role, str(f.date()) if f is not None else "not found",
                                                           "; before that it is assumed to earn a flat %.1f%% a year" % (s["accrual"] * 100) if s["accrual"] else "; before that it is assumed flat"))
    out = dict(
        updated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), asof=str(last.date()), id=uid, label=sp["label"], currency=sp["currency"],
        capital=sp["capital"], N=sp["N"], maxw=sp["maxw"], cost=sp["cost"], cash_rate=sp["rf"], universe=len(ysyms), eligible=len(ysyms),
        freq="Q", month_end_now=bool(me_now), next_rebal=str(nxt.date()), dates=[str(idx[p].date()) for p in axis], bench=bm_axis, bench_start=str(idx[axis[0]].date()),
        multi=True, assumptions=[
            "Stocks rotate at each quarter-end (Mar, Jun, Sep, Dec) on the t-1 close and trade at the next close; the asset mix is checked every day and trades only when the regime / allocation changes.",
            "Costs per side: %.2f%% of the traded value (%.0f bps round trip); gold, debt and cash ETFs pay the same." % (sp["cost"] * 100, sp["cost"] * 2e4),
            "Portfolio drawdown (the circuit breaker) is measured from the portfolio's own 1-year high, so a fall of 8% moves it to the equity floor and the floor is lifted as the high rolls off or the portfolio recovers.",
        ] + sl_note + [
            "Cash earns %.1f%% a year when the cash ETF has no history yet." % (sp["rf"] * 100),
            "Taxes are not deducted.",
            "Universe = today's list, so past results are flattered by survivorship bias (point-in-time constituents are not available from Yahoo).",
            "Price factors only for the ML models; the earliest start date is set by the history the ranker needs (about 3 years of training).",
        ],
        models=out_models, events=events)
    return out
