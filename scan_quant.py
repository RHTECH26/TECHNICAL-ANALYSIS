#!/usr/bin/env python3
"""
QUANT PORTFOLIO builder  ->  data/quant_<universe>.json   (+ data/quant_log_<universe>.json = change log)

Universes : stocks (Indian stocks, 20-stock portfolio) | india_etf (15 ETFs) | global_etf (15 ETFs) | multi_in / multi_us (multi-asset, see quant_multi.py)
Usage     : python scan_quant.py stocks        or   python scan_quant.py india_etf global_etf

What it does (follows the "Quant Portfolio Construction Guide"):
  1. downloads daily prices (same helpers as the other scanners), keeps only liquid names each month
  2. builds factor signals at every month-end (momentum, low volatility, trend, 52-week-high, residual momentum, reversal ...)
  3. runs many quant models, from easy to advanced, plus 3 machine-learning models (walk-forward Elastic Net / LightGBM / 70-30 blend)
  4. back-tests each model month by month WITH transaction costs, writes every transaction, performance statistics
     (CAGR, drawdown, Sharpe, win ratio, number of trades ...), the portfolio held today and the changes the model wants to make
  5. keeps a change log so the page can tell you when a model's portfolio changed

HONEST LIMITS (also shown on the page):
  * price based factors only. Value / Quality need point-in-time fundamentals (what was known on each date) which Yahoo does not give,
    so they are NOT back-tested (they would look-ahead).
  * the stock universe is today's list -> survivorship bias flatters stock back-tests (stocks that were dropped / delisted are missing).
  * costs are assumptions (see 'assumptions' in the file). Past results are not a promise.
"""
import json
import math
import os
import sys
import warnings
from datetime import datetime, timezone

warnings.filterwarnings("ignore")
os.environ.setdefault("GMP_DOWNLOAD_FROM", os.environ.get("QUANT_FROM", "2015-01-01"))

import numpy as np
import pandas as pd

OUT_DIR = os.environ.get("QUANT_OUT_DIR", "data")
ANN = 252

CFG = {
    "stocks": dict(N=20, maxw=0.10, cost=0.0020, cash=0.05, min_tv=5e7, sector_cap=0.30, cat_cap=None, currency="INR", capital=1000000, tvol=0.18, label="Indian Stocks"),
    "india_etf": dict(N=15, maxw=0.15, cost=0.0010, cash=0.05, min_tv=2.5e6, sector_cap=None, cat_cap=0.40, currency="INR", capital=1000000, tvol=0.15, label="Indian ETFs"),
    "global_etf": dict(N=15, maxw=0.15, cost=0.0010, cash=0.04, min_tv=2e6, sector_cap=None, cat_cap=0.40, currency="USD", capital=100000, tvol=0.15, label="Global ETFs"),
}
BUFFER = 1.5        # a holding is kept while it still ranks inside the top 1.5 x N  (cuts turnover)
MIN_TRADE = 0.01    # rebalance band: adjustments smaller than 1% of the portfolio are skipped
ALL = ("stocks", "india_etf", "global_etf")      # (multi_in / multi_us live in quant_multi.py)
ETF = ("india_etf", "global_etf")

# id, name, level, universes, scorer, weighting, flags, short description, rules
MODELS = [
    dict(id="mom", name="Momentum (12-1 month)", level="Easy", uni=ALL, score="mom", w="eq",
         desc="Buys the 20 (15) strongest performers of the last 12 months, skipping the latest month. Equal weight.",
         rules=["Rank by 12-month return excluding the last month", "Hold the top N, equal weight", "Rebalance monthly"]),
    dict(id="lowvol", name="Low Volatility", level="Easy", uni=ALL, score="lowvol", w="eq",
         desc="Holds the calmest names (lowest 12-month volatility). Smoother ride, usually lower return in bull markets.",
         rules=["Rank by 12-month realised volatility, lowest first", "Hold the top N, equal weight", "Rebalance monthly"]),
    dict(id="hi52", name="52-Week-High Proximity", level="Easy", uni=ALL, score="hi52", w="eq",
         desc="Holds names trading closest to their 52-week high (George-Hwang effect).",
         rules=["Rank by price / 52-week high", "Hold the top N, equal weight"]),
    dict(id="riskadj", name="Risk-Adjusted Momentum", level="Easy", uni=ALL, score="riskadj", w="eq",
         desc="12-1 month return divided by volatility - rewards smooth trends, not just big jumps.",
         rules=["Score = 12-1 month return / 12-month volatility", "Hold the top N, equal weight"]),
    dict(id="trend", name="Trend-Filtered Momentum", level="Easy", uni=ALL, score="mom", w="eq", pre="d200", slotcash=True,
         desc="Momentum, but a name must also be above its 200-day average. Empty slots stay in cash.",
         rules=["Candidates: price above 200-day average", "Rank by 12-1 month return, take the top N", "Each slot = 1/N; slots with no candidate stay in cash"]),
    dict(id="multifactor", name="Multi-Factor Composite", level="Intermediate", uni=ALL, score="comp", w="invvol",
         desc="Z-score blend of momentum (12-1 and 6-1), low volatility, trend and 52-week-high. Inverse-volatility weights with caps.",
         rules=["5 signals winsorised and z-scored", "Composite = equal-weight average", "Top N, inverse-volatility weights, max weight cap", "Sector cap (stocks) / category cap (ETFs)"]),
    dict(id="regime", name="Multi-Factor + Market Regime", level="Intermediate", uni=ALL, score="comp", w="invvol", regime=True,
         desc="Multi-factor portfolio that moves 100% to cash while the benchmark is below its 200-day average.",
         rules=["Same as Multi-Factor", "If benchmark < 200-day average: all cash until it recovers"]),
    dict(id="resmom", name="Residual Momentum", level="Intermediate", uni=("stocks",), score="resmom", w="invvol",
         desc="Momentum after removing market beta - picks stock-specific winners. Stocks only (ETFs are mostly beta).",
         rules=["Score = 12-1 return minus beta x benchmark 12-1 return", "Top N, inverse-volatility weights"]),
    dict(id="momrev", name="Momentum + Short-Term Reversal", level="Intermediate", uni=("stocks",), score="momrev", w="invvol",
         desc="Momentum, nudged toward names that dipped in the last month (buy strength on a pullback). Stocks only.",
         rules=["Score = z(12-1 momentum) + 0.5 x z(-1 month return)", "Top N, inverse-volatility weights"]),
    dict(id="rp", name="Risk Parity (Equal Risk)", level="Intermediate", uni=ALL, score="comp", w="erc",
         desc="Same picks as Multi-Factor but every holding contributes the same amount of risk.",
         rules=["Top N by composite score", "Weights from equal-risk-contribution on a 1-year covariance matrix", "Max weight cap"]),
    dict(id="gtaa", name="Trend Rotation (10-month average)", level="Easy", uni=ETF, score="mom", w="eq", pre="d210", slotcash=True,
         desc="ETF-only. Holds the strongest ETFs that are above their 10-month average; slots without a candidate stay in cash.",
         rules=["Candidates: price above 10-month (210-day) average", "Rank by 12-1 month return, top N", "Empty slots in cash (Faber-style tactical allocation)"]),
    dict(id="catrot", name="Category Rotation (max 2 per category)", level="Intermediate", uni=ETF, score="mom3", w="eq", per_grp=2,
         desc="ETF-only. Strongest momentum ETFs but never more than 2 from the same category - forces diversification.",
         rules=["Rank by average of 3, 6 and 12 month momentum", "Max 2 ETFs per category", "Top N, equal weight"]),
    dict(id="dualmom", name="Dual Momentum", level="Intermediate", uni=ETF, score="mom", w="eq", pre="absmom", slotcash=True, regime=True,
         desc="ETF-only. Relative momentum (pick the best) plus absolute momentum (only if positive) plus a market filter (Antonacci style).",
         rules=["Candidates: positive 12-1 month return", "Rank by momentum, top N", "All cash if the benchmark is below its 200-day average"]),
    dict(id="minvar", name="Minimum Variance", level="Advanced", uni=ALL, score="comp", w="minvar",
         desc="Takes the top names by composite score and solves for the lowest-risk long-only mix (covariance shrinkage, weight caps).",
         rules=["Pool = top N by composite", "Optimiser: minimise portfolio variance, long-only, 1% floor, max weight cap", "Covariance: 1 year daily, 20% shrinkage"]),
    dict(id="hrp", name="Hierarchical Risk Parity", level="Advanced", uni=ALL, score="comp", w="hrp",
         desc="Lopez de Prado's HRP: clusters similar names, then splits risk between clusters. No matrix inversion, stable.",
         rules=["Pool = top N by composite", "Correlation clustering + recursive bisection", "Max weight cap"]),
    dict(id="voltarget", name="Volatility-Targeted Multi-Factor", level="Advanced", uni=ALL, score="comp", w="invvol", voltarget=True,
         desc="Multi-factor portfolio that is scaled down toward cash when its own estimated risk is above the target.",
         rules=["Multi-factor picks, inverse-volatility weights", "Exposure = min(100%, target volatility / estimated portfolio volatility)", "Rest in cash"]),
    dict(id="ml_enet", name="ML: Elastic Net Ranker", level="Machine Learning", uni=ALL, score="ml_enet", w="invvol", ml=True,
         desc="Regularised linear model trained walk-forward (rolling 60 months) to predict next-month cross-sectional rank.",
         rules=["11 price features, rank-normalised each month", "Target: next-month cross-sectional rank", "Walk-forward: train on the past 36-60 months, 1-month embargo, refit quarterly", "Top N by predicted rank, inverse-volatility weights"]),
    dict(id="ml_lgbm", name="ML: LightGBM Ranker", level="Machine Learning", uni=ALL, score="ml_lgbm", w="invvol", ml=True,
         desc="Gradient-boosted trees (LightGBM) trained walk-forward - captures non-linear effects between the factors.",
         rules=["Same features and walk-forward set-up as Elastic Net", "150 shallow trees, strong regularisation, early-stopping style settings", "Top N by predicted rank, inverse-volatility weights"]),
    dict(id="ml_blend", name="ML Blend (70% factors / 30% ML)", level="Machine Learning", uni=ALL, score="ml_blend", w="invvol", ml=True,
         desc="The guide's recommended ensemble: 70% multi-factor score + 30% LightGBM score. Usually steadier than pure ML.",
         rules=["Score = 0.7 x multi-factor z-score + 0.3 x LightGBM z-score", "Top N, inverse-volatility weights"]),
]
FEATS = ["m1", "m3", "m6_1", "m12_1", "vol3", "vol12", "beta", "dd", "d200", "rv", "vchg"]
CFEATS = ["m1", "m3", "m12_1", "vol3", "vol12", "dd", "d200", "rsi14", "z20", "m36_12", "lo52", "volspike"]   # what the contrarian ML models look at
CU = ("stocks", "global_etf")
CMODELS = [
    dict(id="c_strev", name="Short-Term Reversal (1-month losers)", level="Contrarian", uni=CU, score="strev", w="invvol",
         desc="Buys last month's biggest losers. Short-term over-reaction tends to snap back over the next few weeks (Jegadeesh 1990).",
         rules=["Rank by last 1-month return, worst first", "Hold the top N, inverse-volatility weights", "Rebalance monthly"]),
    dict(id="c_pullback", name="Pullback in an Uptrend", level="Contrarian", uni=CU, score="strev", w="invvol", pre="uptrend",
         desc="Contrarian only inside winners: names with a positive 12-month return and above their 200-day average that fell the most last month.",
         rules=["Candidates: 12-1 month return > 0 and price above 200-day average", "Rank by last 1-month return, worst first", "Top N, inverse-volatility weights"]),
    dict(id="c_rsi", name="Oversold RSI(14) in an Uptrend", level="Contrarian", uni=CU, score="rsi", w="invvol", pre="uptrend",
         desc="Buys the most oversold names (lowest 14-day RSI) but only while the longer trend is still up - dip buying, not falling knives.",
         rules=["Candidates: positive 12-1 month return, price above 200-day average", "Rank by RSI(14), lowest first", "Top N, inverse-volatility weights"]),
    dict(id="c_boll", name="Bollinger Dip (20-day z-score)", level="Contrarian", uni=CU, score="boll", w="invvol", pre="m12pos",
         desc="Buys names furthest below their 20-day average in standard-deviation terms (mean reversion), restricted to positive 12-month performers.",
         rules=["z = (price - 20-day average) / 20-day std-dev", "Candidates: 12-1 month return > 0", "Rank by z, lowest first; top N, inverse-volatility weights"]),
    dict(id="c_deep", name="Deep Drawdown Rebound", level="Contrarian", uni=CU, score="deep", w="invvol", pre="bounce",
         desc="Buys names far below their 52-week high that have already lifted at least 10% off the 52-week low (a bounce has started).",
         rules=["Candidates: price at least 10% above its 52-week low", "Rank by drawdown from the 52-week high, deepest first", "Top N, inverse-volatility weights"]),
    dict(id="c_ltrev", name="Long-Term Loser Reversal (3-year)", level="Contrarian", uni=CU, score="ltrev", w="invvol", pre="notcrash",
         desc="De Bondt-Thaler: the worst performers of the last 3 years (skipping the latest year) tend to mean-revert. Names still in a crash are skipped.",
         rules=["Score = return from 36 to 12 months ago, worst first", "Skip names down more than 35% in the last 12 months", "Top N, inverse-volatility weights"]),
    dict(id="c_capit", name="Volume Capitulation", level="Contrarian", uni=CU, score="capit", w="invvol",
         desc="Looks for selling climaxes: a fall in price on unusually heavy traded value over the last week, which often marks an exhaustion low.",
         rules=["Score = z(5-day traded value vs 60-day) + z(-1 month return)", "Top N, inverse-volatility weights"]),
    dict(id="c_blend", name="Contrarian Composite", level="Contrarian", uni=CU, score="cblend", w="invvol", pre="notcrash",
         desc="Z-score blend of four contrarian signals: last-month loss, low RSI, low Bollinger z-score and depth of the 52-week drawdown.",
         rules=["Composite = average of z(-1m return), z(-RSI14), z(-20-day z-score), z(-52-week-high proximity)", "Skip names down more than 35% in 12 months", "Top N, inverse-volatility weights"]),
    dict(id="c_blend_reg", name="Contrarian Composite + Market Filter", level="Contrarian", uni=CU, score="cblend", w="invvol", pre="notcrash", regime=True,
         desc="The composite, but fully in cash while the benchmark is below its 200-day average - avoids buying dips in a bear market.",
         rules=["Same as Contrarian Composite", "If benchmark < 200-day average: all cash until it recovers"]),
    dict(id="c_ltrev_lc", name="Long-Term Loser Reversal · Low-Churn (Nifty 200, 6-month)", level="Contrarian", uni=CU, score="ltrev", w="invvol", pre="notcrash", months=(6, 12), members="nifty200", buffer=2.0,
         desc="The 3-year loser reversal built for very low churn: stocks are limited to the Nifty 200, rebalanced only every 6 months (end of June and December) and a holding is kept until it falls out of the top 2 x N. Global ETFs: same rules on the full ETF list.",
         rules=["Universe: Nifty 200 members (stocks); all liquid ETFs (global ETFs)", "Score = return from 36 to 12 months ago, worst first; skip names down more than 35% in the last 12 months", "Rebalance only at the end of June and December", "A holding stays while it ranks inside the top 2 x N; inverse-volatility weights"]),
    dict(id="c_ml_enet", name="ML: Contrarian Elastic Net Ranker", level="Contrarian", uni=CU, score="ml_enet", w="invvol", ml=True, mlset="c",
         desc="Linear model trained walk-forward on oversold / reversal features (RSI, 20-day z-score, 1-month and 3-year returns, drawdown, volume spike) to predict next-month rank.",
         rules=["12 reversal-style features, rank-normalised each month", "Target: next-month cross-sectional rank", "Walk-forward: train on the past 36-60 months, 1-month embargo, refit quarterly", "Top N by predicted rank, inverse-volatility weights"]),
    dict(id="c_ml_lgbm", name="ML: Contrarian LightGBM Ranker", level="Contrarian", uni=CU, score="ml_lgbm", w="invvol", ml=True, mlset="c",
         desc="Gradient-boosted trees on the same reversal features - learns when a dip is worth buying and when it is a falling knife.",
         rules=["Same features and walk-forward set-up as the Elastic Net", "150 shallow trees, strong regularisation", "Top N by predicted rank, inverse-volatility weights"]),
    dict(id="c_ml_blend", name="ML Blend (50% contrarian composite / 50% ML)", level="Contrarian", uni=CU, score="c_ml_blend", w="invvol", ml=True, mlset="c", pre="notcrash",
         desc="Half the rules-based contrarian composite, half the contrarian LightGBM score. The rules anchor the ML so it does not chase noise.",
         rules=["Score = 0.5 x contrarian composite z-score + 0.5 x LightGBM z-score", "Skip names down more than 35% in 12 months", "Top N, inverse-volatility weights"]),
]
MODELS += CMODELS


# ------------------------------------------------------------------ small helpers
def zs(s):
    s = s.astype(float)
    if s.notna().sum() < 3:
        return s * 0
    lo, hi = s.quantile([0.025, 0.975])
    s = s.clip(lo, hi)
    sd = s.std()
    return (s - s.mean()) / sd if sd and sd > 0 else s * 0


def cap_weights(w, maxw):
    """cap each weight, redistribute the excess pro-rata; if impossible the rest is cash"""
    w = {k: v for k, v in w.items() if v > 0}
    for _ in range(60):
        over = [k for k, v in w.items() if v > maxw + 1e-12]
        if not over:
            break
        excess = sum(w[k] - maxw for k in over)
        for k in over:
            w[k] = maxw
        free = [k for k in w if w[k] < maxw - 1e-12]
        tot = sum(w[k] for k in free)
        if not free or tot <= 0:
            break
        for k in free:
            w[k] += excess * w[k] / tot
    return w


def cov_of(R, shrink=0.2):
    S = R.fillna(0).cov().values * ANN
    return (1 - shrink) * S + shrink * np.diag(np.diag(S))


def w_invvol(names, vol, maxw):
    v = np.array([max(float(vol.get(t, np.nan)), 1e-4) if np.isfinite(vol.get(t, np.nan)) else 0.3 for t in names])
    w = (1 / v) / (1 / v).sum()
    return cap_weights(dict(zip(names, w)), maxw)


def w_erc(names, R, maxw):
    S = cov_of(R[names])
    n = len(names)
    w = np.ones(n) / n
    for _ in range(300):
        rc = w * (S @ w)
        w = w * np.sqrt(rc.mean() / np.maximum(rc, 1e-12))
        w = w / w.sum()
    return cap_weights(dict(zip(names, w)), maxw)


def w_minvar(names, R, maxw):
    from scipy.optimize import minimize
    n = len(names)
    S = cov_of(R[names])
    lo, hi = min(0.01, 1.0 / n), max(maxw, 1.0 / n)
    x0 = np.ones(n) / n
    res = minimize(lambda w: w @ S @ w, x0, jac=lambda w: 2 * S @ w, method="SLSQP", bounds=[(lo, hi)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"maxiter": 200, "ftol": 1e-10})
    w = res.x if res.success else x0
    return dict(zip(names, np.maximum(w, 0) / np.maximum(w, 0).sum()))


def w_hrp(names, R, maxw):
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import squareform
    X = R[names].fillna(0)
    S = pd.DataFrame(cov_of(X), index=names, columns=names)
    sd = np.sqrt(np.diag(S.values))
    corr = S.values / np.outer(sd, sd)
    corr = np.clip(corr, -1, 1)
    dist = np.sqrt(np.clip((1 - corr) / 2, 0, 1))
    np.fill_diagonal(dist, 0)
    order = list(leaves_list(linkage(squareform(dist, checks=False), "single")))
    items = [order]
    w = pd.Series(1.0, index=range(len(names)))
    Sv = S.values

    def cvar(idx):
        sub = Sv[np.ix_(idx, idx)]
        iv = 1 / np.diag(sub)
        iv = iv / iv.sum()
        return float(iv @ sub @ iv)
    while items:
        items = [i[j:k] for i in items for j, k in ((0, len(i) // 2), (len(i) // 2, len(i))) if len(i) > 1]
        for i in range(0, len(items), 2):
            if i + 1 >= len(items):
                break
            a, b = items[i], items[i + 1]
            va, vb = cvar(a), cvar(b)
            al = 1 - va / (va + vb)
            w[a] *= al
            w[b] *= 1 - al
    out = dict(zip(names, w.values / w.values.sum()))
    return cap_weights(out, maxw)


# ------------------------------------------------------------------ features
def build_features(C, V, B, extra=False):
    r = C.pct_change(fill_method=None)
    F = {}
    F["m1"] = C / C.shift(21) - 1
    F["m3"] = C / C.shift(63) - 1
    F["m6_1"] = C.shift(21) / C.shift(126) - 1
    F["m12_1"] = C.shift(21) / C.shift(252) - 1
    F["vol3"] = r.rolling(63, min_periods=50).std() * math.sqrt(ANN)
    F["vol12"] = r.rolling(252, min_periods=200).std() * math.sqrt(ANN)
    rb = B.pct_change()
    cov = r.rolling(252, min_periods=200).cov(rb)
    var = rb.rolling(252, min_periods=200).var()
    F["beta"] = cov.div(var, axis=0)
    F["dd"] = C / C.rolling(252, min_periods=200).max() - 1
    F["d200"] = C / C.rolling(200, min_periods=150).mean() - 1
    F["d210"] = C / C.rolling(210, min_periods=160).mean() - 1
    F["rv"] = F["m12_1"] / F["vol12"]
    tv = C * V
    F["tv"] = tv.rolling(60, min_periods=40).median()
    F["vchg"] = tv.rolling(21, min_periods=10).mean() / tv.rolling(126, min_periods=60).mean() - 1
    bm = (B.shift(21) / B.shift(252) - 1)
    F["resm"] = F["m12_1"] - F["beta"].mul(bm, axis=0)
    if extra:                                                       # contrarian signals
        d = C.diff()
        up = d.clip(lower=0).rolling(14, min_periods=10).mean()
        dn = (-d.clip(upper=0)).rolling(14, min_periods=10).mean()
        F["rsi14"] = 100 - 100 / (1 + up / dn.where(dn > 0))
        F["rsi14"] = F["rsi14"].where(dn > 0, 100.0).where(up.notna())
        sd20 = C.rolling(20, min_periods=15).std()
        F["z20"] = (C - C.rolling(20, min_periods=15).mean()) / sd20.where(sd20 > 0)
        F["m36_12"] = C.shift(252) / C.shift(756) - 1               # 3-year losers, skipping the latest year
        F["lo52"] = C / C.rolling(252, min_periods=200).min() - 1   # distance above the 52-week low
        F["volspike"] = tv.rolling(5, min_periods=3).mean() / tv.rolling(60, min_periods=40).mean() - 1
    return F, r


def frame_at(F, pos, min_tv):
    f = pd.DataFrame({k: F[k].iloc[pos] for k in F})
    f = f[f["m12_1"].notna() & f["vol12"].notna() & f["m6_1"].notna()]
    f = f[f["tv"].fillna(0) >= min_tv]
    return f


def rank_norm(df):
    return df.rank(pct=True) - 0.5


# ------------------------------------------------------------------ machine learning
def ml_scores(F, EXT, RB, C, cfg, frames, step=1, feats=None):
    """walk-forward ML scores for every position in EXT. returns {pos: (enet Series, lgbm Series)}, info"""
    from sklearn.linear_model import ElasticNet
    try:
        import lightgbm as lgb
    except Exception:
        lgb = None
    from sklearn.ensemble import HistGradientBoostingRegressor
    feats = feats or FEATS
    out, info = {}, dict(engine="lightgbm" if lgb else "sklearn-hist-gbm", ic=[], imp={})
    P = C.values
    rows = {}
    for k, pos in enumerate(RB):
        f = frames[pos]
        X = rank_norm(f[feats]).fillna(0)
        y = None
        if k + 1 < len(RB):
            nxt = RB[k + 1]
            fw = pd.Series(P[nxt] / P[pos] - 1, index=C.columns).reindex(f.index)
            y = fw.rank(pct=True) - 0.5
            y = y[fw.notna()]
        rows[k] = (X, y, fw if k + 1 < len(RB) else None)
    model_e = model_g = None
    last_fit = -99
    # window sizes are counted in rebalance periods: 36-60 months of history, refit about every 3 months
    MINT, MAXT, EMB, EVERY = 36 // step, 60 // step, 1, max(1, 3 // step)
    for ei, pos in enumerate(EXT):
        k_now = max(i for i, p in enumerate(RB) if p <= pos)
        kmax = k_now - 1 - EMB           # last label month allowed in training
        if kmax - 0 + 1 < MINT:
            continue
        ks = list(range(max(0, kmax - MAXT + 1), kmax + 1))
        if model_e is None or (k_now - last_fit) >= EVERY:
            Xs = pd.concat([rows[i][0].loc[rows[i][1].index] for i in ks if rows[i][1] is not None and len(rows[i][1])])
            ys = pd.concat([rows[i][1] for i in ks if rows[i][1] is not None and len(rows[i][1])])
            model_e = ElasticNet(alpha=0.002, l1_ratio=0.5, max_iter=2000).fit(Xs.values, ys.values)
            if lgb:
                model_g = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=100, subsample=0.8, subsample_freq=1,
                                            colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=2, random_state=7).fit(Xs.values, ys.values)
                info["imp"] = dict(zip(feats, [float(x) for x in model_g.feature_importances_]))
            else:
                model_g = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=5.0, random_state=7).fit(Xs.values, ys.values)
            last_fit = k_now
        f = frames[pos]
        X = rank_norm(f[feats]).fillna(0)
        se = pd.Series(model_e.predict(X.values), index=X.index)
        sg = pd.Series(model_g.predict(X.values), index=X.index)
        out[pos] = (se, sg)
        k_rb = [i for i, p in enumerate(RB) if p == pos]
        if k_rb and rows[k_rb[0]][2] is not None:
            fw = rows[k_rb[0]][2].dropna()
            c = sg.reindex(fw.index).dropna()
            if len(c) > 20:
                info["ic"].append(float(pd.Series(c).corr(fw.reindex(c.index), method="spearman")))
    return out, info


# ------------------------------------------------------------------ model -> target weights
class Ctx:
    pass


def target_weights(m, f, pos, cx, prev, ml):
    """returns (weights dict ticker->weight, scores Series)"""
    cfg = cx.cfg
    N = cfg["N"]
    if m.get("regime") and not cx.regime_ok(pos):
        return {}, None
    sc = m["score"]
    if sc == "mom":
        s = f["m12_1"]
    elif sc == "mom3":
        s = (f["m3"] + f["m6_1"] + f["m12_1"]) / 3
    elif sc == "lowvol":
        s = -f["vol12"]
    elif sc == "hi52":
        s = f["dd"]
    elif sc == "riskadj":
        s = f["rv"]
    elif sc == "resmom":
        s = f["resm"]
    elif sc == "momrev":
        s = zs(f["m12_1"]) + 0.5 * zs(-f["m1"])
    elif sc == "strev":
        s = -f["m1"]
    elif sc == "rsi":
        s = -f["rsi14"]
    elif sc == "boll":
        s = -f["z20"]
    elif sc == "deep":
        s = -f["dd"]
    elif sc == "ltrev":
        s = -f["m36_12"]
    elif sc == "capit":
        s = zs(f["volspike"]) + zs(-f["m1"])
    elif sc in ("cblend", "c_ml_blend"):
        s = (zs(-f["m1"]) + zs(-f["rsi14"]) + zs(-f["z20"]) + zs(-f["dd"])) / 4
        if sc == "c_ml_blend":
            if ml is None or ml[1] is None:
                return None, None
            s = 0.5 * zs(s) + 0.5 * zs(ml[1].reindex(f.index))
    elif sc in ("comp", "ml_blend"):
        s = (zs(f["m12_1"]) + zs(f["m6_1"]) - zs(f["vol12"]) + zs(f["d200"].fillna(0)) + zs(f["dd"])) / 5
        if sc == "ml_blend":
            if ml is None or ml[1] is None:
                return None, None
            g = zs(ml[1].reindex(f.index))
            s = 0.7 * zs(s) + 0.3 * g
    elif sc in ("ml_enet", "ml_lgbm"):
        if ml is None:
            return None, None
        s = (ml[0] if sc == "ml_enet" else ml[1]).reindex(f.index)
    else:
        raise ValueError(sc)
    pre = m.get("pre")
    if pre == "d200":
        s = s[f["d200"] > 0]
    elif pre == "d210":
        s = s[f["d210"] > 0]
    elif pre == "absmom":
        s = s[f["m12_1"] > 0]
    elif pre == "uptrend":
        s = s[(f["m12_1"] > 0) & (f["d200"] > 0)]
    elif pre == "m12pos":
        s = s[f["m12_1"] > 0]
    elif pre == "bounce":
        s = s[f["lo52"] > 0.10]
    elif pre == "notcrash":
        s = s[f["m12_1"] > -0.35]
    s = s.dropna().sort_values(ascending=False)
    if s.empty:
        return {}, s
    order = list(s.index)
    rank = {t: i for i, t in enumerate(order)}
    keep = [t for t in order if t in prev and rank[t] < int(m.get("buffer", BUFFER) * N)]
    per = m.get("per_grp")
    if per is None:
        per = cx.grp_cap
    chosen, cnt = [], {}

    def can(t):
        g = cx.grp.get(t)
        return per is None or g is None or cnt.get(g, 0) < per

    def add(t):
        chosen.append(t)
        g = cx.grp.get(t)
        cnt[g] = cnt.get(g, 0) + 1
    for t in keep:
        if len(chosen) < N and can(t):
            add(t)
    for t in order:
        if len(chosen) >= N:
            break
        if t not in chosen and can(t):
            add(t)
    if not chosen:
        return {}, s
    kind = m["w"]
    maxw = cfg["maxw"]
    R = cx.R.iloc[max(0, pos - 252):pos + 1]
    vol = f["vol12"]
    if kind == "eq":
        w = {t: 1.0 / N for t in chosen} if m.get("slotcash") else {t: 1.0 / len(chosen) for t in chosen}
        w = cap_weights(w, maxw)
    elif kind == "invvol":
        w = w_invvol(chosen, vol, maxw)
    elif kind in ("erc", "minvar", "hrp"):
        if len(chosen) < 3:                      # too few names for an optimiser: simple inverse-volatility weights
            w = w_invvol(chosen, vol, maxw)
        else:
            try:
                w = {"erc": w_erc, "minvar": w_minvar, "hrp": w_hrp}[kind](chosen, R, maxw)
            except Exception as e:               # never let one bad month stop the whole run
                print("   optimiser %s failed at %s (%s) - using inverse-volatility weights" % (kind, cx.C.index[pos].date(), type(e).__name__), flush=True)
                w = w_invvol(chosen, vol, maxw)
    else:
        raise ValueError(kind)
    if m.get("voltarget") and w:
        names = list(w)
        S = cov_of(R[names])
        wv = np.array([w[t] for t in names])
        pv = float(np.sqrt(max(wv @ S @ wv, 1e-12)))
        sc_ = min(1.0, cfg["tvol"] / pv)
        w = {t: v * sc_ for t, v in w.items()}
    return w, s


# ------------------------------------------------------------------ back-test engine
def run_model(m, cx, EXT, RB, FR, MLS):
    P, C = cx.P, cx.C
    cfg = cx.cfg
    cost = cfg["cost"]
    rfd = (1 + cfg["cash"]) ** (1 / ANN) - 1
    n = len(C)
    eq = np.full(n, np.nan)
    E, cur, cash = 100.0, {}, 1.0
    tx, ledger, closed, start_k = [], {}, [], None
    turn = 0.0
    costs = 0.0
    hold_hist = []
    last_k = len(RB) - 1
    for k, pos in enumerate(RB):
        ml = MLS.get(pos) if m.get("ml") else None
        if m.get("ml") and ml is None:
            continue
        if start_k is None:
            start_k = k
        f = FR[pos]
        w, _ = target_weights(m, f, pos, cx, set(cur), ml)
        if w is None:
            continue
        # skip dust trades
        names = set(cur) | set(w)
        w2 = {}
        for t in names:
            a, b = cur.get(t, 0.0), w.get(t, 0.0)
            if abs(b - a) < MIN_TRADE and a > 0 and b > 0:
                b = a
            if b > 1e-9:
                w2[t] = b
        tot = sum(w2.values())
        if tot > 1.0:
            w2 = {t: v / tot for t, v in w2.items()}
        w = w2
        tr = 0.0
        for t in sorted(set(cur) | set(w)):
            a, b = cur.get(t, 0.0), w.get(t, 0.0)
            d = b - a
            if abs(d) < 1e-9:
                continue
            tr += abs(d)
            j = cx.col[t]
            px = float(P[pos, j])
            if a < 1e-6 and b > 0:
                act = "ENTER"
                ledger[t] = (pos, px)
            elif b < 1e-6:
                act = "EXIT"
                xr = None
                if t in ledger:
                    e0 = ledger.pop(t)
                    closed.append((t, e0[0], pos, px / e0[1] - 1))
                    xr = [round((px / e0[1] - 1) * 100, 1), round((pos - e0[0]) / 21.0, 1)]
            else:
                act = "ADD" if d > 0 else "TRIM"
            if act != "EXIT":
                xr = None
            amt = d * E / 100.0 * cfg["capital"]
            tx.append([str(C.index[pos].date()), cx.disp[t], act, round(px, 2), round(a * 100, 2), round(b * 100, 2), round(amt), int(round(abs(amt) / px)) if px else 0, round(cost * abs(d) * E / 100.0 * cfg["capital"], 1)] + (xr if xr else [None, None]))
        c_ = cost * tr
        costs += c_
        turn += tr / 2.0
        E *= (1 - c_)
        cur = w
        cash = 1 - sum(w.values())
        hold_hist.append((pos, dict(w)))
        end = RB[k + 1] if k < last_k else n - 1
        if k == last_k and RB[-1] == n - 1:
            eq[pos] = E
            break
        eq[pos] = E
        names_h = list(cur)
        J = [cx.col[t] for t in names_h]
        hv = np.array([cur[t] for t in names_h]) * E
        cashv = cash * E
        if end > pos:
            seg = P[pos + 1:end + 1][:, J] / P[pos, J]
            seg = np.where(np.isfinite(seg), seg, 1.0)
            rfc = (1 + rfd) ** np.arange(1, end - pos + 1)
            val = seg @ hv + cashv * rfc
            eq[pos + 1:end + 1] = val
            E = float(val[-1])
            cur = {t: float(hv[i] * seg[-1, i] / E) for i, t in enumerate(names_h)}
            cash = 1 - sum(cur.values())
    return dict(eq=eq, tx=tx, closed=closed, open=ledger, cur=cur, turn=turn, costs=costs, start_k=start_k, E=E, hold_hist=hold_hist)


def _me(s):
    try:
        return s.resample("ME").last()
    except Exception:
        return s.resample("M").last()


def perf_stats(e, b, rf):
    """e, b : pandas Series (daily, same index, starting at 100)"""
    out = {}
    if len(e) < 60:
        return out
    r = e.pct_change().dropna()
    rb = b.pct_change().dropna()
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    cg = (e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1 if yrs > 0 else 0
    cb = (b.iloc[-1] / b.iloc[0]) ** (1 / yrs) - 1 if yrs > 0 else 0
    vol = r.std() * math.sqrt(ANN)
    dn = r[r < 0].std() * math.sqrt(ANN)
    dd = e / e.cummax() - 1
    ddb = b / b.cummax() - 1
    trough = dd.idxmin()
    peak = e.loc[:trough].idxmax()
    rec = e.loc[trough:][e.loc[trough:] >= e.loc[peak]]
    mo = _me(e).pct_change().dropna()
    mb = _me(b).pct_change().dropna()
    cov = np.cov(r.reindex(rb.index).fillna(0), rb)[0, 1]
    beta = cov / rb.var() if rb.var() > 0 else None
    alpha = (cg - rf) - beta * (cb - rf) if beta is not None else None
    up = mo[mb.reindex(mo.index) > 0]
    dwn = mo[mb.reindex(mo.index) < 0]
    upc = (up.mean() / mb[mb > 0].mean()) if len(up) and mb[mb > 0].mean() else None
    dnc = (dwn.mean() / mb[mb < 0].mean()) if len(dwn) and mb[mb < 0].mean() else None
    te = (r.reindex(rb.index).fillna(0) - rb).std() * math.sqrt(ANN)
    out.update(
        start=str(e.index[0].date()), end=str(e.index[-1].date()), years=round(yrs, 2), total=round((e.iloc[-1] / e.iloc[0] - 1) * 100, 1),
        cagr=round(cg * 100, 2), bcagr=round(cb * 100, 2), excess=round((cg - cb) * 100, 2), vol=round(vol * 100, 2),
        sharpe=round((r.mean() * ANN - rf) / vol, 2) if vol > 0 else None, sortino=round((r.mean() * ANN - rf) / dn, 2) if dn and dn > 0 else None,
        maxdd=round(dd.min() * 100, 2), maxdd_b=round(ddb.min() * 100, 2), dd_peak=str(peak.date()), dd_trough=str(trough.date()),
        dd_recov=str(rec.index[0].date()) if len(rec) else None, curdd=round(dd.iloc[-1] * 100, 2),
        calmar=round(cg / abs(dd.min()), 2) if dd.min() < 0 else None, beta=round(beta, 2) if beta is not None else None,
        alpha=round(alpha * 100, 2) if alpha is not None else None, upcap=round(upc * 100) if upc else None, dncap=round(dnc * 100) if dnc else None,
        te=round(te * 100, 2), ir=round((cg - cb) / te, 2) if te > 0 else None,
        pos_months=round((mo > 0).mean() * 100) if len(mo) else None, best_m=round(mo.max() * 100, 1) if len(mo) else None,
        worst_m=round(mo.min() * 100, 1) if len(mo) else None, beat_m=round((mo > mb.reindex(mo.index)).mean() * 100) if len(mo) else None,
    )
    yr = {}
    prev, pb = e.iloc[0], b.iloc[0]
    for y in sorted(set(e.index.year)):
        s = e[e.index.year == y]
        sb = b[b.index.year == y]
        yr[str(y)] = [round((s.iloc[-1] / prev - 1) * 100, 1), round((sb.iloc[-1] / pb - 1) * 100, 1)]
        prev, pb = s.iloc[-1], sb.iloc[-1]
    out["yearly"] = yr
    return out


def trade_stats(res, cx, last_pos, years):
    C, P = cx.C, cx.P
    cl = res["closed"]
    rets = [c[3] for c in cl]
    wins = [x for x in rets if x > 0]
    loss = [x for x in rets if x <= 0]
    hold = [(c[2] - c[1]) / 21.0 for c in cl]
    openp = []
    for t, (p0, px0) in res["open"].items():
        j = cx.col[t]
        openp.append(float(P[last_pos, j] / px0 - 1))
    gp, gl = sum(wins), -sum(loss)
    ntx = len(res["tx"])
    return dict(
        trades=sum(1 for x in res["tx"] if x[2] in ("ENTER", "EXIT")), entries=sum(1 for x in res["tx"] if x[2] == "ENTER"),
        exits=sum(1 for x in res["tx"] if x[2] == "EXIT"), adjust=sum(1 for x in res["tx"] if x[2] in ("ADD", "TRIM")), round_trips=len(cl),
        win=round(len(wins) / len(cl) * 100, 1) if cl else None, avg_win=round(np.mean(wins) * 100, 1) if wins else None,
        avg_loss=round(np.mean(loss) * 100, 1) if loss else None, pf=round(gp / gl, 2) if gl > 0 else None,
        best=round(max(rets) * 100, 1) if rets else None, worst=round(min(rets) * 100, 1) if rets else None,
        hold_m=round(float(np.mean(hold)), 1) if hold else None, open_n=len(openp),
        open_win=round(sum(1 for x in openp if x > 0) / len(openp) * 100) if openp else None,
        turnover=round(res["turn"] / years * 100) if years > 0 else None,
        cost_drag=round(res["costs"] / years * 100, 2) if years > 0 else None,
    )


# ------------------------------------------------------------------ universe run
def month_ends(idx, last_ok, step=1):
    """positions of the last bar of each month (step=1) or of each calendar quarter - Mar/Jun/Sep/Dec (step=3)"""
    s = pd.Series(range(len(idx)), index=idx)
    grp = s.groupby([idx.year, idx.month]).last()
    keys = list(grp.index)
    g = grp.values.tolist()
    if not last_ok and len(g) > 1:
        g, keys = g[:-1], keys[:-1]
    if step > 1:
        g = [p for p, k in zip(g, keys) if k[1] % step == 0]
    return g


def is_month_end(last):
    return (last + pd.offsets.BDay(1)).month != last.month


def is_period_end(last, step=1):
    return is_month_end(last) and (step == 1 or last.month % step == 0)


def qtxt(t, step):
    """wording for the quarterly variant"""
    if step == 1:
        return t
    for a, b in (("Rebalance monthly", "Rebalance quarterly"), ("next-month", "next-quarter"), ("rank-normalised each month", "rank-normalised at each rebalance"),
                 ("1-month embargo", "1-quarter embargo"), ("train on the past 36-60 months", "train on the past 3-5 years"), ("each month", "each quarter"), ("every month", "every quarter"), ("monthly", "quarterly")):
        t = t.replace(a, b)
    return t


def run_universe(uid, uni, frames, bser, sectors=None, prev_out=None, quiet=False, models=None, step=1):
    cfg = dict(CFG[uid])
    ysyms = [u[0] for u in uni if u[0] in frames]
    meta = {u[0]: u for u in uni}
    idx = bser.index
    C = pd.DataFrame({t: frames[t]["Close"] for t in ysyms}).reindex(idx).ffill(limit=5)
    V = pd.DataFrame({t: (frames[t]["Volume"] if "Volume" in frames[t] else pd.Series(0.0, index=idx)) for t in ysyms}).reindex(idx).fillna(0.0)
    B = bser.reindex(idx).ffill()
    F, R = build_features(C, V, B, extra=True)
    cx = Ctx()
    cx.cfg, cx.C, cx.R, cx.P = cfg, C, R, C.values
    cx.col = {t: i for i, t in enumerate(C.columns)}
    cx.disp = {t: meta[t][1] for t in ysyms}
    grp = {}
    for t in ysyms:
        g = meta[t][3] if uid in ETF else (sectors or {}).get(meta[t][1])
        grp[t] = g if g and str(g) not in ("", "nan", "None") else None
    cx.grp = grp
    N = cfg["N"]
    cx.grp_cap = int(math.ceil((cfg["sector_cap"] or cfg["cat_cap"] or 1) * N)) if (cfg["sector_cap"] or cfg["cat_cap"]) else None
    reg = (B > B.rolling(200, min_periods=150).mean())
    cx.regime_ok = lambda pos: bool(reg.iloc[pos]) if pd.notna(reg.iloc[pos]) else False
    last = idx[-1]
    me_now = is_period_end(last, step)
    RB = month_ends(idx, me_now, step)
    RB = [p for p in RB if p >= 260]
    if len(RB) < (12 if step == 1 else 8):
        raise SystemExit("not enough history to back-test %s" % uid)
    EXT = list(RB) + ([len(idx) - 1] if RB[-1] != len(idx) - 1 else [])
    FR = {p: frame_at(F, p, cfg["min_tv"]) for p in EXT}
    elig = [len(FR[p]) for p in RB]
    if not quiet:
        print("%s: %d securities, %d month-ends, eligible now %d" % (uid, len(ysyms), len(RB), len(FR[EXT[-1]])), flush=True)
    mlinfo, MLS = None, {}
    use = [m for m in MODELS if uid in m["uni"] and (models is None or m["id"] in models)]
    MLSETS = {}
    for tag_, feats_ in (("std", None), ("c", CFEATS)):
        if any(m.get("ml") and (m.get("mlset") or "std") == tag_ for m in use):
            MLSETS[tag_] = ml_scores(F, EXT, RB, C, cfg, FR, step, feats_)
            if not quiet:
                print("   ML (%s features) engine %s | walk-forward months scored: %d | mean IC %.3f" % (tag_, MLSETS[tag_][1]["engine"], len(MLSETS[tag_][0]), np.mean(MLSETS[tag_][1]["ic"]) if MLSETS[tag_][1]["ic"] else 0), flush=True)
    members = nifty200_members() if any(m.get("members") == "nifty200" for m in use) and uid == "stocks" else None
    # axis
    n = len(idx)
    axis = list(range(n - 1, RB[0] - 1, -5))[::-1]
    out_models = []
    rf = cfg["cash"]
    prev_models = {x["id"]: x for x in (prev_out or {}).get("models", [])}
    events = []
    for m in use:
        MLS, mlinfo = MLSETS.get(m.get("mlset") or "std", ({}, None)) if m.get("ml") else ({}, None)
        FRm, RBm = FR, RB
        if m.get("members") == "nifty200" and uid == "stocks":
            FRm = {p: (f[f.index.isin(members)] if members is not None else f.loc[f["tv"].nlargest(200).index]) for p, f in FR.items()}
        if m.get("months"):
            RBm = [p for p in RB if idx[p].month in m["months"]]
            if len(RBm) < 4:
                continue
        try:
            res = run_model(m, cx, EXT, RBm, FRm, MLS)
        except Exception as e:                   # one broken model must not stop the others
            print("   model %s skipped: %s %s" % (m["id"], type(e).__name__, str(e)[:100]), flush=True)
            continue
        if res["start_k"] is None:
            continue
        eqs = pd.Series(res["eq"], index=idx).dropna()
        if len(eqs) < 120:
            continue
        s0 = eqs.index[0]
        b = B.loc[s0:]
        eqn = eqs / eqs.iloc[0] * 100
        bn = (b / b.iloc[0] * 100).reindex(eqn.index)
        st = perf_stats(eqn, bn, rf)
        ts = trade_stats(res, cx, n - 1, st["years"])
        ddser = eqn / eqn.cummax() - 1
        i0 = next(i for i, p in enumerate(axis) if idx[p] >= s0)
        ax = [p for p in axis[i0:]]
        # holdings today
        cur = res["cur"]
        hold = []
        for t, wt in sorted(cur.items(), key=lambda x: -x[1]):
            j = cx.col[t]
            e0 = res["open"].get(t)
            hold.append(dict(s=cx.disp[t], n=meta[t][2], g=cx.grp.get(t), w=round(wt * 100, 2), px=round(float(cx.P[n - 1, j]), 2),
                             since=str(idx[e0[0]].date()) if e0 else None, ret=round(float(cx.P[n - 1, j] / e0[1] - 1) * 100, 1) if e0 else None))
        # preview: what the model would hold if it rebalanced on the latest bar
        prevw, pscore = None, None
        ml_p = MLS.get(EXT[-1]) if m.get("ml") else None
        pw, _ = target_weights(m, FRm[EXT[-1]], EXT[-1], cx, set(cur), ml_p) if not (m.get("ml") and ml_p is None) else ({}, None)
        pw = pw or {}
        if m.get("months") and not (me_now and last.month in m["months"]):
            pw = dict(cur)                       # this model only trades in its own months: nothing to do today
        changes = []
        for t in sorted(set(cur) | set(pw), key=lambda t: -(pw.get(t, 0) - cur.get(t, 0))):
            a, c_ = cur.get(t, 0.0), pw.get(t, 0.0)
            if abs(c_ - a) < MIN_TRADE and a > 0 and c_ > 0:
                continue
            if abs(c_ - a) < 1e-9:
                continue
            act = "ENTER" if a < 1e-6 else ("EXIT" if c_ < 1e-6 else ("ADD" if c_ > a else "TRIM"))
            changes.append([cx.disp[t], meta[t][2], act, round(a * 100, 2), round(c_ * 100, 2)])
        lastrb = str(idx[res["hold_hist"][-1][0]].date()) if res["hold_hist"] else None
        # change log vs the previous file
        pm = prev_models.get(m["id"])
        if pm and pm.get("last_rebal") and lastrb and pm["last_rebal"] != lastrb:
            old = {h["s"]: h["w"] for h in pm.get("holdings", [])}
            new = {h["s"]: h["w"] for h in hold}
            ev = dict(rebal=lastrb, model=m["id"], name=m["name"], enter=sorted(set(new) - set(old)), exit=sorted(set(old) - set(new)),
                      adj=sorted(s for s in set(new) & set(old) if abs(new[s] - old[s]) >= 1))
            events.append(ev)
        sel = idx[ax]
        ev_ = eqn.reindex(sel)
        dv_ = (ddser * 100).reindex(sel)
        rules_ = [qtxt(x, step) for x in m["rules"]]
        mm = dict(id=m["id"], name=m["name"], level=m["level"], desc=qtxt(m["desc"], step), rules=rules_, uni=list(m["uni"]), ml=bool(m.get("ml")),
                  start=str(s0.date()), i0=i0, eq=[None if not np.isfinite(x) else round(float(x), 2) for x in ev_.values],
                  dd=[None if not np.isfinite(x) else round(float(x), 2) for x in dv_.values],
                  stats=dict(st, **ts), holdings=hold, cash=round((1 - sum(cur.values())) * 100, 1), last_rebal=lastrb, changes=changes,
                  tx=res["tx"], invested=len(hold))
        yr = mm["stats"].pop("yearly")
        mm["yearly"] = yr
        if m.get("ml") and mlinfo:
            ic = mlinfo["ic"]
            mm["mlinfo"] = dict(engine=mlinfo["engine"], ic=round(float(np.mean(ic)), 3) if ic else None,
                                icir=round(float(np.mean(ic) / np.std(ic)), 2) if len(ic) > 2 and np.std(ic) > 0 else None,
                                hit=round(float(np.mean([x > 0 for x in ic])) * 100) if ic else None, imp=mlinfo["imp"], months=len(ic))
        out_models.append(mm)
        if not quiet:
            print("   %-34s start %s  CAGR %6.1f%%  maxDD %6.1f%%  Sharpe %s  trades %d  win %s" % (m["name"][:34], mm["start"], st["cagr"], st["maxdd"], st["sharpe"], ts["trades"], ts["win"]), flush=True)
    bm_axis = [round(float(B.iloc[p] / B.iloc[axis[0]] * 100), 2) for p in axis]
    off = pd.offsets.BMonthEnd if step == 1 else (lambda n: pd.offsets.BQuarterEnd(n, startingMonth=3))
    nxt = last + off(0) if not me_now else last + off(1)
    out = dict(
        updated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), asof=str(last.date()), id=uid, label=cfg["label"], currency=cfg["currency"],
        capital=cfg["capital"], N=N, maxw=cfg["maxw"], cost=cfg["cost"], cash_rate=cfg["cash"], universe=len(ysyms), eligible=len(FR[EXT[-1]]),
        freq="M" if step == 1 else "Q", month_end_now=bool(me_now), next_rebal=str(nxt.date()), dates=[str(idx[p].date()) for p in axis], bench=bm_axis, bench_start=str(idx[axis[0]].date()),
        assumptions=[
            ("Rebalanced at each month-end close; holdings drift between rebalances." if step == 1 else "Rebalanced at each quarter-end close (Mar, Jun, Sep, Dec); holdings drift between rebalances."),
            "Costs per side: %.2f%% of the traded value (brokerage, taxes, slippage - an assumption)." % (cfg["cost"] * 100),
            "Cash earns %.1f%% a year." % (cfg["cash"] * 100),
            "Max weight %d%% per holding; ranks within the top %.1fx N are kept (turnover buffer); adjustments under 1%% of the portfolio are skipped." % (cfg["maxw"] * 100, BUFFER),
            ("Max %d holdings per sector (%d%%)." % (cx.grp_cap, cfg["sector_cap"] * 100)) if cfg["sector_cap"] else ("Max %d holdings per category." % cx.grp_cap),
            "Liquidity filter: median 60-day traded value at least %s." % ("{:,.0f}".format(cfg["min_tv"])),
            "Price factors only. Value / Quality are not back-tested (no point-in-time fundamentals).",
            "Universe = today's list, so past results are flattered by survivorship bias." if uid == "stocks" else "ETFs that closed or merged earlier are missing (survivorship bias).",
        ],
        models=out_models, events=events)
    return out


def index_members(fname, minn, label):
    """Yahoo tickers of today's members of an NSE index (from index_lists/all_index_lists.csv in the repo); None if the file or index is missing"""
    for p in ("index_lists/all_index_lists.csv", "../index_lists/all_index_lists.csv"):
        try:
            d = pd.read_csv(p, encoding="utf-8-sig")
            syms = d.loc[d["File"].astype(str).str.lower() == fname, "Symbol"].astype(str).str.strip().str.upper()
            if len(syms) >= minn:
                return {x + ".NS" for x in syms}
        except Exception:
            continue
    print("   %s list not found" % label, flush=True)
    return None


def nifty200_members():
    """Yahoo tickers of today's Nifty 200; None if missing (callers fall back to the 200 most liquid stocks)"""
    m = index_members("ind_nifty200list.csv", 150, "Nifty 200")
    if m is None:
        print("   falling back to the 200 most liquid stocks", flush=True)
    return m


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ------------------------------------------------------------------ main
def sectors_from_growth():
    try:
        d = json.load(open("data/growth.json"))
        return {r["s"]: r.get("sec") for r in d.get("rows", [])}
    except Exception:
        return {}


def main(argv=None):
    """usage: scan_quant.py stocks | india_etf | global_etf [...]
       a spec can carry flags:  global_etf:Q  (quarterly)   global_etf:US  (US-listed ETFs only)   global_etf:US:Q  (both)
       the plain spec is the main file (also writes the change log and alerts); flagged specs write their own quant_<id>__<flags>.json"""
    import scan_global_mp as G
    import scan_buy_watchlist as B
    argv = argv or sys.argv[1:] or ["stocks"]
    for spec in argv:
        parts = spec.split(":")
        uid, flags = parts[0], [f for f in parts[1:] if f]
        step = 3 if "Q" in flags else 1
        us = "US" in flags
        if us and uid != "global_etf":
            raise SystemExit("the US flag only applies to global_etf")
        default = not flags
        suffix = "".join("__" + f for f in ("US", "Q") if f in flags)
        import quant_multi as QM
        multi = uid in QM.SPEC
        if multi and flags:
            raise SystemExit("the multi-asset universes have no variants (they rebalance quarterly by design)")
        if multi:
            msp, uni, chains = QM.universe(uid)
            meta = dict(label=msp["label"], bench=msp["bench"], bench_name=msp["bench_name"])
        else:
            meta = B.UNIVERSES[uid]
            uni = B.build_universe(uid)
        if us:
            uni = [u for u in uni if "." not in u[0] and not str(u[0]).startswith("^")]      # drops London / Tokyo / Xetra ... listings
        print("\n===== QUANT PORTFOLIO: %s%s (%d securities) =====" % (meta["label"], (" [" + ":".join(flags) + "]") if flags else "", len(uni)), flush=True)
        bser = G.bench(meta["bench"])
        frames, failed = G.download([u[0] for u in uni])
        last_b = bser.index[-1]
        frames = {s_: d for s_, d in frames.items() if (last_b - d.index[-1]).days <= 10}
        if len(frames) < max(15, 0.3 * len(uni)):
            raise SystemExit("only %d of %d securities downloaded - stopping so the old file is kept" % (len(frames), len(uni)))
        path = os.path.join(OUT_DIR, "quant_%s%s.json" % (uid, suffix))
        prev = None
        if default:
            try:
                prev = json.load(open(path))
            except Exception:
                pass
        if multi:
            out = jsonable(QM.run_multi(uid, uni, frames, bser, chains, sectors_from_growth() if uid == "multi_in" else None, prev))
        else:
            out = jsonable(run_universe(uid, uni, frames, bser, sectors_from_growth() if uid == "stocks" else None, prev, step=step))
        out["bench_name"] = meta["bench_name"]
        out["univ_filter"] = "US" if us else "ALL"
        if us:
            out["assumptions"].append("US-listed ETFs only: funds listed in London, Tokyo, Frankfurt etc. are left out. Benchmark is unchanged.")
        os.makedirs(OUT_DIR, exist_ok=True)
        if not default:
            out.pop("events", None)
            out["log"] = []
            sz = G.write_json(path, out)
            print("Wrote %s (%d KB), %d models" % (path, sz // 1024, len(out["models"])), flush=True)
            continue
        logp = os.path.join(OUT_DIR, "quant_log_%s.json" % uid)
        try:
            log = json.load(open(logp))
        except Exception:
            log = []
        stamp = out["updated"]
        for e in out.pop("events"):
            e["logged"] = stamp
            log.append(e)
        out["log"] = log[-300:][::-1]
        sz = G.write_json(path, out)
        G.write_json(logp, log[-300:])
        cutoff = str((pd.Timestamp(out["asof"]) - pd.Timedelta(days=12)).date())
        pend = [dict(id=m["id"], name=m["name"], n=len(m["changes"])) for m in out["models"] if m["changes"]]
        G.write_json(os.path.join(OUT_DIR, "quant_alerts_%s.json" % uid),
                     dict(id=uid, label=out["label"], asof=out["asof"], next_rebal=out["next_rebal"], recent=[e for e in log if e.get("rebal", "") >= cutoff][::-1],
                          pending=len(pend)))
        print("Wrote %s (%d KB), %d models" % (path, sz // 1024, len(out["models"])), flush=True)


if __name__ == "__main__":
    main()
