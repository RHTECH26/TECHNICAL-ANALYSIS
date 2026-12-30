#!/usr/bin/env python3
"""
Writes data/agent/brief.json - the morning brief shown at the top of the RH AI Agent tab.

1. Collects the facts from data/agent/*.json (market regime, breadth, sector rotation, signals, model changes, portfolios, best-confluence stocks).
2. If the GEMINI_API_KEY secret exists, Gemini writes the brief from those facts only (no outside data, no invented numbers).
   If not (or if the call fails) a plain facts-only brief is written, so the page always has something.

Run after build_agent_data.py:   python agent/brief.py
"""
import datetime as dt
import json, time
import os
import re
import sys
import urllib.request
import urllib.error

A = os.path.join("data", "agent")
MODEL = os.environ.get("AGENT_MODEL", "gemini-3-flash-preview")
GAPI = "https://generativelanguage.googleapis.com/v1beta"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def load(name):
    p = os.path.join(A, name)
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None


def table(name):
    s = load(name)
    if not s:
        return []
    cols = s["columns"]
    return [dict(zip(cols, r)) for r in s["rows"]]


def confluence(r):
    """a simple, transparent count of how many of your own signals agree (long-only)"""
    pts, why = 0, []

    def add(cond, p, label):
        nonlocal pts
        if cond:
            pts += p
            why.append(label)
    add(r.get("rrg_quad") == "Leading", 2, "RRG Leading")
    add(r.get("rrg_quad") == "Improving", 1, "RRG Improving")
    add(r.get("bw_score") is not None, 2, "Buy watchlist")
    add((r.get("cotrs_days") is not None) and r["cotrs_days"] <= 3 and r.get("cotrs_beating") == 1, 1, "fresh COTRS")
    add(r.get("dow_w") == "Bullish", 1, "weekly Dow bullish")
    add(r.get("mans_stage_w") == 2, 1, "Mansfield stage 2")
    add(r.get("hi52") == 1, 1, "52w-high breakout")
    add(r.get("ath") == 1, 1, "all-time-high breakout")
    add((r.get("dw_rank") or 0) >= 80, 1, "DW RS 80+")
    add((r.get("dwq_score") or 0) > 0, 1, "DW Quant positive")
    add(bool(r.get("quant_models")), 1, "held by a Quant Scan model")
    return pts, why


def gather():
    mk = load("market.json") or {}
    f = {"market": {k: mk.get(k) for k in ("indices", "breadth_pct_above_200dma", "new_highs_lows_latest", "live", "signal_counts")}}
    rr = mk.get("sector_rrg_vs_nifty500") or {}
    f["sector_rotation"] = {k: [x["index"] for x in rr.get(k, [])[:12]] for k in ("Leading", "Improving", "Weakening", "Lagging")}
    f["sector_rotation"]["asof"] = rr.get("asof")
    f["index_dwq_leaders"] = (mk.get("index_dwq_leaders") or [])[:8]
    f["index_dwq_laggards"] = (mk.get("index_dwq_laggards") or [])[:5]

    md = load("models.json") or {}
    mm = {}
    for fk in ("stocks", "global_etf", "india_etf", "multi_in", "multi_us"):
        e = (md.get("files") or {}).get(fk)
        if not e:
            continue
        item = {"asof": e.get("asof"), "next_rebal": e.get("next_rebal"), "models": {}}
        for mid, m in e["models"].items():
            ch = m.get("changes") or []
            ex = m.get("extra") or {}
            if fk.startswith("multi") or ch:
                item["models"][mid] = {"name": m.get("name"), "cagr": (m.get("stats") or {}).get("cagr"), "maxdd": (m.get("stats") or {}).get("maxdd"),
                                        "curdd": (m.get("stats") or {}).get("curdd"), "pending_changes": ch[:6], "n_changes": len(ch),
                                        "regime": ex.get("regime"), "asset_mix_now_eq_gold_debt_cash": ex.get("now")}
        # keep the brief small: only the 6 models with the most pending changes (plus every multi-asset model)
        if not fk.startswith("multi"):
            top = sorted(item["models"].items(), key=lambda kv: -kv[1]["n_changes"])[:6]
            item["models"] = dict(top)
        mm[fk] = item
    f["quant_scan"] = mm
    f["quant_alerts"] = md.get("alerts")

    pf = (load("portfolios.json") or {}).get("portfolios") or {}
    p = {}
    for k in ("long_term", "short_term", "india_etf", "global_etf"):
        o = pf.get(k)
        if not o:
            continue
        op = o.get("open") or []
        p[k] = {"asof": o.get("asof"), "cash_pct": o.get("cash_pct"), "open_positions": len([x for x in op if isinstance(x, dict)]),
                "exit_next": [x.get("s") for x in op if isinstance(x, dict) and x.get("exit_next")],
                "exit_reasons": {x.get("s"): x.get("exit_why") for x in op if isinstance(x, dict) and x.get("exit_next")},
                "signals_waiting": [x.get("s") for x in (o.get("signals") or []) if isinstance(x, dict)][:10]}
    f["model_portfolios"] = p

    rows = [r for r in table("screen_stocks.json") if (r.get("mcap_cr") or 0) >= 2000]
    scored = []
    for r in rows:
        pts, why = confluence(r)
        if pts >= 6:
            scored.append((pts, r, why))
    scored.sort(key=lambda t: (-t[0], -(t[1].get("dwq_score") or 0)))
    f["top_confluence_stocks"] = [{"symbol": r["symbol"], "name": r.get("name"), "sector": r.get("sector"), "points": pts, "signals": why,
                                   "cmp": r.get("cmp"), "pe": r.get("pe"), "eps_g1": r.get("eps_g1")} for pts, r, why in scored[:15]]
    f["confluence_rule"] = "points: RRG Leading 2 / Improving 1, buy watchlist 2, and 1 each for fresh COTRS, weekly Dow bullish, Mansfield stage 2, 52w-high breakout, ATH breakout, DW RS 80+, DW Quant positive, held by a Quant Scan model; stocks above Rs 2,000 cr market cap only"
    weak = []
    held = {x.get("s") for k in ("long_term", "short_term") for x in ((pf.get(k) or {}).get("open") or []) if isinstance(x, dict)}
    for r in table("screen_stocks.json"):
        if r["symbol"] in held and (r.get("rrg_quad") in ("Weakening", "Lagging")) and r.get("dow_w") == "Bearish":
            weak.append({"symbol": r["symbol"], "rrg": r.get("rrg_quad"), "dow_w": r.get("dow_w"), "dow_w_days": r.get("dow_w_days")})
    f["held_names_losing_strength"] = weak[:12]
    return f


SYSTEM = """You write the daily morning brief for Vishwas Shivananda, an equity technical analyst at Right Horizons Wealth Management (India), who runs long-only portfolios.
Use ONLY the facts in the JSON you are given. Never invent a number, a date or a symbol. If something is missing, leave it out.
Plain, direct English, short sentences. No short-selling ideas: a bearish signal means avoid / reduce / exit, never short.
Return ONLY a JSON object with these keys:
  "headline": one sentence (max 18 words) that says what matters most today,
  "regime": one or two sentences on the market regime (trend, 14% volatility line, breadth, sector rotation),
  "sections": a list of 3 to 5 objects {"title": str, "bullets": [str, ...]} (max 5 bullets each). Suggested sections: Market and regime; Sector rotation; Signals worth a look; Model changes and rebalances; Portfolio watch (held names losing strength, exits flagged),
  "watchlist": a list of up to 8 objects {"symbol": str, "why": str} taken only from top_confluence_stocks (why = the signals that agree, one line),
  "check_first": one sentence on what to look at first this morning,
  "caveats": one sentence on anything stale or missing in the data.
Mention data dates when they are older than 2 days."""


def _gemini(key, model, facts):
    body = json.dumps({
        "systemInstruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": "Today is %s (India). Facts:\n%s" % (dt.datetime.now(IST).strftime("%A %d %B %Y"), json.dumps(facts, ensure_ascii=False, separators=(",", ":")))}]}],
        "generationConfig": {"maxOutputTokens": 8192, "temperature": 0.3, "responseMimeType": "application/json"}}).encode()
    req = urllib.request.Request("%s/models/%s:generateContent" % (GAPI, model), data=body, headers={"x-goog-api-key": key, "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        out = json.load(r)
    parts = (((out.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
    txt = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    m = re.search(r"\{.*\}", txt, re.S)
    return json.loads(m.group(0)) if m else None


def _pick_model(key):
    """If the wanted model name is not valid for this key, choose a current Flash model."""
    req = urllib.request.Request(GAPI + "/models?pageSize=200", headers={"x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=60) as r:
        ms = json.load(r).get("models", [])
    names = [m["name"].replace("models/", "") for m in ms if "generateContent" in (m.get("supportedGenerationMethods") or [])]
    names = [n for n in names if n.startswith("gemini-") and "flash" in n and not re.search(r"lite|image|tts|live|audio|embed|native|transcribe|translate", n)]
    return sorted(names, reverse=True)[0] if names else None


def call_gemini(facts):
    """Writes the brief text with Gemini (free tier)."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        print("no GEMINI_API_KEY secret - writing a facts-only brief")
        return None
    global MODEL
    model, switched = MODEL, False
    for attempt in range(6):
        try:
            res = _gemini(key, model, facts)
            MODEL = model
            return res
        except urllib.error.HTTPError as e:
            msg = ""
            try:
                msg = e.read().decode()[:400]
            except Exception:
                pass
            print("Gemini call failed (%s) with %s: %s" % (e.code, model, msg))
            if e.code in (429, 500, 503):
                time.sleep(20 * (attempt + 1))
                continue
            if e.code in (400, 404) and not switched:
                switched = True
                try:
                    alt = _pick_model(key)
                except Exception as e2:
                    print("could not list models:", e2)
                    alt = None
                if alt and alt != model:
                    print("trying", alt)
                    model = alt
                    continue
            return None
        except Exception as e:
            print("Gemini call failed:", e)
            return None
    return None


def plain_brief(f):
    ix = (f["market"].get("indices") or {}).get("Nifty 500") or {}
    sec = f["sector_rotation"]
    return {
        "headline": "Facts-only brief (no AI text today)",
        "regime": "Nifty 500: %s. 60-day volatility %s%%; index is %s%% %s its 200-day average." % (ix.get("regime_trend_vol_only", "n/a"), ix.get("vol60_ann_pct", "n/a"), abs(ix.get("pct_vs_200dma") or 0), "above" if ix.get("above_200dma") else "below"),
        "sections": [
            {"title": "Sector rotation (RRG vs Nifty 500)", "bullets": ["Leading: " + ", ".join(sec.get("Leading", [])[:8]), "Improving: " + ", ".join(sec.get("Improving", [])[:8]),
                                                                         "Weakening: " + ", ".join(sec.get("Weakening", [])[:8])]},
            {"title": "Signal counts", "bullets": ["%s: %s" % (k.replace("_", " "), v) for k, v in (f["market"].get("signal_counts") or {}).items()]}],
        "watchlist": [{"symbol": x["symbol"], "why": ", ".join(x["signals"])} for x in f["top_confluence_stocks"][:8]],
        "check_first": "Open the watchlist names and the held names losing strength.", "caveats": "Add the GEMINI_API_KEY secret in GitHub to get the written brief."}


def main():
    facts = gather()
    ai = call_gemini(facts)
    brief = ai if ai and ai.get("headline") else plain_brief(facts)
    brief["ai"] = bool(ai and ai.get("headline"))
    brief["generated"] = dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
    brief["model"] = MODEL if brief["ai"] else None
    brief["facts"] = facts
    os.makedirs(A, exist_ok=True)
    json.dump(brief, open(os.path.join(A, "brief.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    hp = os.path.join(A, "brief_history.json")
    try:
        hist = json.load(open(hp, encoding="utf-8"))
    except Exception:
        hist = []
    day = dt.datetime.now(IST).strftime("%Y-%m-%d")
    hist = [h for h in hist if h.get("date") != day] + [{"date": day, "headline": brief.get("headline"), "regime": brief.get("regime"), "watchlist": [w["symbol"] for w in brief.get("watchlist", [])]}]
    json.dump(hist[-45:], open(hp, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("brief written:", brief["headline"], "| AI:", brief["ai"], "| facts %d KB" % (len(json.dumps(facts)) // 1024))


if __name__ == "__main__":
    main()
