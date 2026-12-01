"""
NSE momentum scanner (step 1-3 of the build): fetch daily data, compute
momentum signals, score 0-100, explain why, store results, optional Telegram alert.

Setup:
    pip install yfinance pandas numpy requests
Run (after market close):
    python momentum_scanner.py
Optional env vars for alerts:
    TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
Optional: put your own universe in universe.csv with a column named "symbol"
(e.g. the Nifty 500 list from niftyindices.com).
"""
import json
import os
import sqlite3
import datetime as dt

import numpy as np
import pandas as pd

BENCH = "^NSEI"
DB_PATH = "scanner.db"
ALERT_THRESHOLD = 70          # minimum score to alert
ALERT_COOLDOWN_DAYS = 5       # don't re-alert same stock within N days
MIN_TURNOVER = 1e7            # avg daily traded value (INR) ~ 1 crore, liquidity filter

DEFAULT_UNIVERSE = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "BHARTIARTL", "ITC",
    "LT", "SBIN", "AXISBANK", "BAJFINANCE", "MARUTI", "SUNPHARMA", "TITAN",
    "TRENT", "POLYCAB", "DIXON", "PERSISTENT", "COFORGE", "ABB",
]


# ---------- data ----------
def load_universe(pattern="universe*.csv"):
    """Merge every universe*.csv next to this script (column named Symbol or symbol), drop duplicates."""
    import glob
    folder = os.path.dirname(os.path.abspath(__file__))
    files = sorted(glob.glob(os.path.join(folder, pattern))) or sorted(glob.glob(pattern))
    syms = []
    for f in files:
        df = pd.read_csv(f)
        col = next((c for c in df.columns if c.strip().lower() == "symbol"), None)
        if col is None:
            print(f"Skipped {os.path.basename(f)}: no Symbol column")
            continue
        got = [str(x).strip().upper() for x in df[col].dropna()]
        print(f"Loaded {len(got)} symbols from {os.path.basename(f)}")
        syms += got
    syms = list(dict.fromkeys(syms))
    if syms:
        print(f"Total: {len(syms)} unique symbols")
        return syms
    print("No universe*.csv found - using the 20 starter stocks. Put your CSV files in: " + folder)
    return DEFAULT_UNIVERSE


def fetch(symbols, period="2y", batch=50):
    """Download in small batches with progress; skip dummy/delisted symbols quietly."""
    import time
    import logging
    import yfinance as yf
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)

    symbols = [s for s in symbols if not s.upper().startswith("DUMMY")]
    tickers = [f"{s}.NS" for s in symbols]
    out = {}
    total = len(tickers)
    for i in range(0, total, batch):
        chunk = tickers[i:i + batch] + [BENCH]   # benchmark in every batch keeps format consistent
        raw = None
        for attempt in range(2):
            try:
                raw = yf.download(chunk, period=period, interval="1d", group_by="ticker",
                                  auto_adjust=True, threads=True, progress=False, timeout=30)
                break
            except Exception as e:
                print(f"  batch failed ({e}); retrying...")
                time.sleep(3)
        if raw is None:
            continue
        for t in chunk:
            try:
                df = raw[t].dropna(subset=["Close"])
                if len(df):
                    out[t] = df
            except KeyError:
                pass
        print(f"Downloaded {min(i + batch, total)}/{total} stocks")
        time.sleep(1)
    missing = total - sum(1 for t in tickers if t in out)
    if missing:
        print(f"{missing} symbols returned no data (delisted/renamed) - skipped")
    return out


# ---------- indicators ----------
def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def analyze(df, bench_close, lookback_rs=63):
    """Return dict of metrics + score + reasons for one stock, or None if not enough data."""
    if len(df) < 253:
        return None
    close, vol = df["Close"], df["Volume"]
    last = close.iloc[-1]

    turnover = (close * vol).iloc[-21:-1].mean()
    if turnover < MIN_TURNOVER:
        return None

    prev_high = close.iloc[-253:-1].max()
    high_252 = close.iloc[-252:].max()
    vol_ratio = vol.iloc[-1] / max(vol.iloc[-21:-1].mean(), 1)
    sma50, sma200 = close.rolling(50).mean().iloc[-1], close.rolling(200).mean().iloc[-1]
    rsi14 = rsi(close).iloc[-1]
    day_chg = last / close.iloc[-2] - 1

    ret_stock = last / close.iloc[-lookback_rs - 1] - 1
    b = bench_close.reindex(close.index).ffill()
    ret_bench = b.iloc[-1] / b.iloc[-lookback_rs - 1] - 1
    rel_strength = ret_stock - ret_bench

    breakout = last > prev_high
    near_high = last >= 0.95 * high_252
    trend_ok = last > sma50 > sma200

    score, why, warn = 0.0, [], []

    if breakout:
        score += 25
        why.append(f"Closed at a new 52-week high ({last:.2f} > prior high {prev_high:.2f})")
    elif near_high:
        score += 12
        why.append(f"Within 5% of 52-week high ({last / high_252 - 1:+.1%})")

    vscore = min(vol_ratio / 3, 1) * 25
    score += vscore
    if vol_ratio >= 1.5:
        why.append(f"Volume {vol_ratio:.1f}x its 20-day average")

    rs_pts = float(np.clip(rel_strength / 0.20, 0, 1)) * 20
    score += rs_pts
    if rel_strength > 0.05:
        why.append(f"Beat Nifty by {rel_strength:.1%} over ~3 months")

    if trend_ok:
        score += 15
        why.append("Trend aligned: price > 50-DMA > 200-DMA")

    if 55 <= rsi14 <= 75:
        score += 15
        why.append(f"RSI {rsi14:.0f}: strong but not overheated")
    elif 50 <= rsi14 < 55 or 75 < rsi14 <= 82:
        score += 7

    if rsi14 > 80:
        warn.append(f"RSI {rsi14:.0f}: overextended, high pullback risk")
    if last > 1.25 * sma50:
        warn.append(f"Price is {last / sma50 - 1:.0%} above 50-DMA: stretched")
    if day_chg > 0.12:
        warn.append(f"Single-day jump of {day_chg:.1%}: check for news/circuit")

    return {
        "close": round(float(last), 2), "score": round(float(score), 1),
        "vol_ratio": round(float(vol_ratio), 2), "rel_strength_3m": round(float(rel_strength), 3),
        "rsi14": round(float(rsi14), 1), "breakout": bool(breakout),
        "vs_200dma": round(float(last / sma200 - 1), 3), "off_52w_high": round(float(last / high_252 - 1), 3),
        "turnover_cr": round(float(turnover / 1e7), 2),
        "why": why, "warnings": warn,
    }


# ---------- fundamentals ----------
FUND_TOP_N = 40            # only fetch fundamentals for the strongest momentum stocks
FUND_MIN_MOMENTUM = 50     # ...and only if their momentum score is at least this
FUND_CACHE_DAYS = 7        # fundamentals change quarterly, so reuse recent downloads

# key, label, weight, value worth 0 points, value worth full points, skip for banks/NBFCs, display kind
FUND_METRICS = [
    ("rev_cagr", "Revenue growth over several years", 10, 0.00, 0.15, False, "pct"),
    ("profit_cagr", "Profit growth over several years", 10, 0.00, 0.20, False, "pct"),
    ("revenueGrowth", "Latest revenue growth (YoY)", 5, 0.00, 0.12, False, "pct"),
    ("earningsGrowth", "Latest profit growth (YoY)", 5, 0.00, 0.20, False, "pct"),
    ("returnOnEquity", "Return on equity", 15, 0.08, 0.18, False, "pct"),
    ("operatingMargins", "Operating margin", 10, 0.05, 0.20, True, "pct"),
    ("de", "Debt to equity", 15, 1.50, 0.30, True, "ratio"),
    ("cf_quality", "Operating cash flow vs profit", 15, 0.30, 0.90, True, "mult"),
    ("pe", "P/E ratio", 15, 70, 20, False, "num"),
]


def _num(x):
    try:
        v = float(x)
        return None if np.isnan(v) else v
    except (TypeError, ValueError):
        return None


def fetch_fundamentals_raw(symbol):
    """Pull raw fundamentals from Yahoo Finance. Fields are often missing for Indian stocks."""
    import yfinance as yf
    t = yf.Ticker(f"{symbol}.NS")
    info = t.info or {}
    keys = ["revenueGrowth", "earningsGrowth", "returnOnEquity", "operatingMargins", "debtToEquity",
            "operatingCashflow", "netIncomeToCommon", "trailingPE", "marketCap",
            "heldPercentInsiders", "sector", "longName"]
    raw = {k: info.get(k) for k in keys}
    raw["rev_cagr"] = raw["profit_cagr"] = None
    try:
        inc = t.income_stmt

        def cagr(row):
            if row not in inc.index:
                return None
            ser = inc.loc[row].dropna().sort_index()
            if len(ser) < 3:
                return None
            old, new, n = float(ser.iloc[0]), float(ser.iloc[-1]), len(ser) - 1
            return (new / old) ** (1 / n) - 1 if old > 0 and new > 0 else None

        raw["rev_cagr"], raw["profit_cagr"] = cagr("Total Revenue"), cagr("Net Income")
    except Exception:
        pass
    raw["q"] = None
    try:
        bs, inc2, cf = t.balance_sheet, t.income_stmt, t.cashflow

        def two(df, *names):   # [latest year, previous year]
            for n in names:
                if n in df.index:
                    ser = df.loc[n].dropna().sort_index(ascending=False)
                    if len(ser) >= 2:
                        return [float(ser.iloc[0]), float(ser.iloc[1])]
            return None

        raw["q"] = {"ni": two(inc2, "Net Income"), "rev": two(inc2, "Total Revenue"), "gp": two(inc2, "Gross Profit"),
                    "ebit": two(inc2, "EBIT", "Operating Income"), "ta": two(bs, "Total Assets"),
                    "ca": two(bs, "Current Assets"), "cl": two(bs, "Current Liabilities"),
                    "ltd": two(bs, "Long Term Debt", "Long Term Debt And Capital Lease Obligation"),
                    "re": two(bs, "Retained Earnings"), "tl": two(bs, "Total Liabilities Net Minority Interest"),
                    "sh": two(bs, "Ordinary Shares Number", "Share Issued"),
                    "cfo": two(cf, "Operating Cash Flow", "Cash Flow From Continuing Operating Activities")}
    except Exception:
        pass
    return raw


def _fmt(kind, x):
    return {"pct": f"{x:.0%}", "ratio": f"{x:.2f}", "mult": f"{x:.2f}x", "num": f"{x:.0f}"}[kind]


def score_fundamentals(raw):
    """0-100 company-quality score from whatever data is available. None if too little data."""
    if not raw:
        return None
    fin = raw.get("sector") == "Financial Services"   # banks/NBFCs: debt, margin, cash flow don't apply
    v = {k: _num(raw.get(k)) for k in ("rev_cagr", "profit_cagr", "revenueGrowth", "earningsGrowth",
                                       "returnOnEquity", "operatingMargins")}
    de = _num(raw.get("debtToEquity"))
    v["de"] = de / 100 if de is not None else None     # Yahoo reports D/E as a percentage
    ocf, ni = _num(raw.get("operatingCashflow")), _num(raw.get("netIncomeToCommon"))
    v["cf_quality"] = ocf / ni if (ocf is not None and ni and ni > 0) else None
    v["pe"] = _num(raw.get("trailingPE"))

    need = got = pts = 0.0
    good, bad = [], []
    for key, label, w, lo, hi, skip_fin, kind in FUND_METRICS:
        if fin and skip_fin:
            continue
        need += w
        x = v[key]
        if x is None:
            continue
        got += w
        if key == "pe" and x <= 0:
            bad.append("Company is loss-making (no positive P/E)")
            continue
        frac = float(np.clip((x - lo) / (hi - lo), 0, 1))
        pts += w * frac
        if frac >= 0.7:
            good.append(f"{label}: {_fmt(kind, x)}")
        elif frac <= 0.3:
            bad.append(f"{label}: {_fmt(kind, x)}")

    coverage = got / need if need else 0
    if coverage < 0.5:
        return None
    score = pts / got * 100

    info = []
    if raw.get("sector"):
        info.append(f"Sector: {raw['sector']}")
    mc = _num(raw.get("marketCap"))
    if mc:
        info.append(f"Market cap: \u20b9{mc / 1e7:,.0f} Cr")
    h = _num(raw.get("heldPercentInsiders"))
    if h is not None:
        info.append(f"Insider/promoter holding: {h:.0%} (Yahoo estimate, pledging not available)")
    if fin:
        info.append("Bank/NBFC: debt, margin and cash-flow checks skipped")
    return {"score": round(score, 1), "coverage": round(coverage, 2),
            "grade": "Solid" if score >= 70 else "Average" if score >= 50 else "Weak",
            "good": good, "concerns": bad, "info": info, "pe": v["pe"]}


# Categories shown as clickable cards on the dashboard (display order).
CATEGORY_INFO = [
    {"id": "medium_long", "title": "Strong setup", "tone": "good",
     "fit": "Medium term (1-6 months), possible long-term hold",
     "verdict": "Strong setup: momentum and solid fundamentals",
     "todo": "Best case. Buy with a stop-loss set first, and keep holding while the trend lasts."},
    {"id": "good_bad_timing", "title": "Good business, wait", "tone": "warn",
     "fit": "Good business, bad timing right now",
     "verdict": "Good business, but stretched or expensive: wait for a pullback",
     "todo": "Don’t buy today. Wait for a pullback, then re-check the scanner."},
    {"id": "long_term", "title": "Long-term watchlist", "tone": "ok",
     "fit": "Long term (1 year or more)",
     "verdict": "Quality business, momentum not confirmed: watchlist",
     "todo": "Buy in 2-3 parts over weeks, or wait for a dip. Confirm ROCE and promoter pledging on Screener.in first."},
    {"id": "short_medium", "title": "Short to medium term", "tone": "warn",
     "fit": "1-3 months",
     "verdict": "Momentum with average fundamentals: smaller size, shorter hold",
     "todo": "Use a smaller position. Sell if it closes below its 50-day average or hits your stop-loss."},
    {"id": "short_only", "title": "Short term only, risky", "tone": "bad",
     "fit": "Days to a few weeks, never long term",
     "verdict": "Momentum without business quality: speculative",
     "todo": "Skip it, or take a very small position with a tight stop-loss. Don’t hold it long term."},
    {"id": "unknown", "title": "Check fundamentals", "tone": "warn",
     "fit": "Strong momentum, company quality unknown",
     "verdict": "Strong momentum, but fundamentals unavailable: check Screener.in before acting",
     "todo": "Yahoo had too little data. Check growth, debt, ROCE and promoter pledging on Screener.in before deciding."},
    {"id": "skip", "title": "Skip for now", "tone": "bad",
     "fit": "Neither momentum nor business quality stands out",
     "verdict": "Skip for now",
     "todo": "Ignore these for now. They’ll reappear if momentum or fundamentals improve."},
]
CATEGORY_BY_ID = {c["id"]: c for c in CATEGORY_INFO}


def categorize(r, fund):
    """Place a stock in one category from its momentum score, fundamentals and cautions."""
    m = r["score"]
    if fund is None:
        return "unknown" if m >= 70 else "skip"
    f = fund["score"]
    stretched = bool(r["warnings"]) or (fund.get("pe") or 0) > 60
    if m >= 70:
        if f >= 70:
            return "good_bad_timing" if stretched else "medium_long"
        return "short_medium" if f >= 50 else "short_only"
    return "long_term" if f >= 70 else "skip"


def make_verdict(r, fund):
    """Plain-language call for a stock. Returns (text, tone)."""
    c = CATEGORY_BY_ID[categorize(r, fund)]
    return c["verdict"], c["tone"]


def enrich_with_fundamentals(results, con, today):
    import time
    for _, r in results:
        r["fund"], r["verdict"], r["tone"], r["combined"], r["category"] = None, None, None, None, None
    con.execute("CREATE TABLE IF NOT EXISTS fund_cache(symbol TEXT PRIMARY KEY, date TEXT, data TEXT)")
    cands = [(s, r) for s, r in results if r["score"] >= FUND_MIN_MOMENTUM][:FUND_TOP_N]
    print(f"\nFetching fundamentals for {len(cands)} stocks...")
    cutoff = (today - dt.timedelta(days=FUND_CACHE_DAYS)).isoformat()
    for i, (s, r) in enumerate(cands, 1):
        raw = get_raw_fundamentals(con, s, today)
        fund = score_fundamentals(raw)
        r["fund"] = fund
        r["category"] = categorize(r, fund)
        r["verdict"], r["tone"] = make_verdict(r, fund)
        if fund:
            r["combined"] = round(0.5 * r["score"] + 0.5 * fund["score"], 1)
        if i % 10 == 0:
            print(f"  {i}/{len(cands)} done")


# ---------- under-50 growth candidates ----------
LOW_PRICE_MAX = 50      # share price limit in rupees
LOW_MAX_FETCH = 80      # most stocks to check (most liquid first)


def get_raw_fundamentals(con, s, today):
    """Fundamentals with a 7-day SQLite cache."""
    import time
    con.execute("CREATE TABLE IF NOT EXISTS fund_cache(symbol TEXT PRIMARY KEY, date TEXT, data TEXT)")
    cutoff = (today - dt.timedelta(days=FUND_CACHE_DAYS)).isoformat()
    row = con.execute("SELECT date, data FROM fund_cache WHERE symbol=?", (s,)).fetchone()
    if row and row[0] >= cutoff and "q" in json.loads(row[1]):
        return json.loads(row[1])
    try:
        raw = fetch_fundamentals_raw(s)
        con.execute("INSERT OR REPLACE INTO fund_cache VALUES (?,?,?)",
                    (s, today.isoformat(), json.dumps(raw, default=str)))
    except Exception as e:
        raw = None
        print(f"  {s}: fundamentals unavailable ({type(e).__name__})")
    time.sleep(0.4)
    return raw


def quality_metrics(raw):
    """Piotroski F-score (0-9), Altman Z-score and an accruals ratio from the last two annual statements."""
    q = (raw or {}).get("q") or {}
    g = lambda k, i: (q.get(k) or [None, None])[i]          # i=0 latest year, i=1 previous
    div = lambda a, b: a / b if (a is not None and b) else None
    gt = lambda a, b: None if a is None or b is None else a > b
    ni0, ta0, ta1, cfo0 = g("ni", 0), g("ta", 0), g("ta", 1), g("cfo", 0)
    tests = [
        gt(ni0, 0), gt(cfo0, 0), gt(div(ni0, ta0), div(g("ni", 1), ta1)), gt(cfo0, ni0),
        gt(div(g("ltd", 1), ta1), div(g("ltd", 0), ta0)),
        gt(div(g("ca", 0), g("cl", 0)), div(g("ca", 1), g("cl", 1))),
        gt(g("sh", 1), g("sh", 0)) if g("sh", 0) != g("sh", 1) else (True if g("sh", 0) is not None else None),
        gt(div(g("gp", 0), g("rev", 0)), div(g("gp", 1), g("rev", 1))),
        gt(div(g("rev", 0), ta0), div(g("rev", 1), ta1)),
    ]
    known = [t for t in tests if t is not None]
    f = sum(known) if len(known) >= 6 else None
    z = None
    ca0, cl0, re0, eb0, tl0, rv0 = g("ca", 0), g("cl", 0), g("re", 0), g("ebit", 0), g("tl", 0), g("rev", 0)
    mc = _num((raw or {}).get("marketCap"))
    if all(v is not None for v in (ca0, cl0, re0, eb0, tl0, rv0, ta0, mc)) and ta0 and tl0:
        z = 1.2 * (ca0 - cl0) / ta0 + 1.4 * re0 / ta0 + 3.3 * eb0 / ta0 + 0.6 * mc / tl0 + rv0 / ta0
    acc = (ni0 - cfo0) / ((ta0 + ta1) / 2) if None not in (ni0, cfo0, ta0, ta1) and (ta0 + ta1) else None
    return {"f": f, "z": z, "acc": acc}


def score_potential(s, r, raw):
    """Checklist for low-priced stocks: has the business been growing fast enough to double? Not a prediction."""
    raw = raw or {}
    fin = raw.get("sector") == "Financial Services"
    pg, rg = _num(raw.get("profit_cagr")), _num(raw.get("rev_cagr"))
    roe, pe = _num(raw.get("returnOnEquity")), _num(raw.get("trailingPE"))
    de = _num(raw.get("debtToEquity"))
    de = de / 100 if de is not None else None
    ocf, ni = _num(raw.get("operatingCashflow")), _num(raw.get("netIncomeToCommon"))
    cfq = ocf / ni if (ocf is not None and ni and ni > 0) else None
    mc = _num(raw.get("marketCap"))
    mc = mc / 1e7 if mc else None
    rv, eg = _num(raw.get("revenueGrowth")), _num(raw.get("earningsGrowth"))
    vs200 = r["vs_200dma"]
    pct = lambda x: "n/a" if x is None else f"{x:.0%}"
    na = lambda x, f: "n/a" if x is None else f.format(x)

    def chk(label, val, ok):
        return {"label": label, "value": val, "ok": ok}

    checks = [
        chk("Profit growth 25%+ a year (about what doubling in 3 years needs)", pct(pg), None if pg is None else pg >= 0.25),
        chk("Revenue growth 15%+ a year", pct(rg), None if rg is None else rg >= 0.15),
        chk("Latest quarter still growing (revenue and profit up year on year)", f"{pct(rv)} / {pct(eg)}",
            None if rv is None or eg is None else (rv > 0 and eg > 0)),
        chk("Return on equity 12%+", pct(roe), None if roe is None else roe >= 0.12),
    ]
    if not fin:
        checks += [
            chk("Debt to equity 0.8 or lower", na(de, "{:.2f}"), None if de is None else de <= 0.8),
            chk("Operating cash flow at least 60% of profit", na(cfq, "{:.2f}x"), None if cfq is None else cfq >= 0.6),
        ]
    checks += [
        chk("P/E 30 or lower (not already priced for perfection)", na(pe, "{:.0f}"), None if pe is None else (0 < pe <= 30)),
        chk("Not in a downtrend (price within 10% of its 200-day average)", f"{vs200:+.0%}", bool(vs200 >= -0.10)),
        chk("Market cap \u20b9500 Cr or more (harder to manipulate)", na(mc, "\u20b9{:,.0f} Cr"), None if mc is None else mc >= 500),
    ]
    qq = quality_metrics(raw)
    checks.append(chk("Piotroski F-score 6 or more out of 9 (financial strength improving)",
                      na(qq["f"], "{}/9"), None if qq["f"] is None else qq["f"] >= 6))
    if not fin:
        checks.append(chk("Altman Z-score above 1.81 (low bankruptcy risk)", na(qq["z"], "{:.1f}"),
                          None if qq["z"] is None else qq["z"] > 1.81))
    checks.append(chk("Profit backed by cash (accruals under 10% of assets)", na(qq["acc"], "{:.0%}"),
                      None if qq["acc"] is None else qq["acc"] <= 0.10))
    done = [c for c in checks if c["ok"] is not None]
    passed = sum(1 for c in done if c["ok"])
    ratio = passed / len(done) if done else 0
    flags = []
    if qq["z"] is not None and not fin and qq["z"] < 1.81:
        flags.append(f"Altman Z-score {qq['z']:.1f}: in the distress zone")
    if qq["acc"] is not None and qq["acc"] > 0.15:
        flags.append("Profits are not backed by cash (high accruals)")
    if r["turnover_cr"] < 5:
        flags.append(f"Thin trading (about \u20b9{r['turnover_cr']:.1f} Cr a day): hard to exit quickly")
    if r["off_52w_high"] < -0.5:
        flags.append(f"Down {abs(r['off_52w_high']):.0%} from its 52-week high")
    if mc is not None and mc < 500:
        flags.append("Micro-cap: very volatile")
    if pe is not None and pe <= 0:
        flags.append("Company is loss-making")
    tier = ("nodata" if len(done) < 6 else "strong" if ratio >= 0.8 else "possible" if ratio >= 0.6 else "weak")
    if qq["z"] is not None and not fin and qq["z"] < 1.81:
        tier = "weak"   # distress-zone Altman Z is a dealbreaker whatever else passes
    return {"symbol": s, "name": raw.get("longName") or s, "research": None, "close": r["close"], "tier": tier, "passed": passed, "evaluated": len(done),
            "ratio": round(ratio, 2), "checks": checks, "flags": flags, "sector": raw.get("sector"),
            "m": {"profit_cagr": pg, "rev_cagr": rg, "roe": roe, "de": de, "pe": pe, "mcap_cr": mc, "vs200": vs200}}


RESEARCH_MODEL = "claude-sonnet-5-5"   # change if your account uses another model
RESEARCH_MAX = 20                      # most shortlisted stocks to research per run
RESEARCH_CACHE_DAYS = 3
RESEARCH_PROMPT = """Research the Indian listed company __NAME__ (NSE: __SYM__) using web search.
Return ONLY a JSON object with these keys:
"news_flags": list of short strings, one per serious negative item from the last 60 days (fraud or regulator action, auditor resignation, loan default, insolvency, heavy promoter selling). Empty list if you searched and found none, null if you could not check.
"news_summary": one or two plain sentences on the latest news.
"pledge_pct": percent of promoter holding that is pledged per the latest shareholding pattern, or null if you cannot verify.
"surveillance": "ASM", "GSM" or "none" for NSE/BSE surveillance list status, or null if you cannot verify.
"sources": list of https URLs you actually used.
Never guess: use null whenever you are not sure."""


def research_stock(sym, name):
    """Live research through the Anthropic API with web search. Needs ANTHROPIC_API_KEY."""
    import re
    import requests
    body = {"model": RESEARCH_MODEL, "max_tokens": 1500,
            "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}],
            "messages": [{"role": "user", "content": RESEARCH_PROMPT.replace("__NAME__", name).replace("__SYM__", sym)}]}
    resp = requests.post("https://api.anthropic.com/v1/messages", json=body, timeout=120,
                         headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                                  "anthropic-version": "2023-06-01", "content-type": "application/json"})
    resp.raise_for_status()
    text = "".join(b.get("text", "") for b in resp.json().get("content", []) if b.get("type") == "text")
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else None


def apply_research(x, res):
    """Add news, pledging and surveillance checks to a stock and grade the research."""
    nf = res.get("news_flags")
    flags = [str(f) for f in nf] if isinstance(nf, list) else []
    pledge = _num(res.get("pledge_pct"))
    surv = str(res["surveillance"]).upper() if res.get("surveillance") else None
    checks = [
        {"label": "No serious negative news in the last 60 days", "ok": None if nf is None else not flags,
         "value": "not checked" if nf is None else (f"{len(flags)} found" if flags else "none found")},
        {"label": "Promoter pledging 10% or less of promoter holding", "ok": None if pledge is None else pledge <= 10,
         "value": "n/a" if pledge is None else f"{pledge:.0f}%"},
        {"label": "Not on NSE/BSE surveillance lists (ASM/GSM)", "ok": None if surv is None else surv == "NONE",
         "value": "n/a" if surv is None else surv.lower() if surv == "NONE" else surv},
    ]
    red = bool(flags) or surv in ("ASM", "GSM") or (pledge is not None and pledge > 25)
    known = sum(c["ok"] is not None for c in checks)
    grade = ("Red flag" if red else "Caution" if (pledge is not None and pledge > 10)
             else "Clear" if known == 3 else "Unverified")
    x["checks"] += checks
    x["flags"] = [f"Research: {f}" for f in flags] + x["flags"]
    if surv in ("ASM", "GSM"):
        x["flags"].insert(0, f"On the {surv} surveillance list")
    if pledge is not None and pledge > 25:
        x["flags"].insert(0, f"Promoter pledging is high ({pledge:.0f}%)")
    done = [c for c in x["checks"] if c["ok"] is not None]
    x["passed"], x["evaluated"] = sum(1 for c in done if c["ok"]), len(done)
    x["ratio"] = round(x["passed"] / len(done), 2) if done else 0
    x["tier"] = ("nodata" if len(done) < 6 else "strong" if x["ratio"] >= 0.8 else "possible" if x["ratio"] >= 0.6 else "weak")
    if grade == "Red flag":
        x["tier"] = "weak"   # a red flag from research hides the stock by default
    srcs = [u for u in (res.get("sources") or []) if isinstance(u, str) and u.startswith("https://")][:6]
    x["research"] = {"grade": grade, "summary": str(res.get("news_summary") or "")[:400], "sources": srcs}


def research_candidates(items, con, today):
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("\nLive research skipped (set ANTHROPIC_API_KEY to turn it on).")
        return
    con.execute("CREATE TABLE IF NOT EXISTS research_cache(symbol TEXT PRIMARY KEY, date TEXT, data TEXT)")
    cutoff = (today - dt.timedelta(days=RESEARCH_CACHE_DAYS)).isoformat()
    todo = [x for x in items if x["tier"] in ("strong", "possible")][:RESEARCH_MAX]
    print(f"\nResearching {len(todo)} shortlisted stocks (news, pledging, surveillance lists)...")
    for x in todo:
        row = con.execute("SELECT date, data FROM research_cache WHERE symbol=?", (x["symbol"],)).fetchone()
        res = json.loads(row[1]) if row and row[0] >= cutoff else None
        if res is None:
            try:
                res = research_stock(x["symbol"], x["name"])
            except Exception as e:
                print(f"  {x['symbol']}: research failed ({type(e).__name__})")
            if res:
                con.execute("INSERT OR REPLACE INTO research_cache VALUES (?,?,?)",
                            (x["symbol"], today.isoformat(), json.dumps(res)))
        if res:
            apply_research(x, res)


def find_low_price_candidates(results, con, today):
    pool = sorted([(s, r) for s, r in results if r["close"] < LOW_PRICE_MAX],
                  key=lambda x: x[1]["turnover_cr"], reverse=True)[:LOW_MAX_FETCH]
    print(f"\nChecking {len(pool)} stocks priced under {LOW_PRICE_MAX} for growth potential...")
    out = []
    for i, (s, r) in enumerate(pool, 1):
        out.append(score_potential(s, r, get_raw_fundamentals(con, s, today)))
        if i % 10 == 0:
            print(f"  {i}/{len(pool)} done")
    out.sort(key=lambda x: (x["tier"] == "nodata", -x["ratio"], -x["evaluated"]))
    research_candidates(out, con, today)
    out.sort(key=lambda x: (x["tier"] == "nodata", -x["ratio"], -x["evaluated"]))
    print(f"\n{'Symbol':<12}{'Price':>8}{'Checks':>9}  Tier")
    for x in out[:10]:
        print(f"{x['symbol']:<12}{x['close']:>8}{str(x['passed']) + '/' + str(x['evaluated']):>9}  {x['tier']}")
    return out


# ---------- forward-test tracker ----------
TRACK_COOLDOWN_DAYS = 30


def log_picks(con, today, results, low):
    """Record every stock the app flags today, so later runs can show what happened next."""
    con.execute("CREATE TABLE IF NOT EXISTS tracker(date TEXT, symbol TEXT, kind TEXT)")
    picks = []
    for s, r in results:
        f = r.get("fund")
        if r["score"] >= ALERT_THRESHOLD and (f is None or f["score"] >= 50):
            picks.append((s, "momentum_alert"))
        if r.get("category") == "medium_long":
            picks.append((s, "strong_setup"))
    picks += [(x["symbol"], "under50") for x in (low or []) if x["tier"] in ("strong", "possible")]
    cutoff = (today - dt.timedelta(days=TRACK_COOLDOWN_DAYS)).isoformat()
    for s, kind in picks:
        if not con.execute("SELECT 1 FROM tracker WHERE symbol=? AND kind=? AND date>=?", (s, kind, cutoff)).fetchone():
            con.execute("INSERT INTO tracker VALUES (?,?,?)", (today.isoformat(), s, kind))


def track_record(con, today, data):
    """Returns since each pick was logged, from the price history already downloaded (so splits are handled)."""
    con.execute("CREATE TABLE IF NOT EXISTS tracker(date TEXT, symbol TEXT, kind TEXT)")
    bench = data.get(BENCH)
    rows = []
    for d, sym, kind in con.execute("SELECT date, symbol, kind FROM tracker ORDER BY date DESC").fetchall():
        df = data.get(f"{sym}.NS")
        if df is None or bench is None:
            continue
        d0 = pd.Timestamp(d)
        c, b = df["Close"], bench["Close"]
        if c.index[0] > d0 + pd.Timedelta(days=7):
            continue
        p0, b0 = c.asof(d0), b.asof(d0)
        if pd.isna(p0) or pd.isna(b0):
            continue
        ret = lambda ser, base, when: (float(ser.asof(when) / base - 1)
                                       if when <= ser.index[-1] else None)
        now = float(c.iloc[-1] / p0 - 1)
        rows.append({"symbol": sym, "kind": kind, "date": d, "ret_now": now,
                     "vs_nifty": now - float(b.iloc[-1] / b0 - 1),
                     **{f"ret_{n}": ret(c, p0, d0 + pd.Timedelta(days=n)) for n in (30, 90, 180, 365)}})
    summary = []
    for kind in ("momentum_alert", "strong_setup", "under50"):
        g = [r for r in rows if r["kind"] == kind]
        if g:
            summary.append({"kind": kind, "n": len(g), "avg_now": sum(r["ret_now"] for r in g) / len(g),
                            "hit": sum(r["ret_now"] > 0 for r in g) / len(g),
                            "avg_vs": sum(r["vs_nifty"] for r in g) / len(g)})
    return {"rows": rows[:200], "summary": summary}


# ---------- storage + alerts ----------
def init_db():
    con = sqlite3.connect(DB_PATH)
    con.execute("CREATE TABLE IF NOT EXISTS scans(date TEXT, symbol TEXT, score REAL, data TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS alerts(date TEXT, symbol TEXT)")
    return con


def already_alerted(con, symbol, today):
    cutoff = (today - dt.timedelta(days=ALERT_COOLDOWN_DAYS)).isoformat()
    return con.execute("SELECT 1 FROM alerts WHERE symbol=? AND date>=?", (symbol, cutoff)).fetchone() is not None


def send_telegram(text):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (token and chat):
        print("[alert not sent: Telegram env vars missing]\n" + text)
        return
    import requests
    requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                  json={"chat_id": chat, "text": text}, timeout=15)


def format_alert(sym, r):
    lines = [f"{sym}  score {r['score']}/100  @ {r['close']}", "Why:"]
    lines += [f" + {w}" for w in r["why"]]
    if r["warnings"]:
        lines.append("Caution:")
        lines += [f" ! {w}" for w in r["warnings"]]
    f = r.get("fund")
    if f:
        lines.append(f"Fundamentals: {f['score']:.0f}/100 ({f['grade']})")
        lines += [f" + {w}" for w in f["good"][:3]]
        lines += [f" ! {w}" for w in f["concerns"][:3]]
    if r.get("verdict"):
        lines.append(f"Verdict: {r['verdict']}")
    return "\n".join(lines)


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Momentum Scanner</title>
<style>
:root{--bg:#f4f6f7;--card:#fff;--ink:#14202b;--muted:#5d6b77;--line:#dde3e8;--accent:#0e6b63;--accent-soft:#d8ece9;--warn:#a4650d;--bad:#b3392f;--ok:#0e6b63}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0f161c;--card:#16202a;--ink:#e6edf1;--muted:#93a3b0;--line:#26333f;--accent:#3fb8a8;--accent-soft:#16342f;--warn:#e0a24a;--bad:#e5766c;--ok:#3fb8a8}}
:root[data-theme="dark"]{--bg:#0f161c;--card:#16202a;--ink:#e6edf1;--muted:#93a3b0;--line:#26333f;--accent:#3fb8a8;--accent-soft:#16342f;--warn:#e0a24a;--bad:#e5766c;--ok:#3fb8a8}
:root{box-sizing:border-box;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}
html{scroll-padding-top:env(safe-area-inset-top,0px)}
*{box-sizing:border-box}
html{height:100%}
.banner{background:var(--accent-soft);color:var(--ink);border:1px solid var(--accent);border-radius:8px;padding:10px 14px;margin:0 0 18px;font-size:14px}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Segoe UI",system-ui,-apple-system,Roboto,sans-serif}
.wrap{max-width:1100px;margin:0 auto;padding:28px 16px 48px}
h1{font-size:26px;margin:0 0 4px;letter-spacing:-.01em}
.sub{color:var(--muted);margin:0 0 20px}
.stats{display:flex;gap:28px;flex-wrap:wrap;margin:0 0 18px}
.stats b{font-size:22px;display:block;font-variant-numeric:tabular-nums}
.stats span{color:var(--muted);font-size:13px}
.bar{display:flex;gap:12px 18px;flex-wrap:wrap;align-items:end;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin-bottom:14px}
.bar label{display:flex;flex-direction:column;font-size:13px;color:var(--muted);gap:3px}
.bar label.row{flex-direction:row;align-items:center;gap:6px;color:var(--ink)}
input[type=number],input[type=search]{font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:6px 8px;width:110px}
input:focus-visible,button:focus-visible,th:focus-visible,tr.main:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.preset{font:inherit;color:var(--accent);background:var(--accent-soft);border:0;border-radius:6px;padding:7px 12px;cursor:pointer;margin-left:auto}
.scroll{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:8px}
table{width:100%;border-collapse:collapse;min-width:720px}
th,td{text-align:left;padding:10px 12px;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-size:13px;color:var(--muted);font-weight:600;cursor:pointer;user-select:none}
th[aria-sort]{color:var(--ink)}
td.n{font-variant-numeric:tabular-nums}
tr.main{cursor:pointer}
tr.main:hover{background:var(--bg)}
.sym{font-weight:700}
.score{display:flex;align-items:center;gap:8px;min-width:130px}
.score i{display:block;height:8px;border-radius:4px;background:var(--accent)}
.track{flex:1;background:var(--line);border-radius:4px;height:8px}
.pill{font-size:12px;padding:2px 8px;border-radius:10px;background:var(--accent-soft);color:var(--accent);font-weight:600}
.pill.no{background:transparent;color:var(--muted);font-weight:400}
.flag{color:var(--warn);font-weight:600}
tr.detail td{white-space:normal;background:var(--bg);padding:12px 16px 16px}
.detail ul{margin:4px 0 0;padding-left:18px}
.detail .w li{color:var(--warn)}
.up{color:var(--ok)}.down{color:var(--bad)}
.empty{padding:28px;text-align:center;color:var(--muted)}
.muted{color:var(--muted)}
td.vc{white-space:normal;min-width:230px;max-width:300px;font-size:13px}
.v-good{color:var(--ok)}.v-ok{color:var(--accent)}.v-warn{color:var(--warn)}.v-bad{color:var(--muted)}
.vline{margin:0 0 10px;font-size:16px}
.detail h4{margin:12px 0 0;font-size:14px}
.cats{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:10px;margin:0 0 14px}
.cat{font:inherit;color:var(--ink);text-align:left;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px;cursor:pointer;display:flex;flex-direction:column;gap:2px}
.cat:hover{border-color:var(--accent)}
.cat.on{border-color:var(--accent);background:var(--accent-soft);box-shadow:inset 0 0 0 1px var(--accent)}
.cat:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.cn{font-size:24px;font-weight:700;font-variant-numeric:tabular-nums;line-height:1.1}
.ct{font-weight:600;font-size:14px}
.cf{font-size:12px;color:var(--muted)}
.catinfo{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:8px;padding:10px 14px;margin:0 0 14px}
.catinfo p{margin:4px 0 0}
.tabs{display:flex;gap:6px;flex-wrap:wrap;margin:0 0 18px;border-bottom:1px solid var(--line)}
.tab{font:inherit;font-weight:600;color:var(--muted);background:none;border:0;border-bottom:3px solid transparent;padding:8px 14px;cursor:pointer}
.tab[aria-selected="true"]{color:var(--ink);border-bottom-color:var(--accent)}
.tab:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.c-ok{color:var(--ok)}.c-no{color:var(--bad)}.c-na{color:var(--muted)}
#p-low .catinfo{margin-bottom:14px}
a{color:var(--accent)}
.note{color:var(--muted);font-size:13px;margin-top:16px;max-width:75ch}
@media (max-width:600px){h1{font-size:22px}.preset{margin-left:0}}
</style>
</head>
<body>
<div class="wrap">
  __BANNER__
  <h1>Momentum scanner</h1>
  <p class="sub" id="sub"></p>
  <div class="tabs" role="tablist">
    <button class="tab" role="tab" id="t-mom" aria-selected="true" type="button">Momentum scanner</button>
    <button class="tab" role="tab" id="t-low" aria-selected="false" type="button">Under &#8377;50: growth candidates</button>
    <button class="tab" role="tab" id="t-trk" aria-selected="false" type="button">Track record</button>
  </div>
  <div id="p-mom">
  <div class="stats">
    <div><b id="s-total">0</b><span>stocks scanned</span></div>
    <div><b id="s-alert">0</b><span>score 70 or higher</span></div>
    <div><b id="s-bo">0</b><span>new 52-week highs</span></div>
    <div><b id="s-good">0</b><span>strong on both</span></div>
    <div><b id="s-shown">0</b><span>matching your filters</span></div>
  </div>
  <div class="cats" id="cats"></div>
  <div class="catinfo" id="catinfo" hidden></div>
  <div class="bar">
    <label>Search symbol<input type="search" id="q" placeholder="e.g. GAIL"></label>
    <label>Min score<input type="number" id="minScore" value="0" min="0" max="100"></label>
    <label>Min volume (x avg)<input type="number" id="minVol" value="0" min="0" step="0.1"></label>
    <label>Min fundamentals<input type="number" id="minFund" value="0" min="0" max="100"></label>
    <label class="row"><input type="checkbox" id="bo"> Breakouts only</label>
    <label class="row"><input type="checkbox" id="cool"> RSI 75 or below</label>
    <button class="preset" id="preset" type="button">Apply my shortlist rule</button>
  </div>
  <div class="scroll">
    <table>
      <thead><tr id="head"></tr></thead>
      <tbody id="body"></tbody>
    </table>
  </div>
  <p class="note">Click a category card to see only those stocks. Click a row to see why it scored. Volume is today&rsquo;s volume divided by the 20-day average. RS 3m is the stock&rsquo;s 3-month return minus Nifty&rsquo;s. Fundamentals come from Yahoo Finance, which has gaps for Indian stocks (no ROCE or promoter pledging), so confirm on Screener.in. This is a research aid, not a recommendation.</p>
  </div>
  <div id="p-low" hidden>
    <div class="catinfo"><strong>How to read this list</strong>
      <p>These stocks trade under &#8377;50 and are scored on a checklist for growth, debt, cash flow and valuation. A low share price does not make a stock cheap, and most low-priced stocks are low for a reason.</p>
      <p>Doubling in 3 years needs about 26% growth a year, and in 2 years about 41%. Past growth does not guarantee that. This is a screening list, not a prediction. The Research column grades news, promoter pledging and exchange surveillance-list status when live research is on. It is automated and can be wrong, so confirm before acting, and keep positions small.</p>
    </div>
    <div class="bar"><label class="row"><input type="checkbox" id="lowHide" checked> Hide weak and no-data stocks</label></div>
    <div class="scroll"><table><thead><tr id="lhead"></tr></thead><tbody id="lbody"></tbody></table></div>
  </div>
  <div id="p-trk" hidden>
    <div class="catinfo"><strong>What this shows</strong>
      <p>Every run records the stocks it flags. This tab follows them afterwards, so you can see how often the picks really went up and whether they beat the Nifty. It starts empty and fills in as days pass.</p>
      <p>Treat small numbers with care: a few picks over a few weeks says very little. Past results do not guarantee future ones.</p></div>
    <div id="trk"></div>
  </div>
</div>
<script>
const DATA = __DATA__;
const COLS = [
  {k:'symbol',t:'Symbol'},{k:'score',t:'Momentum'},{k:'fscore',t:'Fundamentals'},{k:'close',t:'Close (₹)'},
  {k:'vol_ratio',t:'Volume (x)'},{k:'rel_strength_3m',t:'RS 3m'},
  {k:'rsi14',t:'RSI'},{k:'breakout',t:'52-week high'},{k:'warnings',t:'Cautions'},{k:'verdict',t:'Verdict'}
];
let sortKey='score', sortDir=-1, openSym=null, catSel='all';
const $=id=>document.getElementById(id);
const esc=t=>String(t).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const val=(r,k)=>k==='warnings'?r.warnings.length:k==='breakout'?(r.breakout?1:0):k==='fscore'?(r.fund?r.fund.score:-1):k==='verdict'?(r.verdict||''):r[k];

$('sub').textContent='Scan of '+DATA.date+' close';
$('s-total').textContent=DATA.rows.length;
$('s-alert').textContent=DATA.rows.filter(r=>r.score>=70).length;
$('s-bo').textContent=DATA.rows.filter(r=>r.breakout).length;
$('s-good').textContent=DATA.rows.filter(r=>r.tone==='good').length;

function head(){
  $('head').innerHTML=COLS.map(c=>{
    const s=c.k===sortKey?' aria-sort="'+(sortDir<0?'descending':'ascending')+'"':'';
    const arrow=c.k===sortKey?(sortDir<0?' ↓':' ↑'):'';
    return '<th tabindex="0" data-k="'+c.k+'"'+s+'>'+c.t+arrow+'</th>';
  }).join('');
  document.querySelectorAll('th').forEach(th=>{
    const go=()=>{const k=th.dataset.k;if(k===sortKey)sortDir*=-1;else{sortKey=k;sortDir=k==='symbol'?1:-1}render()};
    th.onclick=go;th.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go()}};
  });
}
function renderCats(){
  const counts={};DATA.rows.forEach(r=>{if(r.category)counts[r.category]=(counts[r.category]||0)+1});
  const btn=(id,n,title,fit,tone)=>'<button type="button" class="cat'+(catSel===id?' on':'')+'" data-c="'+id+'" aria-pressed="'+(catSel===id)+'"><span class="cn'+(tone?' v-'+tone:'')+'">'+n+'</span><span class="ct">'+esc(title)+'</span><span class="cf">'+esc(fit)+'</span></button>';
  $('cats').innerHTML=btn('all',DATA.rows.length,'All stocks','Everything scanned','')+DATA.categories.map(c=>btn(c.id,counts[c.id]||0,c.title,c.fit,c.tone)).join('');
  document.querySelectorAll('.cat').forEach(b=>b.onclick=()=>{catSel=b.dataset.c;openSym=null;render();const nb=document.querySelector('.cat[data-c="'+catSel+'"]');if(nb)nb.focus()});
  const c=DATA.categories.find(x=>x.id===catSel),info=$('catinfo');
  if(c){info.hidden=false;info.innerHTML='<strong>'+esc(c.title)+'</strong><p><b>Fits:</b> '+esc(c.fit)+'</p><p><b>What to do:</b> '+esc(c.todo)+'</p>'}else{info.hidden=true}
}
function render(){
  renderCats();
  const q=$('q').value.trim().toUpperCase();
  const minScore=+$('minScore').value||0, minVol=+$('minVol').value||0, minFund=+$('minFund').value||0;
  const bo=$('bo').checked, cool=$('cool').checked;
  const rows=DATA.rows.filter(r=>r.score>=minScore&&r.vol_ratio>=minVol&&(!bo||r.breakout)&&(!cool||r.rsi14<=75)&&(!minFund||(r.fund&&r.fund.score>=minFund))&&(catSel==='all'||r.category===catSel)&&(!q||r.symbol.includes(q)));
  rows.sort((a,b)=>{const x=val(a,sortKey),y=val(b,sortKey);return (x>y?1:x<y?-1:0)*sortDir});
  $('s-shown').textContent=rows.length;
  head();
  if(!rows.length){$('body').innerHTML='<tr><td colspan="10" class="empty">No stocks match. Try another category or lower the minimum score, volume or fundamentals.</td></tr>';return}
  $('body').innerHTML=rows.map(r=>{
    const rs=r.rel_strength_3m;
    let h='<tr class="main" tabindex="0" data-s="'+esc(r.symbol)+'">'+
      '<td class="sym">'+esc(r.symbol)+'</td>'+
      '<td><div class="score"><span class="n">'+r.score.toFixed(1)+'</span><span class="track"><i style="width:'+Math.max(2,r.score)+'%"></i></span></div></td>'+
      '<td>'+(r.fund?'<span class="n">'+r.fund.score.toFixed(0)+'</span> <span class="muted">'+esc(r.fund.grade)+'</span>':'<span class="muted">n/a</span>')+'</td>'+
      '<td class="n">'+r.close.toLocaleString('en-IN')+'</td>'+
      '<td class="n">'+r.vol_ratio.toFixed(2)+'</td>'+
      '<td class="n '+(rs>=0?'up':'down')+'">'+(rs*100).toFixed(1)+'%</td>'+
      '<td class="n">'+r.rsi14.toFixed(0)+'</td>'+
      '<td>'+(r.breakout?'<span class="pill">New high</span>':'<span class="pill no">No</span>')+'</td>'+
      '<td>'+(r.warnings.length?'<span class="flag">'+r.warnings.length+' to check</span>':'None')+'</td>'+
      '<td class="vc '+(r.tone?'v-'+r.tone:'')+'">'+(r.verdict?esc(r.verdict):'<span class="muted">Not checked</span>')+'</td></tr>';
    if(openSym===r.symbol){
      const f=r.fund, li=a=>a.map(w=>'<li>'+esc(w)+'</li>').join('');
      h+='<tr class="detail"><td colspan="10">';
      if(r.verdict)h+='<p class="vline v-'+r.tone+'"><strong>'+esc(r.verdict)+'</strong></p>';
      h+='<h4>Momentum '+r.score.toFixed(1)+'/100</h4><ul>'+(r.why.length?li(r.why):'<li>No strong signals.</li>')+'</ul>';
      if(r.warnings.length)h+='<h4 class="flag">Check before acting</h4><ul class="w">'+li(r.warnings)+'</ul>';
      if(f){
        h+='<h4>Fundamentals '+f.score.toFixed(0)+'/100, '+esc(f.grade)+' (data covers '+Math.round(f.coverage*100)+'% of checks)</h4>';
        if(f.good.length)h+='<ul>'+li(f.good)+'</ul>';
        if(f.concerns.length)h+='<h4 class="flag">Weak points</h4><ul class="w">'+li(f.concerns)+'</ul>';
        if(f.info.length)h+='<p class="muted">'+f.info.map(esc).join('. ')+'</p>';
      }else if(r.verdict){h+='<p class="muted">Fundamentals could not be scored from the available data. Check Screener.in manually.</p>';}
      h+='</td></tr>';
    }
    return h;
  }).join('');
  document.querySelectorAll('tr.main').forEach(tr=>{
    const t=()=>{openSym=openSym===tr.dataset.s?null:tr.dataset.s;render()};
    tr.onclick=t;tr.onkeydown=e=>{if(e.key==='Enter'){t()}};
  });
}
['q','minScore','minVol','minFund','bo','cool'].forEach(id=>$(id).addEventListener('input',render));
$('preset').onclick=()=>{$('bo').checked=true;$('cool').checked=true;$('minVol').value=1.5;$('minScore').value=70;$('minFund').value=60;render()};
render();

const LOW=DATA.low||[];
const LCOLS=[{k:'symbol',t:'Symbol'},{k:'ratio',t:'Checks passed'},{k:'close',t:'Price (₹)'},{k:'profit_cagr',t:'Profit growth / yr'},{k:'rev_cagr',t:'Revenue growth / yr'},{k:'roe',t:'ROE'},{k:'de',t:'Debt / equity'},{k:'pe',t:'P/E'},{k:'mcap_cr',t:'Market cap (₹ Cr)'},{k:'flags',t:'Risks'},{k:'research',t:'Research'}];
const GR={'Clear':3,'Caution':2,'Unverified':1,'Red flag':0}, GC={'Clear':'c-ok','Caution':'flag','Unverified':'c-na','Red flag':'c-no'};
const TIER={strong:'Strong',possible:'Possible',weak:'Weak',nodata:'No data'};
let lowKey='ratio',lowDir=-1,lowOpen=null;
const pc=x=>x==null?'n/a':(x*100).toFixed(0)+'%', nm=(x,d)=>x==null?'n/a':x.toFixed(d);
const lval=(r,k)=>k==='symbol'?r.symbol:k==='ratio'?(r.tier==='nodata'?-1:r.ratio):k==='close'?r.close:k==='flags'?r.flags.length:k==='research'?GR[(r.research&&r.research.grade)||'Unverified']:(r.m[k]==null?-1e9:r.m[k]);
const goodN=LOW.filter(r=>r.tier==='strong'||r.tier==='possible').length;
$('t-low').innerHTML='Under &#8377;50: growth candidates ('+goodN+')';
function showTab(n){['mom','low','trk'].forEach(k=>{$('p-'+k).hidden=k!==n;$('t-'+k).setAttribute('aria-selected',k===n)});if(n==='low')renderLow();if(n==='trk')renderTrk()}
$('t-mom').onclick=()=>showTab('mom');$('t-low').onclick=()=>showTab('low');$('t-trk').onclick=()=>showTab('trk');
const TRK=DATA.track||{rows:[],summary:[]};
const KIND={momentum_alert:'Momentum alerts (70+ score, fundamentals not weak)',strong_setup:'Strong setups',under50:'Under ₹50 candidates'};
function renderTrk(){
  const f=x=>x==null?'n/a':(x>=0?'+':'')+(x*100).toFixed(1)+'%';
  if(!TRK.rows.length){$('trk').innerHTML='<div class="empty">Nothing logged yet. Run the scanner on different days and this fills in.</div>';return}
  $('trk').innerHTML='<div class="scroll"><table><thead><tr><th>Group</th><th>Picks</th><th>Average return now</th><th>Share up</th><th>Average vs Nifty</th></tr></thead><tbody>'+
    TRK.summary.map(s=>'<tr><td>'+esc(KIND[s.kind]||s.kind)+'</td><td class="n">'+s.n+'</td><td class="n">'+f(s.avg_now)+'</td><td class="n">'+Math.round(s.hit*100)+'%</td><td class="n">'+f(s.avg_vs)+'</td></tr>').join('')+'</tbody></table></div>'+
    '<div class="scroll" style="margin-top:14px"><table><thead><tr><th>Symbol</th><th>Group</th><th>Flagged on</th><th>Now</th><th>vs Nifty</th><th>30 days</th><th>90 days</th><th>180 days</th><th>1 year</th></tr></thead><tbody>'+
    TRK.rows.map(r=>'<tr><td class="sym">'+esc(r.symbol)+'</td><td>'+esc(KIND[r.kind]||r.kind)+'</td><td>'+esc(r.date)+'</td><td class="n">'+f(r.ret_now)+'</td><td class="n">'+f(r.vs_nifty)+'</td><td class="n">'+f(r.ret_30)+'</td><td class="n">'+f(r.ret_90)+'</td><td class="n">'+f(r.ret_180)+'</td><td class="n">'+f(r.ret_365)+'</td></tr>').join('')+'</tbody></table></div>';
}
function researchBlock(r){
  const x=r.research,q=encodeURIComponent((r.name||r.symbol)+' NSE news pledge ASM GSM');
  let h='<h4>Research'+(x?': '+esc(x.grade):' (not run)')+'</h4>';
  if(x){
    if(x.summary)h+='<p>'+esc(x.summary)+'</p>';
    if(x.sources&&x.sources.length)h+='<p class="muted">Sources: '+x.sources.map(u=>'<a href="'+esc(u)+'" target="_blank" rel="noopener">'+esc(u.replace(/^https:\/\/(www\.)?/,'').split('/')[0])+'</a>').join(', ')+'</p>';
    h+='<p class="muted">Automated research can be wrong. Confirm before acting.</p>';
  }else h+='<p class="muted">Live research is off, so news, pledging and surveillance status were not checked.</p>';
  return h+'<p>Check it yourself: <a href="https://www.screener.in/company/'+encodeURIComponent(r.symbol)+'/" target="_blank" rel="noopener">Screener.in</a>, <a href="https://www.google.com/search?q='+q+'" target="_blank" rel="noopener">news and surveillance search</a></p>';
}
function renderLow(){
  const hide=$('lowHide').checked;
  const rows=LOW.filter(r=>!hide||r.tier==='strong'||r.tier==='possible');
  rows.sort((a,b)=>{const x=lval(a,lowKey),y=lval(b,lowKey);return (x>y?1:x<y?-1:0)*lowDir});
  $('lhead').innerHTML=LCOLS.map(c=>'<th tabindex="0" data-k="'+c.k+'"'+(c.k===lowKey?' aria-sort="'+(lowDir<0?'descending':'ascending')+'"':'')+'>'+c.t+(c.k===lowKey?(lowDir<0?' ↓':' ↑'):'')+'</th>').join('');
  document.querySelectorAll('#lhead th').forEach(th=>{const go=()=>{const k=th.dataset.k;if(k===lowKey)lowDir*=-1;else{lowKey=k;lowDir=k==='symbol'?1:-1}renderLow()};th.onclick=go;th.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go()}}});
  if(!LOW.length){$('lbody').innerHTML='<tr><td colspan="11" class="empty">No stocks under ₹50 passed the liquidity filter in this scan. Add smaller companies to universe.csv, for example the Nifty Smallcap 250 list.</td></tr>';return}
  if(!rows.length){$('lbody').innerHTML='<tr><td colspan="11" class="empty">No stock passed the checklist well enough. Untick &ldquo;Hide weak and no-data stocks&rdquo; to see all.</td></tr>';return}
  $('lbody').innerHTML=rows.map(r=>{
    const g=(r.research&&r.research.grade)||'Unverified';
    let h='<tr class="main" tabindex="0" data-s="'+esc(r.symbol)+'"><td class="sym">'+esc(r.symbol)+'</td>'+
      '<td><span class="n">'+r.passed+'/'+r.evaluated+'</span> <span class="muted">'+TIER[r.tier]+'</span></td>'+
      '<td class="n">'+r.close.toLocaleString('en-IN')+'</td><td class="n">'+pc(r.m.profit_cagr)+'</td><td class="n">'+pc(r.m.rev_cagr)+'</td>'+
      '<td class="n">'+pc(r.m.roe)+'</td><td class="n">'+nm(r.m.de,2)+'</td><td class="n">'+nm(r.m.pe,0)+'</td>'+
      '<td class="n">'+(r.m.mcap_cr==null?'n/a':Math.round(r.m.mcap_cr).toLocaleString('en-IN'))+'</td>'+
      '<td>'+(r.flags.length?'<span class="flag">'+r.flags.length+' to check</span>':'None')+'</td><td class="'+GC[g]+'">'+g+'</td></tr>';
    if(lowOpen===r.symbol){
      h+='<tr class="detail"><td colspan="11"><h4>Checklist: '+r.passed+' of '+r.evaluated+' passed'+(r.sector?' ('+esc(r.sector)+')':'')+'</h4><ul>'+
        r.checks.map(c=>'<li class="'+(c.ok===true?'c-ok':c.ok===false?'c-no':'c-na')+'">'+(c.ok===true?'Pass':c.ok===false?'Fail':'No data')+': '+esc(c.label)+' ('+esc(c.value)+')</li>').join('')+'</ul>'+
        (r.flags.length?'<h4 class="flag">Risks</h4><ul class="w">'+r.flags.map(f=>'<li>'+esc(f)+'</li>').join('')+'</ul>':'')+researchBlock(r)+'</td></tr>';
    }
    return h;
  }).join('');
  document.querySelectorAll('#lbody tr.main').forEach(tr=>{const t=()=>{lowOpen=lowOpen===tr.dataset.s?null:tr.dataset.s;renderLow()};tr.onclick=t;tr.onkeydown=e=>{if(e.key==='Enter')t()}});
}
$('lowHide').addEventListener('input',renderLow);
</script>
</body>
</html>
"""


def write_dashboard(results, path=None, banner="", low=None, track=None):
    """Write a self-contained dashboard.html next to this script (double-click to open)."""
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")
    rows = [{"symbol": s, **r} for s, r in results]
    cats = [{k: c[k] for k in ("id", "title", "tone", "fit", "todo")} for c in CATEGORY_INFO]
    payload = {"date": dt.date.today().strftime("%d %b %Y"), "rows": rows, "categories": cats, "low": low or [], "track": track or {"rows": [], "summary": []}}
    safe = json.dumps(payload).replace("</", "<\\/")
    with open(path, "w", encoding="utf-8") as f:
        f.write(DASHBOARD_HTML.replace("__BANNER__", banner).replace("__DATA__", safe))
    return path


# ---------- main ----------
def run(symbols=None, data=None):
    symbols = symbols or load_universe()
    data = data or fetch(symbols)
    bench = data.get(BENCH)
    if bench is None:
        raise RuntimeError("Benchmark data missing")
    today = dt.date.today()
    con = init_db()
    results = []
    for s in symbols:
        df = data.get(f"{s}.NS")
        if df is None:
            continue
        r = analyze(df, bench["Close"])
        if r:
            results.append((s, r))
            con.execute("INSERT INTO scans VALUES (?,?,?,?)", (today.isoformat(), s, r["score"], json.dumps(r)))
    results.sort(key=lambda x: x[1]["score"], reverse=True)
    enrich_with_fundamentals(results, con, today)

    print(f"\n{'Symbol':<12}{'Score':>6}{'Fund':>6}{'VolX':>6}{'RS3m':>8}{'RSI':>6}  {'Breakout':<9}Verdict")
    for s, r in results[:30]:
        fs = f"{r['fund']['score']:.0f}" if r.get("fund") else "-"
        print(f"{s:<12}{r['score']:>6}{fs:>6}{r['vol_ratio']:>6}{r['rel_strength_3m']:>8.1%}{r['rsi14']:>6}  "
              f"{str(r['breakout']):<9}{r.get('verdict') or ''}")

    try:
        import webbrowser
        low = find_low_price_candidates(results, con, today)
        log_picks(con, today, results, low)
        track = track_record(con, today, data)
        page = write_dashboard(results, low=low, track=track)
        print(f"\nDashboard saved: {page}")
        webbrowser.open("file:///" + page.replace("\\", "/"))
    except Exception as e:
        print(f"(dashboard not written: {e})")

    for s, r in results:
        if r.get("fund") and r["fund"]["score"] < 50:
            continue   # weak business: show on the dashboard, but don't send a phone alert
        if r["score"] >= ALERT_THRESHOLD and not already_alerted(con, s, today):
            send_telegram(format_alert(s, r))
            con.execute("INSERT INTO alerts VALUES (?,?)", (today.isoformat(), s))
    con.commit()
    con.close()
    return results


if __name__ == "__main__":
    run()
